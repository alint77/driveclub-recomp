#include "../../../shim/bbport_diagnostics.h"
// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "bbport_frame_info.h"
#include "bbport_cpu.h"
#include "bbport_nvtx.h"
#include "bbport_phase.h"
#include <thread>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <functional>

#include "bbport_copy.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "bbport_toggles.h"
#include "common/assert.h"
#include "common/debug.h"
#include "common/thread.h"
#include "imgui/renderer/texture_manager.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_reflex.h"
#include "bbport_threads.h"

extern "C" void bbgpu_print_recent_passes(void);
extern "C" void bbgpu_note_device_lost(void);

namespace VideoCore {
bool FewerBarriers(); // texture_cache/image.cpp
}

namespace Vulkan {

std::mutex Scheduler::submit_mutex;

Scheduler::Scheduler(const Instance& instance, bool threaded_recording)
    : instance{instance}, work_semaphore{instance}, command_pool{instance, &work_semaphore} {
    // bbport: BB_VK_RECORD_THREAD=0 records on the calling thread.
    const char* env = std::getenv("BB_VK_RECORD_THREAD");
    if (threaded_recording && !(env && env[0] == '0')) {
        record_chunk = AcquireChunk();
        recorder_thread = std::jthread(std::bind_front(&Scheduler::RecorderThread, this));
        recording_threaded = true;
        // bbport: BB_ASYNC_SUBMIT (default on, =0 off): FlushAsync() (the long-batch flushes) submits on
        // the recording thread; the thread that recorded the draws goes on with the next ones. Eight-car rain
        // race, 4 pairs x 10 s with constant reuse on: +6.8% FPS (4/4), p99 -5%, no frame over 33 ms either way.
        const char* async = std::getenv("BB_ASYNC_SUBMIT");
        async_submit = !(async && async[0] == '0');
    }
#if TRACY_GPU_ENABLED
    profiler_scope = reinterpret_cast<tracy::VkCtxScope*>(std::malloc(sizeof(tracy::VkCtxScope)));
#endif
    AllocateWorkerCommandBuffers();
    priority_pending_ops_thread =
        std::jthread(std::bind_front(&Scheduler::PriorityPendingOpsThread, this));
}

Scheduler::~Scheduler() {
    if (recorder_thread.joinable()) {
        SyncRecording();
        {
            std::scoped_lock lk{recorder_mutex};
            recorder_stop = true;
        }
        recorder_thread.request_stop();
        recorder_cv.notify_all();
        recorder_thread.join();
    }
#if TRACY_GPU_ENABLED
    std::free(profiler_scope);
#endif
}

void Scheduler::BeginRendering(const RenderState& new_state, u64 known_pass_seq) {
    BB_PIPE_CHECK_OBJ("Scheduler::BeginRendering", static_cast<const void*>(this));
    if (is_rendering &&
        ((known_pass_seq != 0 && active_pass_seq == known_pass_seq) || render_state == new_state)) {
        return;
    }
    EndRendering();
    is_rendering = true;
    active_pass_seq = ++render_pass_seq;
    render_state = new_state;
    if (render_state.num_color_attachments > 0) {
        BbFrame::NoteRender(render_state.width, render_state.height);
    }

    std::array<vk::RenderingAttachmentInfo, 8> color_attachments;
    for (u32 i = 0; i < render_state.num_color_attachments; ++i) {
        const auto& cb = render_state.color_attachments[i];
        color_attachments[i] = vk::RenderingAttachmentInfo{
            .imageView = cb.image_view,
            .imageLayout = cb.image_layout,
            .loadOp = cb.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{.color = vk::ClearColorValue{.uint32 = cb.clear_value}},
        };
    }

    const auto& db = render_state.depth_stencil_attachment;
    // bbport: BB_FEWER_BARRIERS: an aspect a read-only layout cannot write is not stored either (STORE writes even
    // when no draw did), so the target's barriers can treat the pass as reads only.
    const bool fewer = VideoCore::FewerBarriers();
    const bool depth_read_only = fewer && !db.depth_clear &&
                                 (db.image_layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
                                  db.image_layout == vk::ImageLayout::eDepthReadOnlyOptimal ||
                                  db.image_layout == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal);
    const bool stencil_read_only = fewer && !db.stencil_clear &&
                                   (db.image_layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
                                    db.image_layout == vk::ImageLayout::eStencilReadOnlyOptimal);
    const vk::RenderingAttachmentInfo depth_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = depth_read_only ? vk::AttachmentStoreOp::eNone : vk::AttachmentStoreOp::eStore,
        .clearValue =
            vk::ClearValue{.depthStencil = vk::ClearDepthStencilValue{.depth = std::bit_cast<float>(
                                                                          db.clear_value[0])}},
    };
    const vk::RenderingAttachmentInfo stencil_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = stencil_read_only ? vk::AttachmentStoreOp::eNone : vk::AttachmentStoreOp::eStore,
        .clearValue = vk::ClearValue{.depthStencil =
                                         vk::ClearDepthStencilValue{.stencil = db.clear_value[1]}},
    };

    // bbport: BB_FEWER_BARRIERS: a clearing pass can stay in the writable layout earlier instances wrote it in, so no
    // image barrier orders its clear after their writes. One memory barrier where the instance
    // begins covers every subresource whatever ended the previous instance.
    if (fewer && ((db.has_depth && db.depth_clear) || (db.has_stencil && db.stencil_clear))) {
        constexpr auto tests = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                               vk::PipelineStageFlagBits2::eLateFragmentTests;
        const vk::MemoryBarrier2 clear_barrier = {
            .srcStageMask = tests,
            .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .dstStageMask = tests,
            .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                             vk::AccessFlagBits2::eDepthStencilAttachmentRead,
        };
        if (!recording_threaded) {
            current_cmdbuf.pipelineBarrier2(
                vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &clear_barrier});
        } else {
            Record([clear_barrier](vk::CommandBuffer cmdbuf) {
                cmdbuf.pipelineBarrier2(
                    vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &clear_barrier});
            });
        }
    }

    const vk::RenderingInfo rendering_info = {
        .renderArea =
            {
                .offset = {0, 0},
                .extent = {render_state.width, render_state.height},
            },
        .layerCount = render_state.num_layers,
        .colorAttachmentCount = render_state.num_color_attachments,
        .pColorAttachments = color_attachments.data(),
        .pDepthAttachment = db.has_depth ? &depth_attachment : nullptr,
        .pStencilAttachment = db.has_stencil ? &stencil_attachment : nullptr,
    };

    // bbport (BB_RT_FAST): clear flags were consumed by the eClear loadOp above; normalize
    // render_state so the next draw in the same pass (with is_clear=0) stays in this render pass
    // instead of spuriously ending and re-beginning it.
    static const bool rt_fast = [] {
        const char* env = std::getenv("BB_RT_FAST");
        return !(env && env[0] == '0');
    }();
    if (rt_fast) {
        for (u32 i = 0; i < render_state.num_color_attachments; ++i) {
            render_state.color_attachments[i].is_clear = 0;
            render_state.color_attachments[i].clear_value = {};
        }
        render_state.depth_stencil_attachment.depth_clear = false;
        render_state.depth_stencil_attachment.stencil_clear = false;
        render_state.depth_stencil_attachment.clear_value = {};
    }

    if (!recording_threaded) {
        current_cmdbuf.beginRendering(rendering_info);
        return;
    }
    // The attachment infos live on this stack frame: the recorded closure keeps copies.
    Record([info = rendering_info, color_attachments, depth_attachment,
            stencil_attachment](vk::CommandBuffer cmdbuf) mutable {
        info.pColorAttachments = color_attachments.data();
        if (info.pDepthAttachment) {
            info.pDepthAttachment = &depth_attachment;
        }
        if (info.pStencilAttachment) {
            info.pStencilAttachment = &stencil_attachment;
        }
        cmdbuf.beginRendering(info);
    });
}

void Scheduler::EndRendering() {
    BB_PIPE_CHECK_OBJ("Scheduler::EndRendering", static_cast<const void*>(this));
    if (!is_rendering) {
        return;
    }
    is_rendering = false;
    active_pass_seq = 0;
    Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endRendering(); });
}

void Scheduler::TraceDirectRecording(void* caller) {
    static const bool enabled = [] {
        const char* env = BB_DIAGNOSTIC_ENV("BB_RECORDER_TRACE");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<void*, u64> callers;
    static u64 calls;
    std::scoped_lock lk{mutex};
    ++callers[caller];
    if (++calls % 2000) {
        return;
    }
    std::vector<std::pair<u64, void*>> top;
    for (const auto& [address, count] : callers) {
        top.emplace_back(count, address);
    }
    std::ranges::sort(top, std::greater{});
    for (size_t i = 0; i < std::min<size_t>(top.size(), 8); ++i) {
#ifdef _WIN32
        struct { const char* dli_fname; void* dli_fbase; } info{nullptr, nullptr};
#else
        Dl_info info{};
        dladdr(top[i].second, &info);
#endif
        std::printf("Recorder sync caller: %llu x %s+0x%lx\n",
                    static_cast<unsigned long long>(top[i].first),
                    info.dli_fname ? info.dli_fname : "?",
                    static_cast<unsigned long>(reinterpret_cast<uintptr_t>(top[i].second) -
                                               reinterpret_cast<uintptr_t>(info.dli_fbase)));
    }
    callers.clear();
}

std::unique_ptr<RecordChunk> Scheduler::AcquireChunk() {
    std::scoped_lock lk{recorder_mutex};
    if (free_chunks.empty()) {
        return std::make_unique<RecordChunk>();
    }
    auto chunk = std::move(free_chunks.back());
    free_chunks.pop_back();
    return chunk;
}

void Scheduler::SignalAfterHostCopies(std::function<void()> signal) {
    if (!IsRecordingDeferred()) {
        WaitHostCopies(6);
        signal();
        return;
    }
    BbPhase::Seq sseq; // BB_B_PHASES (profiling builds)
    sseq.Next(BbPhase::SigFlush);
    BbCopy::FlushBatch();
    sseq.Next(BbPhase::SigRecord);
    deferred_signals_issued.fetch_add(1, std::memory_order_relaxed);
    Record([signal = std::move(signal), done = deferred_signals_done](vk::CommandBuffer) mutable {
        BbCopy::AfterCopies([signal = std::move(signal), done = std::move(done)] {
            signal();
            done->fetch_add(1, std::memory_order_release);
        });
    });
    sseq.Next(BbPhase::SigKick);
    KickRecording(true);
}

void Scheduler::WaitDeferredSignals() {
    const u64 issued = deferred_signals_issued.load(std::memory_order_relaxed);
    if (deferred_signals_done->load(std::memory_order_acquire) >= issued ||
        BbToggle::Disabled(BbToggle::OrderedGuestWrites)) {
        return;
    }
    BbStats::WaitTimer timer{BbStats::host_copies_wait_ns};
    BB_NVTX_SCOPE(BbNvtx::WaitSignals);
    KickRecording(true);
    while (deferred_signals_done->load(std::memory_order_acquire) < issued) {
        // Helps the copy threads the signals wait for.
        BbCopy::WaitAsync();
        std::this_thread::yield();
    }
}

void Scheduler::WaitHostCopies(u32 site) {
    // Profiling: payload = caller (0 submission, 1 WriteData, 2 end of shader, 3 compute ReleaseMem, 4 end of
    // pipe, 5 compute WriteData/ReleaseMem in the compute ring, 6 SignalAfterHostCopies without deferral).
    BB_NVTX_SCOPE(BbNvtx::SubmitHostCopies, site);
    if (site == 4) {
        BbPhase::Note(BbPhase::EvEops);
    }
    BbPhase::Scope phase_rec{BbPhase::HcRecorder};
    if (host_copies_done.load(std::memory_order_acquire) < host_copies_issued) {
        if (site == 4) {
            BbPhase::Note(BbPhase::EvEopRecWait);
        }
        BB_NVTX_SCOPE(BbNvtx::HostCopiesRecorder);
        BbStats::WaitTimer timer{BbStats::host_copies_wait_ns};
        if constexpr (BB_DIAGNOSTICS) BbStats::host_copy_waits.fetch_add(1, std::memory_order_relaxed);
        KickRecording(true);
        while (host_copies_done.load(std::memory_order_acquire) < host_copies_issued) {
            std::this_thread::yield();
        }
    }
    phase_rec.Stop();
    BbPhase::Scope phase_pool{BbPhase::HcPool};
    BbStats::WaitTimer timer{BbStats::copy_threads_wait_ns};
    const BbNvtx::Scope pool_range{BB_NVTX && BbCopy::Busy() ? BbNvtx::HostCopiesPool : BbNvtx::Count};
    BbCopy::WaitAsync();
}

void Scheduler::KickRecording(bool force) {
    if (!recording_threaded) {
        return;
    }
    // Callers kick where nobody holds the raw command buffer: deferral resumes.
    direct_mode = false;
    // Batches of tens of KiB keep the queue handoff cheap relative to the work it carries.
    if (!force && full_chunks.empty() && CurrentChunk().Size() < 32 * 1024) {
        return;
    }
    if (full_chunks.empty() && CurrentChunk().Empty()) {
        return;
    }
    // The chunk that takes the current one's place, taken first and swapped in below: the
    // current chunk is never null, not even for a fault handler recording on this thread
    // meanwhile.
    std::unique_ptr<RecordChunk> next = record_chunk->Empty() ? nullptr : AcquireChunk();
    bool wake;
    {
        std::scoped_lock lk{recorder_mutex};
        for (auto& chunk : full_chunks) {
            recorder_queue.push_back(std::move(chunk));
        }
        if (next) {
            record_chunk.swap(next); // next: the chunk handed over
            recorder_queue.push_back(std::move(next));
        }
        wake = recorder_sleeping;
        queued_chunks.store(recorder_queue.size(), std::memory_order_release);
    }
    full_chunks.clear();
    // A busy recorder picks the new chunks up by itself: waking it is a syscall per draw.
    if (wake) {
        BbPhase::Scope phase_wake{BbPhase::SigWake}; // counts every wake from stage B, not only signals
        recorder_cv.notify_one();
    }
}

void Scheduler::SyncRecording() {
    if (!recording_threaded) {
        return;
    }
    KickRecording(true);
    BbStats::WaitTimer timer{BbStats::sync_recording_ns};
    std::unique_lock lk{recorder_mutex};
    if (!recorder_queue.empty() || recorder_busy) {
        BB_NVTX_SCOPE(BbNvtx::SubmitSyncRecording, recorder_queue.size());
        recorder_sync_waiting = true;
        recorder_idle_cv.wait(lk, [this] { return recorder_queue.empty() && !recorder_busy; });
        recorder_sync_waiting = false;
    }
}

void Scheduler::RecorderThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("bb:VkRecorder");
    BbPhase::MarkThread('R'); // BB_B_PHASES (profiling builds)
    BbThreads::MakeImportant();
    BbThreads::ReserveCoreForCurrentThread(BbThreads::kRecorderThread);
    static const auto spin_time =
        std::chrono::microseconds(BbThreads::Available() >= 12 ? 200 : 20);
    std::unique_ptr<RecordChunk> chunk;
    while (true) {
        BbPhase::Scope phase_idle{BbPhase::RIdle};
        if (!chunk) {
            // Only spin and read the clock when no chunk is already queued.
            if (queued_chunks.load(std::memory_order_acquire) == 0) {
                const auto spin_until = std::chrono::steady_clock::now() + spin_time;
                for (u32 spins = 1; queued_chunks.load(std::memory_order_acquire) == 0; ++spins) {
                    BbCpu::Pause();
                    if (!(spins & 255) &&
                        (stoken.stop_requested() || std::chrono::steady_clock::now() >= spin_until)) {
                        break;
                    }
                }
            }
            std::unique_lock lk{recorder_mutex};
            if (recorder_queue.empty() && !recorder_stop) {
                recorder_sleeping = true;
                recorder_cv.wait(lk, [this] { return !recorder_queue.empty() || recorder_stop; });
                recorder_sleeping = false;
            }
            if (recorder_queue.empty()) {
                return; // stop requested
            }
            chunk = std::move(recorder_queue.front());
            recorder_queue.pop_front();
            queued_chunks.store(recorder_queue.size(), std::memory_order_release);
            recorder_busy = true;
        }
        // current_cmdbuf changes on this thread (a submission FlushAsync queued begins the next
        // buffer mid-chunk: Execute reads it for each command), or elsewhere only after
        // SyncRecording(), which waits for this thread.
        phase_idle.Stop();
        {
            BB_NVTX_SCOPE(BbNvtx::RecExecute, chunk->Size());
            BbPhase::Scope phase_execute{BbPhase::RExecute};
            chunk->Execute(current_cmdbuf);
        }
        BbPhase::MaybeReport();
        {
            std::scoped_lock lk{recorder_mutex};
            free_chunks.push_back(std::move(chunk));
            if (!recorder_queue.empty()) {
                // Immediately grab the next queued chunk under the same lock acquisition.
                chunk = std::move(recorder_queue.front());
                recorder_queue.pop_front();
                queued_chunks.store(recorder_queue.size(), std::memory_order_release);
                continue;
            }
            recorder_busy = false;
            if (recorder_sync_waiting) {
                recorder_idle_cv.notify_all();
            }
        }
    }
}

void Scheduler::Flush(SubmitInfo& info) {
    BB_PIPE_CHECK_OBJ("Scheduler::Flush", static_cast<const void*>(this));
    // When flushing, we only send data to the driver; no waiting is necessary.
    SubmitExecution(info);
}

void Scheduler::Flush() {
    SubmitInfo info{};
    Flush(info);
}

void Scheduler::Finish(u32 site) {
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitInfo info{};
    SubmitExecution(info);
    Wait(presubmit_tick, site);
}

void Scheduler::WaitSubmitted() {
    const u64 tick = CurrentTick();
    if (tick > 1) {
        Wait(tick - 1, 5);
    }
}

void Scheduler::Wait(u64 tick, u32 site) {
    if (tick >= work_semaphore.CurrentTick()) {
        // Make sure we are not waiting for the current tick without signalling
        SubmitInfo info{};
        Flush(info);
    }
    BbStats::WaitTimer timer{BbStats::tick_wait_ns};
    BbStats::WaitTimer site_timer{BbStats::wait_site_ns[site & 7]};
    // Payload: call site (0 other, 1 buffer watch, 2 fault buffer, 3 present pacing, 4 Finish, 5 WaitSubmitted).
    BB_NVTX_SCOPE(BbNvtx::WaitTick, site);
    work_semaphore.Wait(tick);
}

void Scheduler::PopPendingOperations() {
    if (num_pending_ops.load(std::memory_order_acquire) == 0) {
        return; // every draw comes here
    }
    std::unique_lock lk(pending_ops_mutex);
    // bbport: this runs on every draw and dispatch. Querying the timeline semaphore is an
    // ioctl, so it is skipped when nothing waits and done once per 32 calls (~0.3 ms; reading
    // the clock per draw instead was itself a hot spot).
    if (pending_ops.empty()) {
        return;
    }
    if (!work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        if ((++pending_polls & 31) != 0 && !BbToggle::Disabled(BbToggle::PendingPollLimit)) {
            return;
        }
        work_semaphore.Refresh();
    }
    while (!pending_ops.empty() && work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        pending_ops.front().callback();
        pending_ops.pop();
        num_pending_ops.fetch_sub(1, std::memory_order_release);
    }
}

void Scheduler::SetSubmissionFrameId(u64 frame_id) {
    // The guest can submit the next source frame's graphics work before the previous source's
    // flip has been processed (no FIFO ordering is guaranteed across the submit and flip
    // paths), so the buffer open here can still hold the previous source's unflushed commands.
    // Submit them under the identity they were recorded with before adopting the new one;
    // otherwise that work would be attributed to this frame. The caller
    // (Rasterizer::SetSubmissionFrameId) has already drained the draw-recording thread, so
    // submitting here cannot race a draw into a submitted buffer.
    //
    // Only flush when something was actually recorded into the current buffer. When the natural
    // PrepareFrame boundary already flushed it, or a submission recorded nothing, an extra
    // empty submission would overwrite the driver's latency window with tiny work and add
    // markers for no reason. When the identity is unchanged (several submissions inside one
    // source frame) there is nothing to split and the buffer keeps accumulating.
    if (has_recorded_work && recording_id.RecordingId() != frame_id) {
        Flush();
    }
    // Apply immediately: the very next allocation records under the accepted identity, not
    // the stale one, and every later allocation in this submission reuses it because
    // AllocateWorkerCommandBuffers no longer clears the captured value.
    recording_id.BeginSubmission(frame_id);
    Reflex::SetRecordingFrameId(recording_id.RecordingId());
}

void Scheduler::BeginRecordingState() {
    // bbport: while a top-level graphics submission owns the recording identity, every
    // command buffer allocated for it keeps that captured identity. Only a scheduler that
    // never captured one (presenter blits, compute, initialization) reads the live counter.
    // The value is deliberately NOT cleared here: clearing it after the first allocation made
    // later flushes inside the same submission fall back to the late-global counter.
    recording_id.Allocate(Reflex::CurrentSimFrameId());
    Reflex::SetRecordingFrameId(recording_id.RecordingId());
    has_recorded_work = false;
    InvalidateGraphicsPushDescriptors();
    InvalidateGraphicsBinds(false);
    InvalidateComputePipeline(false);

    // Invalidate dynamic state so it gets applied to the new command buffer.
    dynamic_state.Invalidate();
}

void Scheduler::MaybeLogBindSkipStats() noexcept {
    const int mode = SkipRedundantBindsMode();
#if BB_NVTX
    static const bool log = (mode == 2) || (std::getenv("BB_B_PHASES") != nullptr);
#else
    static const bool log = (mode == 2);
#endif
    if (!log) {
        return;
    }
    auto& s = bind_skip_stats;
    const u64 total = s.gfx_pipe_skipped + s.gfx_pipe_emitted;
    if ((total & 0x3FF) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(2)) {
        return;
    }
    window = now;
    auto pct = [](u64 sk, u64 em) -> double {
        const u64 t = sk + em;
        return t ? 100.0 * double(sk) / double(t) : 0.0;
    };
    std::printf("Bind skip (BB_SKIP_REDUNDANT_BINDS=%d): gfxPipe %.1f%% (%llu/%llu) "
                "csPipe %.1f%% (%llu/%llu) vInput %.1f%% (%llu/%llu) "
                "vbo %.1f%% (%llu/%llu) ibo %.1f%% (%llu/%llu)",
                mode, pct(s.gfx_pipe_skipped, s.gfx_pipe_emitted),
                static_cast<unsigned long long>(s.gfx_pipe_skipped),
                static_cast<unsigned long long>(s.gfx_pipe_skipped + s.gfx_pipe_emitted),
                pct(s.cs_pipe_skipped, s.cs_pipe_emitted),
                static_cast<unsigned long long>(s.cs_pipe_skipped),
                static_cast<unsigned long long>(s.cs_pipe_skipped + s.cs_pipe_emitted),
                pct(s.vinput_skipped, s.vinput_emitted),
                static_cast<unsigned long long>(s.vinput_skipped),
                static_cast<unsigned long long>(s.vinput_skipped + s.vinput_emitted),
                pct(s.vbo_skipped, s.vbo_emitted),
                static_cast<unsigned long long>(s.vbo_skipped),
                static_cast<unsigned long long>(s.vbo_skipped + s.vbo_emitted),
                pct(s.ibo_skipped, s.ibo_emitted),
                static_cast<unsigned long long>(s.ibo_skipped),
                static_cast<unsigned long long>(s.ibo_skipped + s.ibo_emitted));
    if (mode == 2) {
        std::printf(" | verify: %llu checked, %llu mismatches",
                    static_cast<unsigned long long>(s.verify_checks.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(s.verify_mismatches.load(std::memory_order_relaxed)));
    }
    std::printf("\n");
    std::fflush(stdout);
}

void Scheduler::BeginCommandBuffer() {
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    current_cmdbuf = command_pool.Commit();
    Check(current_cmdbuf.begin(begin_info));
    if (SkipRedundantBindsMode() == 2) [[unlikely]] {
        recorder_bind_shadow.ResetAll();
    }
}

void Scheduler::AllocateWorkerCommandBuffers() {
    BeginRecordingState();
    BeginCommandBuffer();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        static const auto scope_loc =
            GPU_SCOPE_LOCATION("Guest Frame", MarkersPalette::GpuMarkerColor);
        new (profiler_scope) tracy::VkCtxScope{profiler_ctx, &scope_loc, current_cmdbuf, true};
        has_recorded_work = true;
    }
#endif
}

void Scheduler::QueueSubmission(vk::CommandBuffer cmdbuf, SubmitInfo& info, u64 signal_value,
                                bool read_barrier, u64 reflex_id, bool out_of_band,
                                bool present_queue) {
    if (read_barrier) {
        const vk::MemoryBarrier2 barrier = {
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eHost,
            .dstAccessMask = vk::AccessFlagBits2::eHostRead,
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier,
        });
    }
    Check(cmdbuf.end());

    const vk::Semaphore timeline = work_semaphore.Handle();
    info.AddSignal(timeline, signal_value);

    static constexpr std::array<vk::PipelineStageFlags, 2> wait_stage_masks = {
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eColorAttachmentOutput,
    };

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = info.num_wait_semas,
        .pWaitSemaphoreValues = info.wait_ticks.data(),
        .signalSemaphoreValueCount = info.num_signal_semas,
        .pSignalSemaphoreValues = info.signal_ticks.data(),
    };

    VkLatencySubmissionPresentIdNV attribution{};
    u64 submit_reflex_id = reflex_id;
    vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = info.num_wait_semas,
        .pWaitSemaphores = info.wait_semas.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = 1U,
        .pCommandBuffers = &cmdbuf,
        .signalSemaphoreCount = info.num_signal_semas,
        .pSignalSemaphores = info.signal_semas.data(),
    };

    const auto queue = present_queue ? instance.GetPresentQueue() : instance.GetGraphicsQueue();
    // bbport: the queue lock covers the queue calls only (and the latency markers around them, so
    // their order is the queue's). Held across SyncRecording() it would deadlock with a submission
    // the recording thread runs (FlushAsync), which takes it too.
    std::scoped_lock lk{submit_mutex};
    const bool trace_reflex = submit_reflex_id && instance.IsReflexSupported() &&
        !(Reflex::UsesMarkerAttribution() && queue != instance.GetGraphicsQueue());
    if (trace_reflex) {
        // Presentation blits share the graphics queue. Their regular frame ID
        // would replace game-render attribution with a tiny copy submission.
        const auto attributed = Reflex::PrepareSubmit(queue,
            out_of_band ? 0 : submit_reflex_id, submit_info, attribution);
        if (!out_of_band) submit_reflex_id = attributed;
        if (out_of_band) {
            Reflex::OnForeignSubmitBegin(submit_reflex_id);
        } else {
            Reflex::OnRenderSubmitBegin(submit_reflex_id);
        }
    }

    ImGui::Core::TextureManager::Submit();
    decltype(queue.submit(submit_info, info.fence)) submit_result;
    {
        BB_NVTX_SCOPE(BbNvtx::QueueSubmit);
        submit_result = queue.submit(submit_info, info.fence);
    }
    if (submit_result == vk::Result::eErrorDeviceLost) {
        instance.LogDeviceLost();
    }
    if (trace_reflex && submit_reflex_id) {
        if (out_of_band) {
            Reflex::OnForeignSubmitEnd(submit_reflex_id);
        } else {
            Reflex::OnRenderSubmitEnd(submit_reflex_id);
        }
    }
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");
}

void Scheduler::SubmitExecution(SubmitInfo& info) {
    BB_NVTX_SCOPE(BbNvtx::Submit);
    const u64 signal_value = work_semaphore.NextTick();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        profiler_scope->~VkCtxScope();
        TracyVkCollect(profiler_ctx, current_cmdbuf);
    }
#endif

    if (on_submit) {
        on_submit(info);
    }

    EndRendering();
    // Flush our queued stream copies to the copy pool BEFORE SyncRecording() so copy workers
    // run in parallel while we wait for the Vulkan recorder thread to finish its last chunk.
    BbCopy::FlushBatch();
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        // Until the next submission's first timestamp: mostly the GPU waiting for it.
        profiler->Mark(0x5B317ull, [] { return std::string{"(between submissions: GPU idle)"}; });
    }
    // Also runs the submissions FlushAsync() queued before this one: the queue gets them in order.
    SyncRecording();
    // Guest memory copies into staging read by this submission (copy threads).
    WaitHostCopies();
    const bool read_barrier = host_read_barrier.exchange(false, std::memory_order_relaxed);
    QueueSubmission(current_cmdbuf, info, signal_value, read_barrier, recording_id.RecordingId(),
                    is_out_of_band, use_present_queue);

    work_semaphore.Refresh();
    AllocateWorkerCommandBuffers();

    // Apply pending operations
    PopPendingOperations();
}

void Scheduler::FlushAsync() {
    if (!async_submit || !IsRecordingDeferred()) {
        Flush();
        return;
    }
    BB_NVTX_SCOPE(BbNvtx::SubmitQueued);
    // As SubmitExecution up to the submission itself: the tick first (on_submit reads it), then
    // the commands that end the buffer, all on this thread.
    const u64 signal_value = work_semaphore.NextTick();
    SubmitInfo info{};
    if (on_submit) {
        on_submit(info);
    }
    EndRendering();
    BbCopy::FlushBatch();
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        profiler->Mark(0x5B317ull, [] { return std::string{"(between submissions: GPU idle)"}; });
    }
    const bool read_barrier = host_read_barrier.exchange(false, std::memory_order_relaxed);
    // The submission is a command of its own, after the buffer's last one: the recording thread ends
    // the buffer, submits it and begins the next, which the commands recorded after this one go into
    // (RecordChunk::Execute reads current_cmdbuf again for each command). If on_submit switched to
    // direct recording, Record() runs it here and now, which is the synchronous submission.
    Record([this, info, signal_value, read_barrier, reflex_id = recording_id.RecordingId(),
            out_of_band = is_out_of_band,
            present_queue = use_present_queue](vk::CommandBuffer cmdbuf) mutable {
        BB_NVTX_SCOPE(BbNvtx::RecSubmit);
        {
            // This submission's guest memory copies: the recording thread ran its own
            // (RecordHostCopy) before this command; the copy threads' are waited for here. This
            // also waits for copies started after the submission was queued: later, never earlier.
            BB_NVTX_SCOPE(BbNvtx::SubmitHostCopies);
            BbCopy::WaitAsync();
        }
        QueueSubmission(cmdbuf, info, signal_value, read_barrier, reflex_id, out_of_band,
                        present_queue);
        work_semaphore.Refresh();
        // Command buffers are allocated and begun on the thread that records into them: a command
        // pool is externally synchronized, and this thread may be recording from it now.
        BeginCommandBuffer();
    });
    KickRecording(true);
    // The next buffer's recording state belongs to this thread.
    BeginRecordingState();
    PopPendingOperations();
}

void Scheduler::PriorityPendingOpsThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadPS4:GpuSchedPriorityPendingOpsRunner");

    while (!stoken.stop_requested()) {
        PendingOp op;
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops_cv.wait(lk, stoken,
                                         [this] { return !priority_pending_ops.empty(); });
            if (stoken.stop_requested()) {
                break;
            }

            op = std::move(priority_pending_ops.front());
            priority_pending_ops.pop();
        }

        work_semaphore.Wait(op.gpu_tick);
        if (stoken.stop_requested()) {
            break;
        }

        op.callback();
    }
}

void DynamicState::Commit(const Instance& instance, const vk::CommandBuffer& cmdbuf) {
    // A null command buffer only updates the dirty flags, exactly as recording would.
    CommitWith(instance.IsDepthBoundsSupported(), instance.IsDynamicColorWriteMaskSupported(),
               instance.IsAttachmentFeedbackLoopLayoutSupported(), [&](auto&& command) {
                   if (cmdbuf) {
                       command(cmdbuf);
                   }
               });
}

} // namespace Vulkan
