#include "../../../shim/bbport_diagnostics.h"
// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include "common/bytes_equal.h"
#include "bbport_cpu.h"
#include "bbport_nvtx.h"
#include "bbport_phase.h"
#include <cstring>
#include <cstdlib>
#include <optional>
#include <set>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <xxhash.h>
#include "video_core/renderer_vulkan/ui_composition.h"
#include "bbport_settings.h"
#include "bbport_frame_info.h"
#include "bbport_motion_blur.h"
extern "C" int runtime_motion_blur_clock(float*, uint64_t*);
#include "bbport_toggles.h"
#include "bbport_texture_audit.h"
#include "bbport_frametrace.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "common/debug.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pm4_cmds.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "bbport_recent.h"
#include "video_core/renderer_vulkan/vk_drive_motion.h"
#include "video_core/renderer_vulkan/vk_cube_lod_check.h"
#include "video_core/texture_cache/sampler.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vehicle_motion_policy.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "bbport_threads.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"

namespace Vulkan {

namespace {
DriveMotion* g_drive_motion = nullptr;
bool g_taa_noted = false; ///< BindBuffers noted the anti-aliasing camera last time (its threads, one at a time)
// The game's anti-aliasing pass carries its camera matrices: frame generation takes its motion
// vectors from them.
void NoteTaaBuffer(u64 hash, u32 slot, const void* data, u32 size) {
    // The anti-aliasing pass has several variants (by resolution): recognise its two constant
    // buffers by size and content. Slot 0: a 4x4 affine move, then matrices. Slot 1: the
    // projection at dword 48 (reversed Z, infinite far plane).
    if (!g_drive_motion || slot > 1 || !data) {
        return;
    }
    std::array<float, 128> f{};
    if (slot == 0 && size == 416) {
        std::memcpy(f.data(), data, 104 * sizeof(float));
        if (f[3] != 0.0f || f[7] != 0.0f || f[11] != 0.0f || f[15] != 1.0f) {
            return;
        }
    } else if (slot == 1 && size == 512) {
        std::memcpy(f.data(), data, 128 * sizeof(float));
        if (!(f[48] > 0.1f && f[48 + 5] > 0.1f && f[48 + 11] == -1.0f && f[48 + 14] > 0.0f &&
              f[48 + 14] < 1.0f)) {
            return;
        }
    } else {
        return;
    }
    g_drive_motion->OnTaaConstants(slot, f.data(), size / 4);
}
// Validate the motion-blur pass independently of resolution / shader permutation.
// It consumes camera constants, post-process constants, and 64 object motion matrices.
bool MotionBlurConstants(const Shader::Info& stage, u32 index, u64 size) {
    if (BbSettings::Get().motion_blur_reference.load() == 0 ||
        stage.sw_stage != Shader::SwStage::Fragment || index != 1 ||
        size != DriveMotionBlur::Bytes || stage.buffers.size() < 3) return false;
    return !stage.buffers[0].IsSpecial() && !stage.buffers[2].IsSpecial() &&
           stage.buffers[0].GetSharp(stage).GetSize() == 512 &&
           stage.buffers[2].GetSharp(stage).GetSize() == 12288;
}
bool CorrectMotionBlur(const Shader::Info& stage, void* data, u64 size) {
    const int reference = BbSettings::Get().motion_blur_reference.load();
    float raw_dt=0; uint64_t stamp=0;
    runtime_motion_blur_clock(&raw_dt,&stamp);
    static thread_local DriveMotionBlur::IntervalHistory history;
    const float dt = history.Observe(stamp,raw_dt);
    if (!DriveMotionBlur::Correct(data, size, dt, reference)) return false;
    static std::atomic<int> logged_reference{};
    if (logged_reference.exchange(reference) != reference) {
        std::printf("MotionBlur: %s shader=%08x simulated_dt=%.6f coefficient=%.6f\n",
                    reference == 30 ? "Slow" : "Fast", u32(stage.pgm_hash), dt,
                    reinterpret_cast<const float*>(data)[DriveMotionBlur::ExposureWord]);
        std::fflush(stdout);
    }
    return true;
}
} // namespace


static Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // TODO(roamic): Add support for multiple viewports and geometry shaders when ViewportIndex
    // is encountered and implemented in the recompiler.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    return push_data;
}

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       AmdGpu::Liverpool* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_manager{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_manager},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_manager},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    // Before the rasterizer is bound: Liverpool enqueues buffers only once it sees it.
    draw_prep = std::make_unique<DrawPreparation>(pipeline_cache);
    scene_targets = std::make_unique<SceneTargets>(instance, scheduler, runtime, texture_cache);
    if (BB_DIAGNOSTICS && instance.IsBufferMarkerSupported()) {
        crumb_buffer = std::make_unique<VideoCore::Buffer>(instance, 0, 256, VideoCore::MemoryType::HostUncached,
                                                          "Breadcrumbs");
        if (crumb_buffer->mapped_data.data()) {
            BbRecent::crumb = reinterpret_cast<volatile u32*>(crumb_buffer->mapped_data.data());
            *BbRecent::crumb = 0;
        }
    }
    // Object motion first: it fixes the buffer addresses the motion shader variants embed.
    object_motion = std::make_unique<ObjectMotion>(instance, scheduler);
    camera_motion = std::make_unique<CameraMotion>(instance, scheduler, texture_cache, runtime);
    camera_motion->SetObjectMotion(object_motion.get());
    upscaler = std::make_unique<TemporalUpscaler>(instance, scheduler, texture_cache, runtime,
                                                  *camera_motion, *scene_targets);
    g_drive_motion = &upscaler->GetDriveMotion();
    drive_aa = std::make_unique<DriveAA>(instance, scheduler, texture_cache, runtime,
                                         upscaler->GetDriveMotion(), *camera_motion);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);

    GpuProfiler::Init(instance, scheduler);
    if (DrawPipeWanted()) {
        constant_ring = std::make_unique<ConstantRing>(instance, scheduler);
        // bbport: BB_RING_DEDUP: 1 (default) binds repeated constant copies again (CollectRingBindings), 0 copies
        // every binding, 2 also checks every reuse against a fresh read of guest memory and reports mismatches.
        if (const char* env = std::getenv("BB_RING_DEDUP")) {
            ring_dedup = static_cast<u32>(std::strtoul(env, nullptr, 10));
        }
        draw_pipe = std::make_unique<DrawPipe>(&RunDrawPacket, this);
        if (BbStats::PipeCheckEnabled()) {
            static DrawPipe* checked_pipe = nullptr;
            checked_pipe = draw_pipe.get();
            BbStats::pipe_scheduler.store(&scheduler);
            BbStats::pipe_in_flight = [] { return checked_pipe && checked_pipe->InFlight(); };
        }
    }
    // bbport: this thread joins the texture binding helper before it changes image state.
    if (bind_helper.Available()) {
        runtime.SetImageAccessHook(&JoinBindHelper, this);
    }
    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        buffer_cache.ApplyQueuedStores();
        buffer_cache.RecordEarlyReadbacks();
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });
}

Rasterizer::~Rasterizer() = default;

inline const AmdGpu::Regs& Rasterizer::Regs() const {
    return stage_regs ? *stage_regs : liverpool->regs;
}

inline AmdGpu::CbDbExtent Rasterizer::CbExtent(u32 index) const {
    return stage_regs ? pipe_cb_extent[index] : liverpool->last_cb_extent[index];
}

inline const AmdGpu::ComputeProgram& Rasterizer::CsRegs() const {
    return stage_cs ? *stage_cs : liverpool->GetCsRegs();
}

inline AmdGpu::CbDbExtent Rasterizer::DbExtent() const {
    return stage_regs ? pipe_db_extent : liverpool->last_db_extent;
}

namespace {
/// magic_enum::enum_contains, from a table: it scans every enumerator (per texture per draw).
bool IsKnownFormat(AmdGpu::DataFormat data_fmt, AmdGpu::NumberFormat num_fmt) {
    static const auto tables = [] {
        std::pair<std::array<bool, 256>, std::array<bool, 256>> t{};
        for (const auto value : magic_enum::enum_values<AmdGpu::DataFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.first[static_cast<u32>(value)] = true;
            }
        }
        for (const auto value : magic_enum::enum_values<AmdGpu::NumberFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.second[static_cast<u32>(value)] = true;
            }
        }
        return t;
    }();
    const u32 d = static_cast<u32>(data_fmt), n = static_cast<u32>(num_fmt);
    return d < 256 && n < 256 && tables.first[d] && tables.second[n];
}
} // namespace

bool Rasterizer::FilterDraw() {
    const auto& regs = Regs();
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::EliminateFastClear) {
        // Clears the render target if FCE is launched before any draws
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::FmaskDecompress) {
        // TODO: check for a valid MRT1 to promote the draw to the resolve pass.
        LOG_TRACE(Render_Vulkan, "FMask decompression pass skipped");
        ScopedMarkerInsert("FmaskDecompress");
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve) {
        LOG_TRACE(Render_Vulkan, "Resolve pass");
        Resolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        LOG_TRACE(Render_Vulkan, "Primitive type 'None' skipped");
        ScopedMarkerInsert("PrimitiveTypeNone");
        return false;
    }

    const bool cb_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    const auto depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const auto stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    if (cb_disabled && (depth_copy || stencil_copy)) {
        // Games may disable color buffer and enable force depth/stencil dirty and valid to
        // do a copy from one depth-stencil surface to another, without a pixel shader.
        // We need to detect this case and perform the copy, otherwise it will have no effect.
        LOG_TRACE(Render_Vulkan, "Performing depth-stencil override copy");
        DepthStencilCopy(depth_copy, stencil_copy);
        return false;
    }

    return true;
}

template <typename... Parts>
VideoCore::ImageId Rasterizer::FindTargetMemoized(VideoCore::TextureCache::ImageDesc& desc,
                                                  LastTarget& last, auto&& make_desc,
                                                  const Parts&... parts) {
    static_assert((sizeof(Parts) + ...) <= 256, "target memo key too large");
    // bbport: the key size is fixed per call site: compare inline instead of a CRT memcmp call.
    constexpr u32 KeySize = (sizeof(Parts) + ...);
    std::array<u8, 256> key{};
    u32 key_size = 0;
    const auto append = [&](const auto& part) {
        std::memcpy(key.data() + key_size, &part, sizeof(part));
        key_size += sizeof(part);
    };
    (append(parts), ...);
    const u64 generation = texture_cache.RegistryGeneration();
    const bool memo_enabled = !BbToggle::Disabled(BbToggle::TextureBindingMemo);
    if (memo_enabled && last.generation == generation && last.key_size == key_size &&
        Common::BytesEqual<KeySize>(last.key.data(), key.data())) {
        texture_cache.MarkFound(last.image_id);
        return last.image_id;
    }
    const auto remember = [&](VideoCore::ImageId image_id) {
        last.key = key;
        last.key_size = key_size;
        last.generation = generation;
        last.image_id = image_id;
    };
    u64 hash = 0xCBF29CE484222325ull;
    for (u32 i = 0; i < key_size; i += 8) {
        u64 word;
        std::memcpy(&word, key.data() + i, 8);
        hash = (hash ^ word) * 0x100000001B3ull;
        hash ^= hash >> 29;
    }
    auto& memo = target_memo[hash % target_memo.size()];
    if (memo.generation == generation && memo.key_size == key_size &&
        Common::BytesEqual<KeySize>(memo.key.data(), key.data()) && memo_enabled) {
        desc = memo.desc;
        texture_cache.MarkFound(memo.image_id);
        remember(memo.image_id);
        return memo.image_id;
    }
    make_desc();
    const VideoCore::ImageId image_id = texture_cache.FindImage(desc);
    if (generation == texture_cache.RegistryGeneration()) {
        memo.key = key;
        memo.key_size = key_size;
        memo.generation = generation;
        memo.image_id = image_id;
        memo.desc = desc;
        remember(image_id);
    } else {
        last.generation = ~0ULL;
    }
    return image_id;
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* pipeline) {
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    if (regs.color_control.degamma_enable) {
        LOG_WARNING(Render_Vulkan, "Color buffers require gamma correction");
    }

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (skip_cb_binding || !col_buf || !target_mask || (key.mrt_mask & (1 << cb)) == 0) {
            image_id = {};
            continue;
        }
        const auto& hint = CbExtent(cb);
        const u32 tag = 1;
        image_id = bound_images.emplace_back(FindTargetMemoized(
            desc, last_targets[cb], [&] { std::construct_at(&desc, col_buf, hint); }, tag,
            col_buf, hint));
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    }

    if ((regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
        (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid())) {
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& hint = DbExtent();
        auto& [image_id, desc] = db_desc;
        const u32 tag = 2;
        static const int rt_fast_prep = [] {
            const char* env = std::getenv("BB_RT_FAST");
            return env ? std::atoi(env) : 1;
        }();
        if (rt_fast_prep != 0) {
            const u32 depth_write_key = regs.depth_control.depth_write_enable;
            image_id = bound_images.emplace_back(FindTargetMemoized(
                desc, last_targets[AmdGpu::NUM_COLOR_BUFFERS],
                [&] {
                    std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                                      htile_address, hint);
                },
                tag, regs.depth_buffer, regs.depth_view, depth_write_key, htile_address, hint));
        } else {
            image_id = bound_images.emplace_back(FindTargetMemoized(
                desc, last_targets[AmdGpu::NUM_COLOR_BUFFERS],
                [&] {
                    std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                                      htile_address, hint);
                },
                tag, regs.depth_buffer, regs.depth_view, regs.depth_control, htile_address, hint));
        }
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    } else {
        db_desc.first = {};
    }
    // bbport: the G-buffer pass (5+ color targets) holds the scene depth, and its constants the
    // main camera (shadow passes bind the same layout with the light's camera).
    // DriveClub's scene G-buffer has three color targets. Ignore the optional motion output
    // at slot 7 when identifying those guest targets.
    const u32 guest_color_targets = std::popcount(key.mrt_mask & 0x7f);
    gbuffer_draw = camera_motion->Enabled() && guest_color_targets >= 3 && db_desc.first;
    // HDR output: a 3D scene is drawn in this frame (its G-buffer: three or more targets and depth).
    if (std::popcount(key.mrt_mask) >= 3 && db_desc.first &&
        BbSettings::Get().hdr_output.load(std::memory_order_relaxed)) {
        hdr_scene = true;
    }
    if (gbuffer_draw) {
        camera_motion->OnGBufferPass(db_desc.first);
    }
    // The overlay's Render size: the scene is the largest G-buffer pass (three color targets and a depth target),
    // also when it is as large as the output. Otherwise a half-size pass of the frame was shown for it whenever the
    // render size equals the output size and the game's own anti-aliasing is on.
    if (std::popcount(key.mrt_mask) == 3 && db_desc.first && cb_descs[0].first) {
        const auto& scene_size = texture_cache.GetImage(db_desc.first).info.size;
        BbFrame::NoteScene(scene_size.width, scene_size.height);
    }
    // Frame generation: the G-buffer pass (three color targets and a depth target) holds the scene depth.
    if ((BbSettings::Get().frame_gen != BbSettings::FrameGenOff || drive_aa->Active()) &&
        guest_color_targets == 3 &&
        db_desc.first && cb_descs[0].first) {
        // The biggest one of the frame: the mirror and reflection probe scenes use the same layout.
        const auto& size = texture_cache.GetImage(db_desc.first).info.size;
        if (u64(size.width) * size.height >= fg_depth_area) {
            fg_depth = db_desc.first;
            fg_depth_area = u64(size.width) * size.height;
        }
    }
    if (upscaler->Enabled() && cb_descs[0].first) {
        upscaler->OnColorTarget(cb_descs[0].first);
    }
    // bbport: scene color: a full-size RGBA16F target drawn with the scene depth.
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth() &&
        cb_descs[0].first && std::popcount(key.mrt_mask) <= 2) {
        const auto& color = texture_cache.GetImage(cb_descs[0].first);
        const auto& depth = texture_cache.GetImage(db_desc.first);
        if (color.info.pixel_format == vk::Format::eR16G16B16A16Sfloat &&
            color.info.size.width == depth.info.size.width &&
            color.info.size.height == depth.info.size.height) {
            upscaler->OnSceneColor(cb_descs[0].first);
            // Blended geometry without depth writes (not full-screen passes): transparents and
            // effects start. Blended layers writing depth (decals, wet/blood ground) are
            // surfaces and stay in the history.
            if (regs.blend_control[0].enable && !regs.color_buffers[0].info.blend_bypass &&
                !regs.depth_control.depth_write_enable &&
                (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
                upscaler->OnBlendedSceneDraw();
            } else if (regs.num_indices <= 6 && regs.num_instances.NumInstances() <= 1) {
                // A full-screen pass over the scene (the fog composite): the transparents are in.
                upscaler->OnSceneComposite();
            }
        }
    }
}

static std::pair<u32, u32> GetDrawOffsets(
    const AmdGpu::Regs& regs, const Shader::Info& info,
    const std::optional<Shader::Gcn::FetchShaderData>& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (fetch_shader) {
        if (vertex_offset == 0 && fetch_shader->vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader->vertex_offset_sgpr];
        }
        if (fetch_shader->instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader->instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

void Rasterizer::EliminateFastClear() {
    auto& col_buf = Regs().color_buffers[0];
    if (!col_buf || !col_buf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc desc(col_buf, CbExtent(0));
    const auto image_id = texture_cache.FindImage(desc);
    const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
    if (!texture_cache.IsMetaCleared(col_buf.CmaskAddress(), col_buf.view.slice_start)) {
        return;
    }
    for (u32 slice = col_buf.view.slice_start; slice <= col_buf.view.slice_max; ++slice) {
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
    }
    auto& image = texture_cache.GetImage(image_id);
    const auto clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);

    ScopeMarkerBegin(fmt::format("EliminateFastClear:MRT={:#x}:M={:#x}", col_buf.Address(),
                                 col_buf.CmaskAddress()));
    runtime.ClearImage(&image, desc.view_info.range, clear_value);
    ScopeMarkerEnd();
}

// bbport: two-stage draw pipeline (vk_draw_pipe.h). Packet layout, 8-byte aligned parts:
// DrawPacket, u16 block indices, u32 block words (RegDirty::BlockWords each), then per stage a
// PacketStage with its user data and flattened user data, then (verification) the full file.
namespace {
enum class PacketKind : u32 { Draw, Task, Dispatch, Special, Indirect, IndirectDispatch };
struct TaskPacket {
    PacketKind kind;
    u32 size;
    Rasterizer::OrderedTask task;
};
struct DrawPacket {
    PacketKind kind;
    const Pipeline* pipeline;
    const PreparedDraw* prepared;
    u32 index_offset;
    u8 is_indexed;
    u8 regs_reset;
    u16 num_blocks;
    u32 num_stages;
    u32 verify;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
    u64 ring_end; ///< constant ring position after this packet's copies
};
struct PacketStage {
    const Shader::Info* info;
    VAddr pgm_base;
    u32 ud_size;
    u32 flat_size;
    u32 num_ring;
    u32 num_pointer_reads; ///< fetch V#s read through user-data pointers (Info::PointerRead)
};
constexpr u32 AlignPacket(u32 size) {
    return (size + 7) & ~7u;
}
u32 VerifyInterval() {
    static const u32 interval = [] {
        const char* env = BB_DIAGNOSTIC_ENV("BB_PIPE_VERIFY");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    return interval;
}
} // namespace

bool Rasterizer::DrawPipeWanted() {
    const char* env = std::getenv("BB_DRAW_PIPE");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Stage B spins while draws flow. Measured ahead with 16 threads (+19%) and with 4 cores /
    // 8 threads (taskset, Steam Deck-like: +18%).
    return BbThreads::Available() >= 8;
}

bool Rasterizer::UseDrawPipe() const {
    return draw_pipe && !host_markers_enabled && !BbToggle::Disabled(BbToggle::DrawPipeline);
}

bool Rasterizer::OnStageA() const {
#ifdef _WIN32
    // bbport (Windows): libc++ compares std::thread::id through winpthreads' pthread_equal,
    // which asks the kernel (GetThreadId) for both threads: two system calls per check, many
    // per draw. The numeric thread id comes from the TEB.
    return static_cast<u32>(gettid()) == liverpool->GetGpuCommandProcessorThreadId();
#else
    return std::this_thread::get_id() == liverpool->GetGpuCommandProcessorThread();
#endif
}

namespace {
/// Stage A: cycles waited per drain site (BB_FRAME_STATS), keyed by function name and line.
std::unordered_map<const char*, std::unordered_map<u32, u64>> drain_sites;
} // namespace

void Rasterizer::DrainDrawPipe(u32 reason, u32 line, const char* function) {
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    static const bool stats = BB_DIAGNOSTIC_ENV("BB_FRAME_STATS") != nullptr;
    if (!stats) {
        draw_pipe->Drain(reason);
        return;
    }
    const u64 before = draw_pipe->drain_cycles;
    draw_pipe->Drain(reason);
    if (const u64 waited = draw_pipe->drain_cycles - before) {
        drain_sites[function][line] += waited;
    }
}

bool Rasterizer::IsGpuSideThread() const {
    return OnStageA() || DrawPipe::OnStageB();
}

bool Rasterizer::IsGpuSideThreadId(u32 tid) const {
    // The userfaultfd thread handles the fault while the faulting thread waits: without locks
    // only if that thread owns the caches. The GPU command thread does not while the draw
    // recording thread may be running, so its faults take the locked path of guest threads.
    if (draw_pipe) {
        return tid == draw_pipe->StageBThreadId();
    }
    return tid == liverpool->GetGpuCommandProcessorThreadId();
}

void Rasterizer::NotePendingGpuWrite(VAddr address, u64 size) {
    if (!draw_pipe || !size) {
        return;
    }
    // Draws write the same buffers over and over: an entry for the range only moves on.
    // bbport: noted while the writing packet is built (before Begin/Commit): Head() is still the end of the
    // previous packet, already reached after any drain, so the next draw could copy the stale CPU bytes into
    // the constant ring. Unreachable until the packet is committed (ResolvePendingWrites).
    const u64 position = UnresolvedWrite;
    const VAddr end = address + size;
    for (auto& write : pending_writes) {
        if (address <= write.end && write.begin <= end) {
            write.begin = std::min(write.begin, address);
            write.end = std::max(write.end, end);
            write.position = position;
            pending_min = std::min(pending_min, address);
            pending_max = std::max(pending_max, end);
            return;
        }
    }
    pending_writes.push_back({address, end, position});
    pending_min = std::min(pending_min, address);
    pending_max = std::max(pending_max, end);
}

void Rasterizer::ResolvePendingWrites() {
    for (auto& write : pending_writes) {
        if (write.position == UnresolvedWrite) {
            write.position = draw_pipe->Head();
        }
    }
}

bool Rasterizer::PendingWriteOverlaps(VAddr address, u64 size) {
    if (pending_writes.empty() || address >= pending_max || address + size <= pending_min) {
        return false;
    }
    const u64 consumed = draw_pipe->Consumed();
    // Now and then drop entries whose writes the recording thread has done: the bounds shrink.
    if ((++pending_checks & 63) == 0) {
        std::erase_if(pending_writes, [consumed](const PendingWrite& write) {
            return consumed >= write.position;
        });
        pending_min = ~VAddr{0};
        pending_max = 0;
        for (const auto& write : pending_writes) {
            pending_min = std::min(pending_min, write.begin);
            pending_max = std::max(pending_max, write.end);
        }
    }
    const VAddr end = address + size;
    for (const auto& write : pending_writes) {
        if (address < write.end && write.begin < end && write.position > consumed) {
            return true;
        }
    }
    return false;
}

#if BB_NVTX
// Profiling builds: BB_RING_STATS=1 prints, each second, what the constant ring copies on stage A
// (CollectRingBindings): how many copies repeat an address and size already copied since the last packet run in
// order with the draws (fences, WriteData, DMA: points after which the guest may have rewritten memory), and how
// many copy the same bytes as the previous copy of that address. Hashes a scratch copy of the source: the ring
// itself may be write-combined VRAM, too slow to read.
namespace RingStats {
inline u64 sync_epoch = 0; ///< stage A: bumped by every packet run in order with the draws (RunInOrder)
struct Last {
    u64 hash;
    u64 epoch;
};
inline bool On() {
    static const bool on = std::getenv("BB_RING_STATS") != nullptr;
    return on;
}
inline void Note(Core::MemoryManager* memory, u64 key, const void* source, VAddr address, u64 size) {
    static std::unordered_map<u64, Last> last;
    static u64 copies, bytes, flat, flat_bytes, rep_epoch, rep_epoch_bytes, same, same_bytes, same_epoch,
        same_epoch_bytes, epoch_start;
    static auto window = std::chrono::steady_clock::now();
    thread_local std::vector<u8> scratch;
    const void* data = source;
    if (!source) {
        scratch.resize(size);
        memory->CopySparseMemory(address, scratch.data(), size);
        data = scratch.data();
    }
    const u64 hash = XXH3_64bits(data, size);
    ++copies;
    bytes += size;
    if (source) {
        ++flat;
        flat_bytes += size;
    }
    auto [it, fresh] = last.try_emplace(key ^ (size << 48), Last{hash, sync_epoch});
    if (!fresh) {
        const bool epoch_hit = it->second.epoch == sync_epoch;
        const bool content_hit = it->second.hash == hash;
        rep_epoch += epoch_hit;
        rep_epoch_bytes += epoch_hit ? size : 0;
        same += content_hit;
        same_bytes += content_hit ? size : 0;
        same_epoch += epoch_hit && content_hit;
        same_epoch_bytes += epoch_hit && content_hit ? size : 0;
        it->second = {hash, sync_epoch};
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - window >= std::chrono::seconds(1)) {
        const double s = std::chrono::duration<double>(now - window).count();
        const auto kb = [s](u64 b) { return b / 1024.0 / s; };
        std::printf("Ring stats/s: %.0f copies %.0f KiB (flat user data %.0f, %.0f KiB) | same addr+size since last "
                    "sync %.0f (%.0f KiB) | same bytes as last copy of it %.0f (%.0f KiB), of those since last sync "
                    "%.0f (%.0f KiB) | sync points %.0f | keys %zu\n",
                    copies / s, kb(bytes), flat / s, kb(flat_bytes), rep_epoch / s, kb(rep_epoch_bytes), same / s,
                    kb(same_bytes), same_epoch / s, kb(same_epoch_bytes), (sync_epoch - epoch_start) / s,
                    last.size());
        copies = bytes = flat = flat_bytes = rep_epoch = rep_epoch_bytes = same = same_bytes = same_epoch =
            same_epoch_bytes = 0;
        epoch_start = sync_epoch;
        window = now;
        if (last.size() > (1u << 20)) {
            last.clear();
        }
    }
}
} // namespace RingStats

// Profiling builds: BB_DRAW_CENSUS=1 prints, every two seconds, how the recorded draws group (stage B): how many
// consecutive draws share the render pass, then also the pipeline, then also every texture of every stage (what a
// merged draw would need to share), as the share of draws in runs of at least 2/5/9/17/33; the passes with the
// most draws a frame; and the texture set memo's hits and misses by reason.
namespace DrawCensus {
inline bool On() {
    static const bool on = std::getenv("BB_DRAW_CENSUS") != nullptr;
    return on;
}
struct Level {
    u64 key = 0;
    u32 len = 0;
    u64 runs = 0;
    std::array<u64, 8> draws_in{}; ///< draws in runs of length 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65+
};
struct Pass {
    u64 draws = 0;
    u32 width = 0, height = 0, colors = 0;
    bool depth = false;
};
// 0-2 from Note (pass, pipeline, textures); 3-5 from Finish, at the draw's resource binding: buffer descriptors,
// push constants, vertex/index buffers (handles and vertex offsets; index offset and counts may differ). A run at
// level 5 could be one multi-draw.
inline std::array<Level, 7> levels; // 6: textures + push data, buffers ignored
inline u64 pending_key = 0;
inline bool pending = false;
inline std::unordered_map<u64, Pass> passes;
inline u64 frames = 0, draws = 0, images = 0;
inline u64 last_hits = 0, last_misses = 0, last_revalidated = 0;
inline std::array<u64, 4> last_why{};

inline void EndRun(Level& level) {
    if (level.len) {
        const u32 bucket = level.len <= 1 ? 0 : std::min<u32>(7, std::bit_width(level.len - 1));
        level.draws_in[bucket] += level.len;
        ++level.runs;
        level.len = 0;
    }
}

inline void Frame() {
    ++frames;
}

/// The rest of a noted draw's keys (levels 3-5), when it binds its resources.
inline void Finish(u64 buffers_key, u64 push_key, u64 geometry_key) {
    if (!pending) {
        return;
    }
    pending = false;
    u64 key = pending_key;
    const u64 parts[3] = {buffers_key, push_key, geometry_key};
    for (u32 i = 3; i < 6; ++i) {
        key = (key ^ parts[i - 3]) * 0xFF51AFD7ED558CCDull + i;
        auto& level = levels[i];
        if (level.len && level.key == key) {
            ++level.len;
        } else {
            EndRun(level);
            level.key = key;
            level.len = 1;
        }
    }
    const u64 tex_push = (pending_key ^ push_key) * 0xC2B2AE3D27D4EB4Full + 6;
    auto& level = levels[6];
    if (level.len && level.key == tex_push) {
        ++level.len;
    } else {
        EndRun(level);
        level.key = tex_push;
        level.len = 1;
    }
}

inline void Note(const GraphicsPipeline* pipeline, const RenderState& state, u64 set_hits, u64 set_misses,
                 const std::array<u64, 4>& why, u64 revalidated) {
    const u64 pass_key = XXH3_64bits(&state, sizeof(state));
    u64 tex_key = 0;
    u32 num_images = 0;
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        for (const auto& image : stage->images) {
            tex_key = (tex_key ^ ImageDescHash(image.GetSharp(*stage), image)) * 0xFF51AFD7ED558CCDull;
            ++num_images;
        }
    }
    ++draws;
    images += num_images;
    const u64 pipe = reinterpret_cast<u64>(pipeline) * 0x9E3779B97F4A7C15ull;
    const u64 keys[3] = {pass_key, pass_key ^ pipe, pass_key ^ pipe ^ (tex_key * 0xC2B2AE3D27D4EB4Full)};
    for (u32 i = 0; i < 3; ++i) {
        auto& level = levels[i];
        if (level.len && level.key == keys[i]) {
            ++level.len;
        } else {
            EndRun(level);
            level.key = keys[i];
            level.len = 1;
        }
    }
    pending_key = keys[2];
    pending = true;
    auto& pass = passes[pass_key];
    ++pass.draws;
    pass.width = state.width;
    pass.height = state.height;
    pass.colors = state.num_color_attachments;
    pass.depth = state.depth_stencil_attachment.image_view != vk::ImageView{};

    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(2) || frames == 0) {
        return;
    }
    window = now;
    const double f = double(frames);
    std::printf("Draw census: %.0f draws/frame, %.1f textures/draw, %zu passes, %.1f passes/frame\n", draws / f,
                double(images) / std::max<u64>(1, draws), passes.size(), passes.size() / f);
    static constexpr const char* names[7] = {"same pass", "+ same pipeline", "+ same textures",
                                             "+ same buffers", "+ same push data", "+ same vtx/idx bufs",
                                             "tex + push only"};
    for (u32 i = 0; i < 7; ++i) {
        auto& level = levels[i];
        u64 total = 0;
        for (const u64 d : level.draws_in) {
            total += d;
        }
        const auto at_least = [&](u32 bucket) {
            u64 d = 0;
            for (u32 b = bucket; b < 8; ++b) {
                d += level.draws_in[b];
            }
            return total ? 100.0 * d / total : 0.0;
        };
        std::printf("  %-16s mean run %.1f draws; draws in runs >=2 %.0f%%, >=5 %.0f%%, >=9 %.0f%%, >=17 %.0f%%, "
                    ">=33 %.0f%%\n",
                    names[i], level.runs ? double(total) / level.runs : 0.0, at_least(1), at_least(3), at_least(4),
                    at_least(5), at_least(6));
        level.draws_in = {};
        level.runs = 0;
    }
    std::vector<std::pair<u64, Pass>> top(passes.begin(), passes.end());
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
    std::printf("  top passes (draws/frame, size, colour targets, depth):");
    for (size_t i = 0; i < std::min<size_t>(top.size(), 10); ++i) {
        const auto& p = top[i].second;
        std::printf(" %.0f@%ux%u c%u%s", p.draws / f, p.width, p.height, p.colors, p.depth ? "d" : "");
    }
    std::printf("\n");
    const u64 dh = set_hits - last_hits, dm = set_misses - last_misses;
    std::printf("  texture set memo: %.0f hits (%.0f kept across image changes), %.0f misses a frame; misses: other "
                "set %.0f, cache generation %.0f, image changed %.0f, other %.0f\n",
                dh / f, (revalidated - last_revalidated) / f, dm / f, (why[0] - last_why[0]) / f,
                (why[1] - last_why[1]) / f, (why[2] - last_why[2]) / f, (why[3] - last_why[3]) / f);
    last_revalidated = revalidated;
    std::fflush(stdout);
    last_hits = set_hits;
    last_misses = set_misses;
    last_why = why;
    passes.clear();
    frames = draws = images = 0;
}
} // namespace DrawCensus
#endif

void Rasterizer::CollectRingBindings(const Shader::Info& stage, const PreparedDraw* prepared,
                           boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>& out) {
    const PreparedStage* prepared_stage = nullptr;
    if (prepared && !BbToggle::Disabled(BbToggle::PreparedResources)) {
        for (u32 i = 0; i < prepared->num_stages; ++i) {
            const auto& candidate = prepared->stages[i];
            if (&candidate.program->info == &stage &&
                candidate.num_buffers == stage.buffers.size()) {
                prepared_stage = &candidate;
                break;
            }
        }
    }
    const u64 alignment = std::max<u64>(instance.StorageMinAlignment(),
                                        instance.UniformMinAlignment());
    BbPhase::Seq rgseq; // BB_B_PHASES (profiling builds), stage A: per ring buffer
    const auto copy = [&](u32 index, const void* source, VAddr address, u64 size) {
        rgseq.Next(BbPhase::ARgMemo);
        const bool motion_blur = MotionBlurConstants(stage, index, size);
        // bbport: the bindings the CPU reads again (the anti-aliasing camera check's 416/512-byte slots 0 and 1, the
        // 864-byte camera motion constants, the cube prefilter's LOD, the motion-blur correction) are written to the
        // ring's cached copy first when the ring is VRAM: reading write-combined memory back over PCIe cost ~1.5 ms a
        // frame on the draw recording thread with DLAA/DLSS/FSR or frame generation on (the camera check runs then).
        static const bool sniff_always = [] {
            const char* env = std::getenv("BB_TAA_SNIFF");
            return env && env[0] == '1';
        }();
        const bool taa_needed = sniff_always ||
                                BbSettings::Get().frame_gen != BbSettings::FrameGenOff ||
                                drive_aa->Active();
        const bool host_read =
            constant_ring->HasHostCopy() &&
            (motion_blur || size == 864 ||
             (taa_needed && index <= 1 && (size == 416 || size == 512)) ||
             (index == 0 && stage.pgm_hash == 0xc56053b9 && stage.sw_stage == Shader::SwStage::Compute));
        // bbport: BB_RING_DEDUP (default on): the same guest bytes copied since the last ordering point
        // (RingSyncPoint) are in the ring already: bind that copy. In the eight-car rain race 73% of the copies (80%
        // of the bytes, ~9 MB a frame) repeated one since the last ordered packet, all byte for byte; with stream
        // ordering points only, +2.2% FPS and -3.8% CPU time a frame. Only guest memory, never a draw's own patched
        // shadow (motion blur) or the flat user data. BB_RING_DEDUP=2 checks every reuse against guest memory.
        RingMemo* memo = nullptr; // the entry this copy is recorded in
        if (ring_dedup && !source && !motion_blur) {
            RingMemo* set =
                &ring_memo[((address >> 4 ^ address >> 17 ^ size * 0x9E3779B1ull) & (RingMemoSets - 1)) * 2];
            for (u32 way = 0; way < 2 && !memo; ++way) {
                if (set[way].address == address && set[way].size == size) {
                    memo = &set[way]; // this copy's entry, reused or replaced
                }
            }
            if (!memo) {
                // A stale entry (an earlier epoch) first, else the older copy.
                memo = set[0].epoch != ring_epoch ? &set[0]
                       : set[1].epoch != ring_epoch ? &set[1]
                       : set[0].at < set[1].at      ? &set[0]
                                                    : &set[1];
            } else if (memo->epoch == ring_epoch && !RingDumpedSince(memo->dumps, address, size) &&
                       (memo->host_copy || !host_read) && constant_ring->Holds(memo->at)) {
                if (ring_dedup == 2) {
                    thread_local std::vector<u8> fresh;
                    fresh.resize(size);
                    memory->CopySparseMemory(address, fresh.data(), size);
                    ++ring_dedup_hits;
                    if (XXH3_64bits(fresh.data(), size) != memo->hash) {
                        ++ring_dedup_mismatches; // would have bound stale bytes: copy them instead
                        memo->epoch = 0;
                    }
                }
                if (memo->epoch == ring_epoch) {
                    constant_ring->Pin(memo->at);
                    out.push_back({index, static_cast<u32>(size), memo->offset, address, memo->host_copy});
                    BbPhase::Note(BbPhase::EvRingReuse);
                    return;
                }
            }
        }
        rgseq.Next(BbPhase::ARgCopy);
        BbPhase::Note(BbPhase::EvRingCopy);
        BbPhase::Note(BbPhase::EvRingBytes, size);
        const auto offset = constant_ring->Allocate(size, alignment);
        if (!offset) {
            return;
        }
        u8* dst = constant_ring->Data(*offset);
        u8* write = host_read ? constant_ring->HostCopy(*offset) : dst;
        if (source) {
            std::memcpy(write, source, size);
        } else {
            memory->CopySparseMemory(address, write, size);
        }
        rgseq.Next(BbPhase::ARgFinish);
        if (memo) {
            u64 hash = 0;
            if (ring_dedup == 2) {
                // Hash a fresh read of guest memory, not `write`: the ring may be write-combined VRAM.
                thread_local std::vector<u8> fresh;
                fresh.resize(size);
                memory->CopySparseMemory(address, fresh.data(), size);
                hash = XXH3_64bits(fresh.data(), size);
                ++ring_dedup_copies;
            }
            *memo = {address, ring_epoch, ring_dump_count, constant_ring->LastPosition(), hash,
                     static_cast<u32>(size), static_cast<u32>(*offset), host_read};
        }
#if BB_NVTX
        if (RingStats::On()) {
            // Flat user data has no guest address: keyed by the shader and binding instead.
            RingStats::Note(memory, address ? address : (stage.pgm_hash ^ (u64(index) << 56)), source, address,
                            size);
        }
#endif
        // Patch only this draw's shadow, before publishing it to the recording thread.
        if (motion_blur) CorrectMotionBlur(stage, write, size);
        if (host_read) {
            std::memcpy(dst, write, size);
        }
        constant_ring->Flush(*offset, size);
        out.push_back({index, static_cast<u32>(size), *offset, address, host_read});
    };
    for (u32 index = 0; index < stage.buffers.size(); ++index) {
        rgseq.Next(BbPhase::ARgCheck);
        const auto& desc = stage.buffers[index];
        if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::Flatbuf &&
                !stage.flattened_ud_buf.empty()) {
                copy(index, stage.flattened_ud_buf.data(), 0,
                     stage.flattened_ud_buf.size() * sizeof(u32));
            }
            continue;
        }
        const auto vsharp = prepared_stage ? prepared_stage->buffer_sharps[index]
                                           : desc.GetSharp(stage);
        const VAddr address = vsharp.base_address;
        if (address == 0 || vsharp.GetSize() == 0) {
            continue;
        }
        const u64 size = memory->ClampRangeSize(address, vsharp.GetSize());
        if (desc.is_written) {
            NotePendingGpuWrite(address, size);
            continue;
        }
        // The stream path of BufferCache::ObtainBuffer, taken here: small, read-only, not
        // written by the GPU (now or by work still queued for the recording thread).
        if (size == 0 || size > VideoCore::BufferCache::STREAM_THRESHOLD ||
            buffer_cache.IsRegionGpuModified(address, size) || PendingWriteOverlaps(address, size)) {
            continue;
        }
        copy(index, nullptr, address, size);
    }
}

void Rasterizer::PostDraw(const Pipeline* pipeline, const PreparedDraw* used_prepared,
                          bool is_indexed, u32 index_offset, const AmdGpu::ComputeProgram* cs,
                          const IndirectDraw* indirect) {
    BbPhase::Scope phase_postdraw{BbPhase::APostDraw}; // BB_B_PHASES (profiling builds), stage A
    BbPhase::Seq pdseq;
    pdseq.Next(BbPhase::APdPrep);
    auto& dirty = liverpool->pipe_dirty;
    if (!pipe_synced) {
        // Stage B has not run yet: its register copy starts as this one.
        pipe_regs = liverpool->regs;
        dirty.Clear();
        pipe_synced = true;
    }
    std::array<u16, AmdGpu::RegDirty::NumBlocks> blocks;
    u32 num_blocks = 0;
    dirty.blocks.ForEach([&](u32 block) { blocks[num_blocks++] = static_cast<u16>(block); });
    const auto stages =
        pipeline ? pipeline->GetStages() : std::span<const Shader::Info* const>{};
    // Constants: copied here into the ring, the recording thread only binds them.
    thread_local std::array<boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>,
                            Shader::MaxStageTypes>
        rings;
    // bbport: the vertex V#s, read now through the user-data pointer: stage B binds these, so the constant
    // engine may dump new tables over the old ones without waiting for B (BB_PIPE_CE_NODRAIN).
    thread_local boost::container::static_vector<Shader::Info::PointerRead, 32> pointer_reads;
    pointer_reads.clear();
    const Shader::Info* fetch_stage = nullptr;
    if (pipeline && !cs) {
        const auto* graphics = static_cast<const GraphicsPipeline*>(pipeline);
        const auto& fetch = graphics->GetFetchShader();
        const auto* vs = stages.size() > u32(Shader::SwStage::Vertex)
                             ? stages[u32(Shader::SwStage::Vertex)] : nullptr;
        if (fetch && vs && fetch->attributes.size() <= pointer_reads.capacity()) {
            fetch_stage = vs;
            for (const auto& attrib : fetch->attributes) {
                Shader::Info::PointerRead read{attrib.sgpr_base, attrib.dword_offset, 0, {}};
                const auto raw = vs->ReadUdReg<AmdGpu::Buffer>(attrib.sgpr_base, attrib.dword_offset);
                static_assert(sizeof(raw) == sizeof(read.words));
                std::memcpy(read.words, &raw, sizeof(read.words));
                pointer_reads.push_back(read);
            }
        }
    }
    // bbport: every range a stage of this draw writes is noted before any read-only binding is copied into the
    // ring: a read copied first would no longer alias a write declared by a later binding or stage.
    if (constant_ring && !BbToggle::Disabled(BbToggle::ConstantRing)) {
        for (const auto* stage : stages) {
            if (!stage) {
                continue;
            }
            for (const auto& desc : stage->buffers) {
                if (desc.IsSpecial() || !desc.is_written) {
                    continue;
                }
                const auto vsharp = desc.GetSharp(*stage);
                if (vsharp.base_address != 0 && vsharp.GetSize() != 0) {
                    NotePendingGpuWrite(vsharp.base_address,
                                        memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize()));
                }
            }
        }
    }
    pdseq.Next(BbPhase::APdRing);
    u32 num_stages = 0;
    u32 size = sizeof(DrawPacket) + AlignPacket(num_blocks * sizeof(u16)) +
               num_blocks * AmdGpu::RegDirty::BlockWords * sizeof(u32);
    for (const auto* stage : stages) {
        if (stage) {
            auto& ring = rings[num_stages];
            ring.clear();
            if (constant_ring && !BbToggle::Disabled(BbToggle::ConstantRing)) {
                CollectRingBindings(*stage, used_prepared, ring);
            }
            ++num_stages;
            size += sizeof(PacketStage) +
                    AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                                sizeof(u32)) +
                    u32(ring.size() * sizeof(RingBinding));
            if (stage == fetch_stage) {
                size += u32(pointer_reads.size() * sizeof(Shader::Info::PointerRead));
            }
        }
    }
    if (cs) {
        size += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        size += AlignPacket(sizeof(IndirectDraw));
    }
    pdseq.Next(BbPhase::APdPack);
    const u32 interval = VerifyInterval();
    const bool verify = interval && (draw_pipe->packets % interval) == 0;
    if (verify) {
        size += sizeof(AmdGpu::Regs);
    }

    u8* out = draw_pipe->Begin(size);
    u8* const start = out;
    auto& packet = *reinterpret_cast<DrawPacket*>(out);
    packet.kind = cs         ? (indirect ? PacketKind::IndirectDispatch : PacketKind::Dispatch)
                  : indirect ? PacketKind::Indirect
                  : pipeline ? PacketKind::Draw
                             : PacketKind::Special;
    packet.pipeline = pipeline;
    packet.prepared = used_prepared;
    packet.index_offset = index_offset;
    packet.is_indexed = is_indexed;
    packet.regs_reset = dirty.reset;
    packet.num_blocks = static_cast<u16>(num_blocks);
    packet.num_stages = num_stages;
    packet.verify = verify;
    packet.cb_extent = liverpool->last_cb_extent;
    packet.db_extent = liverpool->last_db_extent;
    packet.ring_end = constant_ring ? constant_ring->Position() : 0;
    out += sizeof(DrawPacket);
    std::memcpy(out, blocks.data(), num_blocks * sizeof(u16));
    out += AlignPacket(num_blocks * sizeof(u16));
    for (u32 i = 0; i < num_blocks; ++i) {
        std::memcpy(out,
                    liverpool->regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        out += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    u32 stage_index = 0;
    for (const auto* stage : stages) {
        if (!stage) {
            continue;
        }
        const auto& ring = rings[stage_index++];
        auto& header = *reinterpret_cast<PacketStage*>(out);
        const u32 num_reads = stage == fetch_stage ? u32(pointer_reads.size()) : 0;
        header = {stage,
                  stage->pgm_base,
                  static_cast<u32>(stage->user_data.size()),
                  static_cast<u32>(stage->flattened_ud_buf.size()),
                  static_cast<u32>(ring.size()),
                  num_reads};
        out += sizeof(PacketStage);
        std::memcpy(out, ring.data(), ring.size() * sizeof(RingBinding));
        out += ring.size() * sizeof(RingBinding);
        std::memcpy(out, pointer_reads.data(), num_reads * sizeof(Shader::Info::PointerRead));
        out += num_reads * sizeof(Shader::Info::PointerRead);
        std::memcpy(out, stage->user_data.data(), stage->user_data.size_bytes());
        std::memcpy(out + stage->user_data.size_bytes(), stage->flattened_ud_buf.data(),
                    stage->flattened_ud_buf.size() * sizeof(u32));
        out += AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                           sizeof(u32));
    }
    if (cs) {
        std::memcpy(out, cs, sizeof(AmdGpu::ComputeProgram));
        out += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        std::memcpy(out, indirect, sizeof(IndirectDraw));
        out += AlignPacket(sizeof(IndirectDraw));
    }
    if (verify) {
        std::memcpy(out, &liverpool->regs, sizeof(AmdGpu::Regs));
        out += sizeof(AmdGpu::Regs);
    }
    pdseq.Next(BbPhase::APdPost);
    dirty.Clear();
    // bbport: copies stage A queued for work recorded before this hand-off: stage B may submit it.
    BbCopy::FlushBatch();
    draw_pipe->Commit(static_cast<u32>(out - start));
    ResolvePendingWrites();
    PrintPipeStats();
    if (ring_dedup == 2) {
        static auto window = std::chrono::steady_clock::now();
        if (const auto now = std::chrono::steady_clock::now(); now - window >= std::chrono::seconds(2)) {
            window = now;
            std::printf("Ring dedup check: %llu reuses, %llu copies, %llu reuses whose guest bytes had changed | "
                        "ordering points: stream writes %llu, memory waits %llu, CE dumps %llu, submissions %llu, "
                        "commands %llu\n",
                        static_cast<unsigned long long>(ring_dedup_hits),
                        static_cast<unsigned long long>(ring_dedup_copies),
                        static_cast<unsigned long long>(ring_dedup_mismatches),
                        static_cast<unsigned long long>(ring_sync_sources[0]),
                        static_cast<unsigned long long>(ring_sync_sources[1]),
                        static_cast<unsigned long long>(ring_sync_sources[2]),
                        static_cast<unsigned long long>(ring_sync_sources[3]),
                        static_cast<unsigned long long>(ring_sync_sources[4]));
            std::fflush(stdout);
        }
    }
}

void Rasterizer::RetireSubmission() {
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    while (!pipe_keepalive.empty() && draw_pipe->Reached(pipe_keepalive.front().first)) {
        pipe_keepalive.pop_front();
    }
    if (!draw_pipe->Idle()) {
        pipe_keepalive.emplace_back(draw_pipe->Head(), draw_prep->KeepCurrent());
    }
}

namespace {
int RangeMemWaitMode() {
    static const int mode = [] {
        const char* env = std::getenv("BB_RANGE_MEMWAIT");
        return env ? std::atoi(env) : 1;
    }();
    return mode;
}
} // namespace

bool Rasterizer::RunInOrder(OrderedTask task, const void* data, u32 size, u64 toggle,
                            bool writes_guest_memory, VAddr write_addr, u64 write_size,
                            u8 write_kind) {
#if BB_NVTX
    ++RingStats::sync_epoch;
#endif
    // BB_RING_DEDUP: packets that write guest memory in stream order (WriteData, DMA to memory, compute
    // ReleaseMem) end the reuse of constant copies: the draws after them read what they wrote (stage A waits
    // for them before reading guest memory: last_memory_task below). Fences (EOP/EOS) and flips do not: the guest
    // sees them only when stage B signals them, after stage A has already copied the following draws' constants,
    // so a guest write prompted by one never reached those copies before either.
    if (toggle == BbToggle::PipelinedMemoryWrites && writes_guest_memory) {
        RingSyncPoint();
    }
    if (!UseDrawPipe() || BbToggle::Disabled(toggle)) {
        DrainDrawPipe(DrawPipe::ReasonRasterizer);
        task(*this, static_cast<const u8*>(data));
        return false;
    }
    const u32 total = sizeof(TaskPacket) + AlignPacket(size);
    u8* out = draw_pipe->Begin(total);
    *reinterpret_cast<TaskPacket*>(out) = {PacketKind::Task, size, task};
    std::memcpy(out + sizeof(TaskPacket), data, size);
    BbCopy::FlushBatch();
    draw_pipe->Commit(total);
    ResolvePendingWrites();
    // bbport: BB_MEMWAIT_ALL=1: every PipelinedMemoryWrites task holds back the next selection, as before.
    static const bool all_tasks = [] {
        const char* env = std::getenv("BB_MEMWAIT_ALL");
        return env && env[0] == '1';
    }();
    if (toggle == BbToggle::PipelinedMemoryWrites && (writes_guest_memory || all_tasks)) {
        const u64 pos = draw_pipe->Head();
        last_memory_task = pos;
        if (RangeMemWaitMode() != 0) {
            PrunePendingMemWrites();
            if (!all_tasks && write_addr != 0 && write_size != 0) {
                const VAddr end = write_addr + write_size;
                pending_mem_writes.push_back({write_addr, end, pos, write_kind});
                pending_mem_min = std::min(pending_mem_min, write_addr);
                pending_mem_max = std::max(pending_mem_max, end);
            } else {
                pending_mem_writes.push_back({0, ~VAddr{0}, pos, 0});
                pending_mem_min = 0;
                pending_mem_max = ~VAddr{0};
            }
        }
    }
    return true;
}

namespace {
#if BB_NVTX
struct RangeMemWaitStats {
    u64 skipped = 0, waited = 0, ce_skipped = 0, ce_waited = 0;
    u64 verify_checks = 0, verify_mismatches = 0;
    std::array<u64, 4> waited_kind{};
    std::array<u64, 4> skipped_kind{};
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();

    void MaybeReport(int mode) {
        static const bool on = (mode == 2) || (std::getenv("BB_B_PHASES") != nullptr);
        if (!on) {
            return;
        }
        if (((skipped + waited + ce_skipped + ce_waited) & 0x3FF) != 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window < std::chrono::seconds(2)) {
            return;
        }
        window = now;
        std::printf("RangeMemWait (mode=%d): draw/cs skipped %llu [unk %llu wd %llu dma %llu rel %llu], "
                    "waited %llu [unk %llu wd %llu dma %llu rel %llu] | ce skipped %llu waited %llu",
                    mode, static_cast<unsigned long long>(skipped),
                    static_cast<unsigned long long>(skipped_kind[0]),
                    static_cast<unsigned long long>(skipped_kind[1]),
                    static_cast<unsigned long long>(skipped_kind[2]),
                    static_cast<unsigned long long>(skipped_kind[3]),
                    static_cast<unsigned long long>(waited),
                    static_cast<unsigned long long>(waited_kind[0]),
                    static_cast<unsigned long long>(waited_kind[1]),
                    static_cast<unsigned long long>(waited_kind[2]),
                    static_cast<unsigned long long>(waited_kind[3]),
                    static_cast<unsigned long long>(ce_skipped),
                    static_cast<unsigned long long>(ce_waited));
        if (mode == 2) {
            std::printf(" | verify: %llu checked, %llu mismatches",
                        static_cast<unsigned long long>(verify_checks),
                        static_cast<unsigned long long>(verify_mismatches));
        }
        std::printf("\n");
        std::fflush(stdout);
        skipped = waited = ce_skipped = ce_waited = 0;
        waited_kind = {};
        skipped_kind = {};
    }
};
RangeMemWaitStats g_range_memwait_stats;
#endif
} // namespace

void Rasterizer::PrunePendingMemWrites() {
    if (pending_mem_writes.empty() || !draw_pipe) {
        return;
    }
    const u64 consumed = draw_pipe->Consumed();
    if (consumed >= pending_mem_writes.back().position) {
        pending_mem_writes.clear();
        pending_mem_min = ~VAddr{0};
        pending_mem_max = 0;
        return;
    }
    if (consumed < pending_mem_writes.front().position) {
        return;
    }
    std::erase_if(pending_mem_writes, [consumed](const QueuedMemWrite& w) {
        return consumed >= w.position;
    });
    pending_mem_min = ~VAddr{0};
    pending_mem_max = 0;
    for (const auto& w : pending_mem_writes) {
        pending_mem_min = std::min(pending_mem_min, w.begin);
        pending_mem_max = std::max(pending_mem_max, w.end);
    }
}

u64 Rasterizer::PendingMemWriteOverlapPos(VAddr begin, VAddr end) const noexcept {
    if (pending_mem_writes.empty() || begin >= pending_mem_max || end <= pending_mem_min) {
        return 0;
    }
    u64 pos = 0;
    for (const auto& w : pending_mem_writes) {
        if (begin < w.end && w.begin < end) {
            pos = std::max(pos, w.position);
        }
    }
    return pos;
}

void Rasterizer::WaitQueuedMemoryWrites() {
    // bbport: the selection reads guest memory (SRT walk, fetch V#s, sharps) a queued
    // WriteData or DmaData may still change; only that packet has to have run, not the whole ring.
    if (draw_pipe && last_memory_task && OnStageA()) {
        draw_pipe->WaitFor(last_memory_task);
        PrunePendingMemWrites();
    }
}

void Rasterizer::WaitQueuedMemoryWritesForRange(VAddr address, u64 size) {
    const int mode = RangeMemWaitMode();
    if (mode == 0) {
        WaitQueuedMemoryWrites();
        return;
    }
    if (!draw_pipe || !last_memory_task || !OnStageA() || size == 0) {
        return;
    }
    PrunePendingMemWrites();
    if (pending_mem_writes.empty()) {
        return;
    }
    const u64 pos = PendingMemWriteOverlapPos(address, address + size);
    if (pos != 0) {
        draw_pipe->WaitFor(pos);
        PrunePendingMemWrites();
#if BB_NVTX
        ++g_range_memwait_stats.ce_waited;
        g_range_memwait_stats.MaybeReport(mode);
#endif
    } else {
#if BB_NVTX
        ++g_range_memwait_stats.ce_skipped;
        g_range_memwait_stats.MaybeReport(mode);
#endif
    }
}

bool Rasterizer::WaitQueuedMemoryWritesForDraw() {
    const int mode = RangeMemWaitMode();
    if (mode == 0) {
        WaitQueuedMemoryWrites();
        return false;
    }
    if (!draw_pipe || !last_memory_task || !OnStageA()) {
        return false;
    }
    PrunePendingMemWrites();
    if (pending_mem_writes.empty()) {
        return false;
    }
    const auto& regs = Regs();
    u64 wait_pos = 0;
    constexpr u64 kStageReadWindow = 0x10000; // 64 KiB conservative window for shader/SRT/fetch
    for (u32 stage_idx = 0; stage_idx < 6; ++stage_idx) {
        if (!regs.stage_enable.IsStageEnabled(stage_idx)) {
            continue;
        }
        const auto* pgm = regs.ProgramForStage(stage_idx);
        if (!pgm) {
            continue;
        }
        if (const VAddr base = pgm->Address<VAddr>(); base != 0) {
            wait_pos = std::max(wait_pos, PendingMemWriteOverlapPos(base, base + kStageReadWindow));
        }
        const auto& ud = pgm->user_data;
        for (u32 k = 0; k + 1 < ud.size(); ++k) {
            const VAddr ptr = (u64(ud[k]) | (u64(ud[k + 1]) << 32)) & 0xFFFFFFFFFFFFULL;
            if (ptr >= 0x100000000ULL && ptr < 0xFC00000000ULL) {
                wait_pos = std::max(wait_pos, PendingMemWriteOverlapPos(ptr, ptr + kStageReadWindow));
            }
        }
    }
    if (wait_pos != 0) {
#if BB_NVTX
        const u8 kind = pending_mem_writes.back().kind;
        ++g_range_memwait_stats.waited;
        if (kind < 4) ++g_range_memwait_stats.waited_kind[kind];
        g_range_memwait_stats.MaybeReport(mode);
#endif
        draw_pipe->WaitFor(wait_pos);
        PrunePendingMemWrites();
        return false;
    }
#if BB_NVTX
    const u8 kind = pending_mem_writes.back().kind;
    ++g_range_memwait_stats.skipped;
    if (kind < 4) ++g_range_memwait_stats.skipped_kind[kind];
    g_range_memwait_stats.MaybeReport(mode);
#endif
    return mode == 2;
}

bool Rasterizer::WaitQueuedMemoryWritesForDispatch() {
    const int mode = RangeMemWaitMode();
    if (mode == 0) {
        WaitQueuedMemoryWrites();
        return false;
    }
    if (!draw_pipe || !last_memory_task || !OnStageA()) {
        return false;
    }
    PrunePendingMemWrites();
    if (pending_mem_writes.empty()) {
        return false;
    }
    const auto& cs = CsRegs();
    u64 wait_pos = 0;
    constexpr u64 kStageReadWindow = 0x10000;
    if (const VAddr base = cs.Address<VAddr>(); base != 0) {
        wait_pos = std::max(wait_pos, PendingMemWriteOverlapPos(base, base + kStageReadWindow));
    }
    const auto& ud = cs.user_data;
    for (u32 k = 0; k + 1 < ud.size(); ++k) {
        const VAddr ptr = (u64(ud[k]) | (u64(ud[k + 1]) << 32)) & 0xFFFFFFFFFFFFULL;
        if (ptr >= 0x100000000ULL && ptr < 0xFC00000000ULL) {
            wait_pos = std::max(wait_pos, PendingMemWriteOverlapPos(ptr, ptr + kStageReadWindow));
        }
    }
    if (wait_pos != 0) {
#if BB_NVTX
        const u8 kind = pending_mem_writes.back().kind;
        ++g_range_memwait_stats.waited;
        if (kind < 4) ++g_range_memwait_stats.waited_kind[kind];
        g_range_memwait_stats.MaybeReport(mode);
#endif
        draw_pipe->WaitFor(wait_pos);
        PrunePendingMemWrites();
        return false;
    }
#if BB_NVTX
    const u8 kind = pending_mem_writes.back().kind;
    ++g_range_memwait_stats.skipped;
    if (kind < 4) ++g_range_memwait_stats.skipped_kind[kind];
    g_range_memwait_stats.MaybeReport(mode);
#endif
    return mode == 2;
}

void Rasterizer::VerifyRangeMemWaitPipeline(const Pipeline* first_pipeline, bool is_compute,
                                            DrawIndirectParams indirect_params,
                                            const PreparedDraw* prepared) {
    const auto hash_sel = [](const Pipeline* p) -> u64 {
        u64 h = reinterpret_cast<uintptr_t>(p) * 0x9E3779B97F4A7C15ULL;
        if (!p) {
            return h;
        }
        for (const Shader::Info* info : p->GetStages()) {
            if (!info) {
                continue;
            }
            const auto& flat = info->flattened_ud_buf;
            if (!flat.empty()) {
                h ^= XXH3_64bits(flat.data(), flat.size() * sizeof(u32));
                h *= 0xFF51AFD7ED558CCDULL;
            }
        }
        return h;
    };
    const u64 h1 = hash_sel(first_pipeline);
    WaitQueuedMemoryWrites();
    const Pipeline* second_pipeline =
        is_compute ? static_cast<const Pipeline*>(pipeline_cache.GetComputePipeline())
                   : static_cast<const Pipeline*>(
                         pipeline_cache.GetGraphicsPipeline(indirect_params, prepared));
    const u64 h2 = hash_sel(second_pipeline);
#if BB_NVTX
    ++g_range_memwait_stats.verify_checks;
    if (first_pipeline != second_pipeline || h1 != h2) {
        ++g_range_memwait_stats.verify_mismatches;
        if (g_range_memwait_stats.verify_mismatches <= 8) {
            std::printf("RangeMemWait MISMATCH #%llu: compute=%d pipe_eq=%d flat_eq=%d\n",
                        static_cast<unsigned long long>(g_range_memwait_stats.verify_mismatches),
                        int(is_compute), int(first_pipeline == second_pipeline), int(h1 == h2));
            std::fflush(stdout);
        }
    }
#else
    (void)h1;
    (void)h2;
#endif
}

void Rasterizer::RunDrawPacket(void* context, const u8* data, u32 size) {
    auto& self = *static_cast<Rasterizer*>(context);
    BbPhase::Scope phase_packet{BbPhase::PacketTotal}; // BB_B_PHASES (profiling builds)
    if (*reinterpret_cast<const PacketKind*>(data) == PacketKind::Task) {
        BB_NVTX_SCOPE(BbNvtx::BTask, size);
        BbPhase::Scope phase_task{BbPhase::Task};
        const auto& task = *reinterpret_cast<const TaskPacket*>(data);
#if BB_NVTX
        if (BbPhase::counting) { // BB_B_PHASES: the time of each task function
            const u64 t0 = __rdtsc();
            task.task(self, data + sizeof(TaskPacket));
            BbPhase::NoteTask(reinterpret_cast<const void*>(task.task), __rdtsc() - t0);
            return;
        }
#endif
        task.task(self, data + sizeof(TaskPacket));
        return;
    }
    const auto& packet = *reinterpret_cast<const DrawPacket*>(data);
    // Profiling (level 2): one range per packet, by kind; payload: packet bytes.
    BB_NVTX_SCOPE(packet.kind == PacketKind::Special                                       ? BbNvtx::BSpecial
                  : packet.kind == PacketKind::Dispatch || packet.kind == PacketKind::IndirectDispatch
                      ? BbNvtx::BDispatch
                      : BbNvtx::BDraw,
                  size);
    BbPhase::Scope phase_unpack{BbPhase::Unpack};
    const u8* in = data + sizeof(DrawPacket);
    const auto* blocks = reinterpret_cast<const u16*>(in);
    in += AlignPacket(packet.num_blocks * sizeof(u16));
    auto& regs = self.pipe_regs;
    if (packet.regs_reset) {
        regs.SetDefaults();
    }
    for (u32 i = 0; i < packet.num_blocks; ++i) {
        std::memcpy(regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords, in,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        in += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    ASSERT(packet.num_stages <= Shader::Info::MaxUdSnapshots);
    for (u32 i = 0; i < packet.num_stages; ++i) {
        const auto& stage = *reinterpret_cast<const PacketStage*>(in);
        in += sizeof(PacketStage);
        self.ring_stages[i] = {stage.info, reinterpret_cast<const RingBinding*>(in),
                               stage.num_ring};
        in += stage.num_ring * sizeof(RingBinding);
        const auto* reads = reinterpret_cast<const Shader::Info::PointerRead*>(in);
        in += stage.num_pointer_reads * sizeof(Shader::Info::PointerRead);
        const auto* words = reinterpret_cast<const u32*>(in);
        Shader::Info::SetUdSnapshot(i, {stage.info, words, stage.ud_size,
                                        words + stage.ud_size, stage.flat_size, stage.pgm_base,
                                        reads, stage.num_pointer_reads});
        in += AlignPacket((stage.ud_size + stage.flat_size) * sizeof(u32));
    }
    Shader::Info::SetNumUdSnapshots(packet.num_stages);
    self.num_ring_stages = packet.num_stages;
    const AmdGpu::ComputeProgram* cs = nullptr;
    if (packet.kind == PacketKind::Dispatch || packet.kind == PacketKind::IndirectDispatch) {
        cs = reinterpret_cast<const AmdGpu::ComputeProgram*>(in);
        in += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    const IndirectDraw* indirect = nullptr;
    if (packet.kind == PacketKind::Indirect || packet.kind == PacketKind::IndirectDispatch) {
        indirect = reinterpret_cast<const IndirectDraw*>(in);
        in += AlignPacket(sizeof(IndirectDraw));
    }
    if (packet.verify) {
        // The resource tables the GPU thread walked must read the same now: else a write
        // still queued here (WriteData, DMA) changed them after that thread read them.
        static u32 flat_reports = 0;
        for (u32 i = 0; i < packet.num_stages && flat_reports < 32; ++i) {
            const auto& snapshot = Shader::Info::UdSnapshots()[i];
            const auto& srt = snapshot.info->srt_info;
            // Stages the pipeline selection did not refresh (no user data) keep their tables.
            if (!srt.walker_func || snapshot.flat_size == 0 || snapshot.user_data_size == 0) {
                continue;
            }
            std::vector<u32> flat(snapshot.flat_size);
            std::memcpy(flat.data(), snapshot.user_data,
                        std::min(snapshot.user_data_size, snapshot.flat_size) * sizeof(u32));
            // Pointers in the tables may be stale by now: a fault only skips the check.
            sigjmp_buf recover;
            if (sigsetjmp(recover, 0)) {
                runtime_fault_recover = nullptr;
                continue;
            }
            runtime_fault_recover = &recover;
            srt.walker_func(snapshot.user_data, flat.data());
            runtime_fault_recover = nullptr;
            if (std::memcmp(flat.data(), snapshot.flat, snapshot.flat_size * sizeof(u32)) != 0) {
                u32 first = 0, count = 0;
                for (u32 w = 0; w < snapshot.flat_size; ++w) {
                    if (flat[w] != snapshot.flat[w]) {
                        first = count++ ? first : w;
                    }
                }
                std::printf("Draw pipe: resource tables of shader %016llx changed after the GPU "
                            "thread read them (%u of %u words, first %u: %#x -> %#x, user data "
                            "%u words)\n",
                            static_cast<unsigned long long>(snapshot.info->pgm_hash), count,
                            snapshot.flat_size, first, snapshot.flat[first], flat[first],
                            snapshot.user_data_size);
                ++flat_reports;
            }
        }
        const auto* live = reinterpret_cast<const AmdGpu::Regs*>(in);
        in += sizeof(AmdGpu::Regs);
        static u32 reports = 0;
        for (u32 block = 0; block < AmdGpu::RegDirty::NumBlocks && reports < 32; ++block) {
            const u32 at = block * AmdGpu::RegDirty::BlockWords;
            if (std::memcmp(regs.reg_array.data() + at, live->reg_array.data() + at,
                            AmdGpu::RegDirty::BlockWords * sizeof(u32)) != 0) {
                for (u32 w = at; w < at + AmdGpu::RegDirty::BlockWords; ++w) {
                    if (regs.reg_array[w] != live->reg_array[w]) {
                        std::printf("Draw pipe: register copy differs at word %#x (%#x vs %#x)\n",
                                    w, regs.reg_array[w], live->reg_array[w]);
                        ++reports;
                        break;
                    }
                }
            }
        }
    }
    ASSERT(static_cast<u32>(in - data) == size);
    phase_unpack.Stop();
    stage_regs = &regs;
    self.pipe_cb_extent = packet.cb_extent;
    self.pipe_db_extent = packet.db_extent;
    if (packet.kind == PacketKind::Special) {
        // A draw FilterDraw handles (fast clear elimination, resolve, depth copy, skip).
        BbPhase::Scope phase_special{BbPhase::Special};
        FrameCapture::Poll();
        self.scheduler.PopPendingOperations();
        self.FilterDraw();
    } else if (cs) {
        BbPhase::Scope phase_dispatch{BbPhase::Dispatch};
        BbPhase::DispatchMark phase_dispatching;  // binding steps count as the dispatch's own
        stage_cs = cs;
        const auto* pipeline = static_cast<const ComputePipeline*>(packet.pipeline);
        if (indirect) {
            self.DispatchIndirectRecord(pipeline, indirect->args, indirect->stride);
        } else {
            self.DispatchRecord(pipeline);
        }
        stage_cs = nullptr;
    } else if (indirect) {
        self.DrawIndirectRecord(static_cast<const GraphicsPipeline*>(packet.pipeline),
                                packet.is_indexed, *indirect);
    } else {
        self.DrawRecord(static_cast<const GraphicsPipeline*>(packet.pipeline), packet.prepared,
                        packet.is_indexed, packet.index_offset);
    }
    BbPhase::Scope phase_post{BbPhase::PacketPost};
    Shader::Info::SetNumUdSnapshots(0);
    self.num_ring_stages = 0;
    if (self.constant_ring) {
        self.constant_ring->Stamp(packet.ring_end);
    }
}

void Rasterizer::PrintPipeStats() {
    static const bool stats = BB_DIAGNOSTIC_ENV("BB_FRAME_STATS") != nullptr;
    if (!stats || (draw_pipe->packets & 1023) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    static u64 last_packets = 0, last_drains = 0, last_drain_cycles = 0, last_busy = 0;
    static u64 last_tsc = BbCpu::Cycles();
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - window).count();
    if (seconds < 5.0) {
        return;
    }
    const u64 tsc = BbCpu::Cycles();
    const double cycles = double(tsc - last_tsc);
    const u64 busy = draw_pipe->busy_cycles.load(std::memory_order_relaxed);
    std::printf("Draw pipe: %.0f draws/s pipelined, %.0f drains/s that waited, stage A waited "
                "%.1f%%, stage B busy %.1f%%\n",
                (draw_pipe->packets - last_packets) / seconds,
                (draw_pipe->drains - last_drains) / seconds,
                100.0 * (draw_pipe->drain_cycles - last_drain_cycles) / cycles,
                100.0 * (busy - last_busy) / cycles);
    std::printf("  drains by reason/s:");
    for (u32 r = 0; r < DrawPipe::NumReasons; ++r) {
        if (const u64 n = draw_pipe->drains_by_reason[r]) {
            static constexpr const char* names[] = {"ConstRam", "commands", "compute",
                                                    "submission end", "draw", "rasterizer"};
            const double share = 100.0 * draw_pipe->cycles_by_reason[r] / cycles;
            draw_pipe->cycles_by_reason[r] = 0;
            if (r < 256) {
                std::printf(" %s=%.0f (%.1f%%)",
                            magic_enum::enum_name(AmdGpu::PM4ItOpcode(r)).data(), n / seconds,
                            share);
            } else {
                std::printf(" %s=%.0f (%.1f%%)", names[r - 256], n / seconds, share);
            }
        }
    }
    std::printf("\n  stage A waits over 0.5%%:");
    for (const auto& [function, lines] : drain_sites) {
        for (const auto& [line, waited] : lines) {
            if (waited * 200 > cycles) {
                std::printf(" %s:%u %.1f%%", function, line, 100.0 * waited / cycles);
            }
        }
    }
    std::printf("\n");
    drain_sites.clear();
    draw_pipe->drains_by_reason = {};
    window = now;
    last_tsc = tsc;
    last_packets = draw_pipe->packets;
    last_drains = draw_pipe->drains;
    last_drain_cycles = draw_pipe->drain_cycles;
    last_busy = busy;
}

bool Rasterizer::FilterDrawPasses() const {
    // FilterDraw's checks without its side effects: false when it would skip the draw or run
    // a pass of its own (fast clear elimination, resolve, depth/stencil copy).
    const auto& regs = Regs();
    using Mode = AmdGpu::ColorControl::OperationMode;
    const auto mode = regs.color_control.mode;
    if (mode == Mode::EliminateFastClear || mode == Mode::FmaskDecompress ||
        mode == Mode::Resolve || regs.primitive_type == AmdGpu::PrimitiveType::None) {
        return false;
    }
    const bool depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const bool stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    return !(mode == Mode::Disable && (depth_copy || stencil_copy));
}

// Performance option BB_MIRROR_RATE=N: the second, small scene the game renders every frame (768x512, the mirror
// views) is drawn only every Nth frame (0: never). Its targets keep their last picture in between.
static bool SkipMirrorDraw(const AmdGpu::Regs& regs) {
    static const u32 rate = [] {
        const char* env = std::getenv("BB_MIRROR_RATE");
        const u32 value = env ? u32(std::max(0, std::atoi(env))) : 1u;
        BbStats::mirror_skipping.store(value != 1, std::memory_order_relaxed);
        return value;
    }();
    if (rate == 1 && !BbStats::enabled) {
        return false;
    }
    const bool color = bool(regs.color_buffers[0]);
    const bool small_scene = color ? (regs.color_buffers[0].Pitch() == 768 && regs.color_buffers[0].Height() == 512)
                                   : (regs.depth_buffer.DepthValid() && regs.depth_buffer.Pitch() == 768 &&
                                      regs.depth_buffer.Height() == 512);
    if (!small_scene) {
        return false;
    }
    if constexpr (BB_DIAGNOSTICS) BbStats::mirror_seen.fetch_add(1, std::memory_order_relaxed);
    // A depth-only pass at this size is not a picture the game shows: its depth feeds the game's own
    // visibility decisions (which objects to draw), and a stale one drops moving objects such as cars.
    // Only draws with a color target (the mirror pictures) are skipped.
    if (!color) {
        if constexpr (BB_DIAGNOSTICS) BbStats::mirror_depth_only.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    {
        const u32 n = regs.num_indices;
        const u32 bucket = n < 100 ? 0 : n < 300 ? 1 : n < 1000 ? 2 : n < 3000 ? 3 : n < 10000 ? 4 : 5;
        if constexpr (BB_DIAGNOSTICS) BbStats::mirror_size_hist[bucket].fetch_add(1, std::memory_order_relaxed);
        if (regs.num_instances.NumInstances() > 1) {
            if constexpr (BB_DIAGNOSTICS) BbStats::mirror_size_hist[6].fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Draws of N indices or more are never skipped (BB_MIRROR_KEEP_ABOVE=N, default 3000, 0: skip all). The big
    // meshes in this pass are the cars: the final picture of a car depends on them every frame, and skipping them
    // made the whole car flicker. Only the small objects are skipped.
    static const u32 keep_above = [] {
        const char* env = std::getenv("BB_MIRROR_KEEP_ABOVE");
        return env ? u32(std::max(0, std::atoi(env))) : 3000u;
    }();
    if (keep_above && regs.num_indices >= keep_above) {
        return false;
    }
    // Each target is refreshed on every Nth frame it is used in, not on every Nth frame overall: the
    // game may alternate between several targets, and a global frame count would then always skip the
    // same one, leaving a picture that never updates next to a fresh one (flicker).
    struct Target {
        u64 key;
        u64 frame;
        u32 uses;
        bool skip;
    };
    static Target targets[8];
    static u32 num_targets = 0;
    const u64 key = color ? u64(regs.color_buffers[0].Address()) : u64(regs.depth_buffer.DepthAddress());
    Target* target = nullptr;
    for (u32 i = 0; i < num_targets; ++i) {
        if (targets[i].key == key) {
            target = &targets[i];
            break;
        }
    }
    if (!target) {
        target = &targets[num_targets < 8 ? num_targets++ : 0];
        // Staggered: the targets start at different points of the cycle, so one of them is refreshed
        // on most frames and each picture changes a little at a time instead of all of them jumping
        // together (that looked like flicker on the cars, and made every Nth frame much heavier).
        *target = {key, ~0ull, rate == 0 ? 0u : u32(target - targets), false};
        BbStats::mirror_keys[target - targets].store(key, std::memory_order_relaxed);
    }
    const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    if (target->frame != frame) {
        target->frame = frame;
        target->skip = rate == 0 ? target->uses++ != 0 : (target->uses++ % rate) != 0;
        BbStats::mirror_stale[target - targets].store(target->skip, std::memory_order_relaxed);
    }
    BbStats::mirror_targets.store(num_targets, std::memory_order_relaxed);
    if constexpr (BB_DIAGNOSTICS) BbStats::mirror_skipped.fetch_add(target->skip, std::memory_order_relaxed);
    return target->skip;
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset, const PreparedDraw* prepared) {
    RENDERER_TRACE;
    BB_NVTX_SCOPE(BbNvtx::ADraw);
    BbPhase::Scope phase_adraw{BbPhase::ADraw}; // BB_B_PHASES (profiling builds), stage A
    BbPhase::Seq adseq;
    adseq.Next(BbPhase::ADrawFilter);
    if constexpr (BB_DIAGNOSTICS) BbStats::draws.fetch_add(1, std::memory_order_relaxed);
    if (SkipMirrorDraw(Regs())) {
        // A draw that reads the mirror scene's own pictures keeps the simulation behind them in step (rain on the
        // windscreen, wipers): it is drawn every frame.
        bool feedback = false;
        if (BbStats::mirror_feedback_count.load(std::memory_order_relaxed) != 0) {
            if (const GraphicsPipeline* candidate = pipeline_cache.GetGraphicsPipeline({}, prepared)) {
                for (const Shader::Info* info : candidate->GetStages()) {
                    feedback = feedback || (info && BbStats::IsMirrorFeedback(info->pgm_hash));
                }
            }
        }
        if (!feedback) {
            return;
        }
        if constexpr (BB_DIAGNOSTICS) BbStats::mirror_feedback_kept.fetch_add(1, std::memory_order_relaxed);
    }

    // bbport: with the draw pipeline this thread only selects the pipeline and hands the draw
    // to the recording thread (DrawRecord there); draws FilterDraw handles itself run here.
    const bool pipelined = UseDrawPipe();
    if (pipelined && !FilterDrawPasses() &&
        !BbToggle::Disabled(BbToggle::PipelinedMemoryWrites)) {
        adseq.End();
        PostDraw(nullptr, nullptr, false, 0);
        return;
    }
    if (!pipelined || !FilterDrawPasses()) {
        BbStats::PhaseTimer filter_timer{BbStats::phase_ns[0]};
        DrainDrawPipe(DrawPipe::ReasonDraw);
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }
    const bool verify_memwait = WaitQueuedMemoryWritesForDraw();
    const GraphicsPipeline* pipeline;
    const PreparedDraw* used_prepared;
    {
        BbStats::PhaseTimer lookup_timer{BbStats::phase_ns[1]};
        adseq.Next(BbPhase::ADrawPipeline);
        pipeline = pipeline_cache.GetGraphicsPipeline({}, prepared);
        used_prepared = pipeline_cache.UsedPrepared();
        adseq.End();
    }
    if (verify_memwait) [[unlikely]] {
        VerifyRangeMemWaitPipeline(pipeline, false, {}, prepared);
    }
    if (prepared) {
        draw_prep->Count(pipeline != nullptr && used_prepared == prepared);
    }
    if (!pipeline) {
        return;
    }
    if (pipelined && FilterDrawPasses()) {
        PostDraw(pipeline, used_prepared, is_indexed, index_offset);
        return;
    }
    DrawRecord(pipeline, used_prepared, is_indexed, index_offset);
}

void Rasterizer::DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                            bool is_indexed, u32 index_offset) {
    // BB_B_PHASES (profiling builds): the steps of a recorded draw, in cycles.
    BbPhase::Scope phase_draw{BbPhase::DrawTotal};
    BbPhase::Seq bseq;
    bseq.Next(BbPhase::DrawPre);
    buffer_cache.ApplyQueuedStores(); // bbport: guest stores emulated since the last recording
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    const auto& regs = Regs();
    // bbport: the pass copying a finished frame to a display buffer; the previous draw's
    // target is that frame.
    const bool display_draw =
        regs.color_buffers[0] && FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address());
    if (display_draw) {
        // Frame generation: the first display draw is the game's scene composite; the picture
        // before the UI is the display buffer once it is done, at the start of the second.
        if (!fg_in_display) {
            fg_display_draws = 0;
        }
        ++fg_display_draws;
        if (fg_display_draws == 2 && BbSettings::Get().frame_gen != BbSettings::FrameGenOff) {
            fg_capture_pending = true;
        }
        // HDR output: the first display draw after a 3D scene is its composite; the next one
        // starts the UI, and the display buffer before it is the picture before the UI.
        if (BbSettings::Get().hdr_output.load(std::memory_order_relaxed)) {
            const VAddr address = regs.color_buffers[0].Address();
            if (hdr_scene) {
                hdr_scene = false;
                hdr_capture_next = true;
                hdr_scene_image = {};
                hdr_scene_upscaled = false;
                InvalidateHdrHudless(address);
            } else if (hdr_capture_next) {
                hdr_capture_next = false;
                hdr_capture_pending = true;
            }
        }
        fg_in_display = true;
    } else {
        fg_in_display = false;
    }
    // Several draws target the display buffer in one game frame (scene composite, then UI).
    // Advance temporal state only once, at the first display draw that closes the scene.
    const bool frame_display = display_draw && fg_display_draws == 1;
    if (frame_display) {
        // The frame counter also drives the mirror update rate: it must not depend on the upscaler.
        NoteFrameStart();
#if BB_NVTX
        DrawCensus::Frame();
#endif
        drive_aa->NextFrame();
        if (camera_motion->Enabled()) {
            scene_started = false;
            camera_motion->OnDisplayPass(cb_descs[0].first);
            if (upscaler->OnFrameStart()) {
                object_motion->InvalidateHistory();
                camera_motion->InvalidateHistory();
            }
            camera_motion->SetJitter(drive_aa->Active() ? drive_aa->Jitter()
                                                        : (upscaler->Active() ? upscaler->Jitter()
                                                                              : std::array<float, 2>{}));
            static const char* scene_debug = BB_DIAGNOSTIC_ENV("BB_SCENE_DEBUG");
            scene_debug_frame = scene_debug && std::remove(scene_debug) == 0;
            scene_targets->debug = scene_debug_frame;
        }
    }
    bind_prepared = used_prepared;
    motion_draw = pipeline->GetGraphicsKey().motion_vectors;
    motion_geometry = 0;

    // Profiling (level 3): the same phases as BbStats::phase_ns[2..6], on the timeline.
    BbNvtx::Phases nvtx_phase;
    nvtx_phase.Next(BbNvtx::BRenderState);
    bseq.Next(BbPhase::RenderState);
    {
        BbStats::PhaseTimer timer{BbStats::phase_ns[2]};
        PrepareRenderState(pipeline);
    }
    if (upscaler->Enabled() && std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         cb_descs[0].first, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    const PreparedDraw* draw_prepared = bind_prepared;
    // bbport: vertex and index buffers are resolved while the helper binds textures (their
    // commands are recorded after BeginRendering, as before).
    draw_inputs = {pipeline, draw_prepared, index_offset, is_indexed, true, false};
    bool bound;
    nvtx_phase.Next(BbNvtx::BBindResources);
    bseq.Next(BbPhase::BindTotal);
    {
        BbStats::PhaseTimer timer{BbStats::phase_ns[3]};
        bound = BindResources(pipeline);
    }
    bind_prepared = nullptr; // indirect draws and dispatches bind without prepared sharps
    const bool inputs_resolved = draw_inputs.resolved;
    draw_inputs.pending = false;
    if (!bound) {
        return;
    }
    if (hdr_capture_pending) {
        hdr_capture_pending = false;
        CaptureHdrHudless(cb_descs[0].first, regs.color_buffers[0].Address());
    }
    std::optional<BbStats::PhaseTimer> phase;
    phase.emplace(BbStats::phase_ns[4]);
    nvtx_phase.Next(BbNvtx::BBeginRendering);
    bseq.Next(BbPhase::BeginRendering);
    const RenderState& state = BeginRendering(pipeline);
    const u64 hit_pass_seq = last_begin_hit ? begin_memo.pass_seq : 0;
    if (batch_draws != 0 && (!hit_pass_seq || scheduler.ActivePassSeq() != hit_pass_seq) &&
        scheduler.WillBeginRendering(state)) {
        FlushPendingBatch();
    }
#if BB_NVTX
    if (DrawCensus::On()) {
        DrawCensus::Note(pipeline, state, texture_set_hits, texture_set_misses, texture_set_why,
                         texture_set_revalidated);
    }
#endif
    phase.emplace(BbStats::phase_ns[5]);
    nvtx_phase.Next(BbNvtx::BEmit);
    bseq.Next(BbPhase::VertexIndex);
    if (fg_capture_pending) {
        fg_capture_pending = false;
        if (fg_depth) {
            const u64 display_address = regs.color_buffers[0].Address();
            const auto& depth_size = texture_cache.GetImage(fg_depth).info.size;
            upscaler->CaptureFrameGen(fg_depth, display_address,
                                      drive_aa->TakeMotion(depth_size.width, depth_size.height));
            upscaler->CaptureHudless(cb_descs[0].first, display_address);
        }
        fg_depth = {};
        fg_depth_area = 0;
    }

    if (!inputs_resolved) {
        ResolveVertexBuffers(pipeline, draw_prepared);
        if (is_indexed) {
            BbPhase::Scope phase_idx{BbPhase::IdxResolve};
            ResolveIndexBuffer(index_offset);
        }
    }
    {
        BbPhase::Scope phase_emit{BbPhase::VxEmit};
        EmitVertexBuffers();
        if (is_indexed) {
            EmitIndexBuffer();
        }
    }

    if (needs_barrier) {
        BbPhase::Scope phase_barrier{BbPhase::VxBarrier};
        runtime.FlushBarriers();
    }

    // bbport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    {
        // BB_RT_STATS=1: how much geometry the scene's G-buffer draws carry per second (what a ray tracing
        // acceleration structure would have to hold). Only counts; nothing is captured.
        static const bool rt_stats = std::getenv("BB_RT_STATS") != nullptr;
        static u64 draws = 0, triangles = 0, instanced = 0, indexed = 0, frames = 0;
        static auto window_start = std::chrono::steady_clock::now();
        if (rt_stats && frame_display) {
            ++frames;
        }
        if (rt_stats && motion_draw) {
            ++draws;
            indexed += is_indexed ? 1 : 0;
            instanced += regs.num_instances.NumInstances() > 1 ? 1 : 0;
            triangles += u64(regs.num_indices) / 3 * regs.num_instances.NumInstances();
            const auto now = std::chrono::steady_clock::now();
            if (now - window_start >= std::chrono::seconds(5)) {
                const u64 f = frames ? frames : 1;
                std::printf("RT stats: per frame %llu G-buffer draws (%llu indexed, %llu instanced), %llu triangles\n",
                            (unsigned long long)(draws / f), (unsigned long long)(indexed / f),
                            (unsigned long long)(instanced / f), (unsigned long long)(triangles / f));
                draws = triangles = instanced = indexed = frames = 0;
                window_start = now;
            }
        }
    }
    bseq.Next(BbPhase::Motion);
    if (motion_draw && motion_geometry) {
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto [base_vertex, first_instance] =
            GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        const u32 index_size =
            regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16 ? 2u : 4u;
        const VAddr index_address = is_indexed
            ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
        // Vehicle parts keep broad history. Other draws retain the original
        // palette-only gate before scanning long index lists.
        const auto* motion_ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        const bool vehicle_motion = motion_ps && VehicleMotionScope::VehicleProgram(motion_ps->pgm_hash);
        static const bool force_all_motion =
            VehicleMotionScope::ExplicitAll(std::getenv("BB_OBJECT_MOTION_ALL"));
        bool gated = !VehicleMotionScope::Broad(vehicle_motion, force_all_motion);
        u64 motion_state = 0;
        for (const auto& resource : vs.buffers) {
            if (resource.IsSpecial()) continue;
            const auto buffer = resource.GetSharp(vs);
            const u32 size = buffer.GetSize();
            if (!buffer.Valid() || buffer.GetStride() != 16) continue;
            const auto role = Motion::ClassifyBuffer(size);
            if (role == Motion::BufferRole::Skeleton) {
                gated = false;
                break;
            }
            const VAddr address = buffer.base_address;
            if ((role == Motion::BufferRole::SmallSkeleton ||
                 VehicleMotionScope::HashModelState(vehicle_motion, size)) &&
                memory->IsValidGpuMapping(address, 0) &&
                memory->ClampRangeSize(address, size) == size) {
                motion_state = XXH3_64bits_withSeed(reinterpret_cast<const void*>(address), size,
                                                  motion_state);
            }
        }
        push_data.motion_param = 0;
        if (!gated || object_motion->Moving({.shader = vs.pgm_hash,
                                             .geometry = motion_geometry,
                                             .indices = index_address,
                                             .index_count = regs.num_indices,
                                             .instances = regs.num_instances.NumInstances(),
                                             .first_instance = first_instance},
                                            motion_state)) {
            Motion::VertexRange range{base_vertex, regs.num_indices};
            u64 topology = 0;
            if (is_indexed) {
                range = {};
                const u64 bytes = u64(regs.num_indices) * index_size;
                if (index_address && memory->IsValidGpuMapping(index_address, 0) &&
                    memory->ClampRangeSize(index_address, bytes) == bytes) {
                    const bool restart = regs.enable_primitive_restart != 0;
                    const u32 count = regs.num_indices;
                    const auto scanned = object_motion->IndexRange(
                        {index_address, count, index_size, s32(base_vertex), restart}, [&] {
                            const auto* data = reinterpret_cast<const void*>(index_address);
                            const auto scan_range =
                                index_size == 2
                                    ? Motion::IndexedRange(
                                          std::span(static_cast<const u16*>(data), count),
                                          s32(base_vertex), restart)
                                    : Motion::IndexedRange(
                                          std::span(static_cast<const u32*>(data), count),
                                          s32(base_vertex), restart);
                            return Motion::IndexRangeCache::Result{scan_range,
                                                                   XXH3_64bits(data, bytes)};
                        });
                    range = scanned.range;
                    topology = scanned.topology;
                }
            }
            push_data.motion_param = object_motion->PrepareDraw({
                .shader = vs.pgm_hash,
                .geometry = motion_geometry,
                .indices = index_address,
                .topology = topology,
                .index_count = regs.num_indices,
                .instances = regs.num_instances.NumInstances(),
                .first_instance = first_instance,
                .vertices = range,
            });
        }
    }
    bseq.Next(BbPhase::PipelineBind);
#if BB_NVTX
    if (DrawCensus::On()) {
        // Levels 3-5 of the census: what else consecutive draws would have to share to be merged.
        u64 buffers_key = 0;
        for (u32 i = 0; i < set_write_index; ++i) {
            const auto& w = set_writes[i];
            if (!w.pBufferInfo && !w.pTexelBufferView) {
                continue; // images: level 2
            }
            u64 h = u64(w.dstBinding) << 32 | u64(w.descriptorType);
            if (w.pBufferInfo) {
                h ^= XXH3_64bits(w.pBufferInfo, w.descriptorCount * sizeof(vk::DescriptorBufferInfo));
            }
            if (w.pTexelBufferView) {
                h ^= XXH3_64bits(w.pTexelBufferView, w.descriptorCount * sizeof(vk::BufferView)) * 5;
            }
            buffers_key = (buffers_key ^ h) * 0xFF51AFD7ED558CCDull;
        }
        const u64 push_key = XXH3_64bits(&push_data, sizeof(push_data));
        u64 geometry_key = XXH3_64bits(vertex_binds.host_buffers.data(),
                                       vertex_binds.host_buffers.size() * sizeof(vk::Buffer)) ^
                           XXH3_64bits(vertex_binds.host_offsets.data(),
                                       vertex_binds.host_offsets.size() * sizeof(vk::DeviceSize)) * 3;
        if (is_indexed) {
            geometry_key ^= (reinterpret_cast<u64>(static_cast<VkBuffer>(index_bind.handle)) ^
                             u64(index_bind.type) << 60) * 7;
        }
        DrawCensus::Finish(buffers_key, push_key, geometry_key);
    }
#endif
    pipeline->BindResources(
        std::span<vk::WriteDescriptorSet>{set_writes.data(), set_write_index}, push_data);
    // bbport: jitter geometry drawn with the scene depth, not full-screen passes (a shifted
    // full-screen quad leaves an edge column unwritten).
    draw_jitter = {};
    if (drive_aa->Active() && db_desc.first && db_desc.first == fg_depth &&
        (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
        draw_jitter = drive_aa->Jitter();
    } else if (upscaler->Active() && db_desc.first && db_desc.first == camera_motion->Depth() &&
               (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
        draw_jitter = upscaler->Jitter();
    }
    bseq.Next(BbPhase::DynState);
    UpdateDynamicState(pipeline, is_indexed);
    bseq.Next(BbPhase::PassBegin);
    if (!hit_pass_seq || scheduler.ActivePassSeq() != hit_pass_seq) {
        MarkPass(pipeline, state);
        scheduler.BeginRendering(state, hit_pass_seq);
        if (begin_memo.valid) {
            begin_memo.pass_seq = scheduler.ActivePassSeq();
        }
    }

    bseq.Next(BbPhase::DrawEmit);
    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);

    const vk::Pipeline handle = pipeline->Handle();
    const u32 num_indices = regs.num_indices;
    const u32 num_instances = regs.num_instances.NumInstances();
    const u32 first_vertex = vertex_offset;
    const u32 first_instance = instance_offset;
    // The number BbRecent::Draw below gives this draw; the GPU writes it when its command processor gets here.
    const vk::Buffer crumb_handle = BB_DIAGNOSTICS && BbRecent::crumb ? crumb_buffer->Handle() : vk::Buffer{};
    const u32 crumb = BB_DIAGNOSTICS ? BbRecent::next.load(std::memory_order_relaxed) + 1 : 0;
    const bool bind_pipeline = scheduler.NeedBindGraphicsPipeline(handle);
    const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
    scheduler.MaybeLogBindSkipStats();
    if (!verify_binds) [[likely]] {
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            if (bind_pipeline) {
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            }
            if (is_indexed) {
                cmdbuf.drawIndexed(num_indices, num_instances, 0, s32(first_vertex), first_instance);
            } else {
                cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
            }
            if (crumb_handle) {
                cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, crumb_handle, 0, crumb);
            }
        });
    } else {
        auto* sched = &scheduler;
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            auto& sh = sched->GetRecorderBindShadow();
            if (bind_pipeline) {
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
                sh.graphics_pipeline = handle;
            } else {
                auto& st = sched->GetBindSkipStats();
                st.verify_checks.fetch_add(1, std::memory_order_relaxed);
                if (sh.graphics_pipeline != handle) {
                    st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (is_indexed) {
                cmdbuf.drawIndexed(num_indices, num_instances, 0, s32(first_vertex), first_instance);
            } else {
                cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
            }
            if (crumb_handle) {
                cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, crumb_handle, 0, crumb);
            }
        });
    }
    {
        const auto* recent_ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        BbRecent::Draw(vs_info.pgm_hash, recent_ps ? recent_ps->pgm_hash : 0, num_indices, num_instances);
    }
    if (FrameCapture::Active()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        FrameCapture::Draw(vs_info.pgm_hash, ps ? ps->pgm_hash : 0, num_indices, num_instances);
        {
            std::string line = fmt::format("\n  draw vs {:08x} ps {:08x} idx {} inst {} z {}{} attrs",
                                           u32(vs_info.pgm_hash), u32(ps ? ps->pgm_hash : 0), num_indices,
                                           num_instances, u32(regs.depth_control.depth_enable),
                                           u32(regs.depth_control.depth_write_enable));
            if (fetch_shader) {
                for (const auto& at : fetch_shader->attributes) {
                    line += fmt::format(" [s{} n{} df{} nf{} i{}]", at.semantic, at.num_elements, at.data_format,
                                        at.num_format, at.instance_data);
                }
            }
            FrameCapture::Note(line.c_str());
        }
        if (const auto& bc = regs.blend_control[0]; bc.enable && regs.color_buffers[0]) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  blend ps %08x idx %u: src %u dst %u func %u z %u%u",
                          u32(ps ? ps->pgm_hash : 0), num_indices, u32(bc.color_src_factor),
                          u32(bc.color_dst_factor), u32(bc.color_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable));
            FrameCapture::Note(note);
        }
    }
    DebugState.IncDrawCall();

    ResetBindings(false);
    phase.emplace(BbStats::phase_ns[6]);
    nvtx_phase.Next(BbNvtx::BRecord);
    bseq.Next(BbPhase::Kick);
    scheduler.KickRecording();
    bseq.Next(BbPhase::Flush);
    FlushLongBatch();
}

// Submits the open command buffer once it holds BB_FLUSH_DRAWS draws (0: only at the usual points). The GPU then
// starts on the first draws of a frame while the rest are still recorded, and a guest readback waits for the last
// batch only, not for the whole frame recorded so far.
namespace {
// The UNORM format of an 8-bit display buffer (the HDR pass compares sRGB encoded values), or
// undefined for other formats.
vk::Format HdrHudlessViewFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
        return vk::Format::eR8G8B8A8Unorm;
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eB8G8R8A8Srgb:
        return vk::Format::eB8G8R8A8Unorm;
    default:
        return vk::Format::eUndefined;
    }
}
} // namespace

void Rasterizer::InvalidateHdrHudless(VAddr address) {
    for (auto& copy : hdr_hudless) {
        if (copy.address == address) {
            copy.valid = false;
            copy.scene_valid = false;
        }
    }
}

void Rasterizer::CaptureHdrHudless(VideoCore::ImageId display, VAddr address) {
    if (!display) {
        return;
    }
    auto& image = texture_cache.GetImage(display);
    const vk::Format view_format = HdrHudlessViewFormat(image.info.pixel_format);
    const u32 w = image.info.size.width, h = image.info.size.height;
    if (view_format == vk::Format::eUndefined) {
        return;
    }
    HdrHudlessCopy* copy = nullptr;
    for (auto& c : hdr_hudless) {
        if (c.address == address) {
            copy = &c;
        }
    }
    if (!copy) {
        copy = &hdr_hudless[hdr_hudless_next++ % hdr_hudless.size()];
        copy->address = address;
        copy->width = 0;
    }
    if (copy->width != w || copy->height != h || copy->format != image.info.pixel_format) {
        scheduler.WaitSubmitted();  // the presenter may still read the old one
        copy->view.reset();
        copy->image = VideoCore::UniqueImage(instance.GetDevice(), instance.GetAllocator());
        copy->image.Create(vk::ImageCreateInfo{
            .flags = vk::ImageCreateFlagBits::eMutableFormat,
            .imageType = vk::ImageType::e2D,
            .format = image.info.pixel_format,
            .extent = {w, h, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
        copy->view = Check(instance.GetDevice().createImageViewUnique({
            .image = vk::Image(copy->image),
            .viewType = vk::ImageViewType::e2D,
            .format = view_format,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        }));
        copy->width = w;
        copy->height = h;
        copy->format = image.info.pixel_format;
    }
    scheduler.EndRendering();
    runtime.Transit(&image, vk::ImageLayout::eTransferSrcOptimal,
                    vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
    runtime.FlushBarriers();
    const auto cmdbuf = scheduler.CommandBuffer();
    const auto barrier = [&](vk::ImageLayout from, vk::ImageLayout to, vk::PipelineStageFlags2 src,
                             vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst,
                             vk::AccessFlags2 dst_access) {
        const vk::ImageMemoryBarrier2 b{
            .srcStageMask = src,
            .srcAccessMask = src_access,
            .dstStageMask = dst,
            .dstAccessMask = dst_access,
            .oldLayout = from,
            .newLayout = to,
            .image = vk::Image(copy->image),
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        };
        cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b});
    };
    barrier(vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
            vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderRead,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
    cmdbuf.copyImage(image.GetImage(), vk::ImageLayout::eTransferSrcOptimal, vk::Image(copy->image),
                     vk::ImageLayout::eTransferDstOptimal,
                     vk::ImageCopy{.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                   .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                   .extent = {w, h, 1}});
    barrier(vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
            vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderRead);
    copy->valid = true;

    // The scene before tone mapping: DriveAA's upscaled picture (General) or the game's image.
    vk::Image scene_source{};
    vk::Format scene_format{};
    u32 sw = 0, sh = 0;
    if (hdr_scene_upscaled && drive_aa->UpscaledResult(scene_source, sw, sh)) {
        scene_format = vk::Format::eR16G16B16A16Sfloat;
        const vk::MemoryBarrier2 written{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
            .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &written});
    } else if (hdr_scene_image) {
        auto& scene = texture_cache.GetImage(hdr_scene_image);
        runtime.Transit(&scene, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eTransfer,
                        vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        scene_source = scene.GetImage();
        scene_format = scene.info.pixel_format;
        sw = scene.info.size.width;
        sh = scene.info.size.height;
    }
    copy->scene_valid = false;
    if (!scene_source) {
        return;
    }
    if (copy->scene_width != sw || copy->scene_height != sh || copy->scene_format != scene_format) {
        scheduler.WaitSubmitted();
        copy->scene_view.reset();
        copy->scene = VideoCore::UniqueImage(instance.GetDevice(), instance.GetAllocator());
        copy->scene.Create(vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = scene_format,
            .extent = {sw, sh, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
        copy->scene_view = Check(instance.GetDevice().createImageViewUnique({
            .image = vk::Image(copy->scene),
            .viewType = vk::ImageViewType::e2D,
            .format = scene_format,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        }));
        copy->scene_width = sw;
        copy->scene_height = sh;
        copy->scene_format = scene_format;
    }
    const auto scene_barrier = [&](vk::ImageLayout from, vk::ImageLayout to,
                                   vk::PipelineStageFlags2 src, vk::AccessFlags2 src_access,
                                   vk::PipelineStageFlags2 dst, vk::AccessFlags2 dst_access) {
        const vk::ImageMemoryBarrier2 b{
            .srcStageMask = src,
            .srcAccessMask = src_access,
            .dstStageMask = dst,
            .dstAccessMask = dst_access,
            .oldLayout = from,
            .newLayout = to,
            .image = vk::Image(copy->scene),
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        };
        cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b});
    };
    scene_barrier(vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
                  vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderRead,
                  vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
    cmdbuf.copyImage(scene_source, vk::ImageLayout::eGeneral, vk::Image(copy->scene),
                     vk::ImageLayout::eTransferDstOptimal,
                     vk::ImageCopy{.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                   .dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                   .extent = {sw, sh, 1}});
    scene_barrier(vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
                  vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
                  vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderRead);
    copy->scene_valid = true;
    static bool reported = false;
    if (!reported) {
        reported = true;
        std::printf("HDR: the picture before the UI, %ux%u %s; the scene, %ux%u %s%s\n", w, h,
                    vk::to_string(image.info.pixel_format).c_str(), sw, sh,
                    vk::to_string(scene_format).c_str(), hdr_scene_upscaled ? " (upscaled)" : "");
    }
}

vk::ImageView Rasterizer::HdrScene(VAddr address) const {
    for (const auto& copy : hdr_hudless) {
        if (copy.address == address && copy.valid && copy.scene_valid && copy.scene_view) {
            return *copy.scene_view;
        }
    }
    return {};
}

vk::ImageView Rasterizer::HdrHudless(VAddr address) const {
    for (const auto& copy : hdr_hudless) {
        if (copy.address == address && copy.valid && copy.view) {
            return *copy.view;
        }
    }
    return {};
}

static u32 FlushLongBatchInterval() {
    static const u32 interval = [] {
        const char* env = std::getenv("BB_FLUSH_DRAWS");
        // bbport: larger batches (512 default, deferred to render-pass boundaries by
        // BB_FLUSH_AT_PASS_END) cut WDDM/Vulkan submission overhead and avoid mid-pass
        // EndRendering splits while still flushing mid-frame for readback latency.
        const long v = env ? std::atol(env) : 512;
        return v <= 0 ? 0u : u32(std::max<long>(v, 64));
    }();
    return interval;
}

static bool FlushAtPassEnd() {
    static const bool on = [] {
        const char* env = std::getenv("BB_FLUSH_AT_PASS_END");
        return !env || env[0] != '0';
    }();
    return on;
}

void Rasterizer::FlushLongBatch() {
    const u32 interval = FlushLongBatchInterval();
    // bbport: on stage B too: while packets are in flight it owns the scheduler (two-stage pipe).
    if (!interval) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    if (tick != batch_tick) {
        batch_tick = tick;
        batch_draws = 0;
    }
    if (++batch_draws >= interval) {
        if (!FlushAtPassEnd() || scheduler.ActivePassSeq() == 0) {
            batch_draws = 0;
            // BB_ASYNC_SUBMIT (default on): the recording thread ends and submits the batch while this one goes on.
            scheduler.FlushAsync();
            batch_tick = scheduler.CurrentTick();
        }
    }
}

void Rasterizer::FlushPendingBatch() {
    const u32 interval = FlushLongBatchInterval();
    if (!interval || batch_draws < interval) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    if (tick != batch_tick) {
        batch_tick = tick;
        batch_draws = 0;
        return;
    }
    batch_draws = 0;
    scheduler.FlushAsync();
    batch_tick = scheduler.CurrentTick();
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    RENDERER_TRACE;
    if (SkipMirrorDraw(Regs())) {
        return;
    }
    // bbport: like direct draws, handed to the recording thread after the pipeline selection
    // (else the GPU thread waited here for a whole frame of queued draws).
    const bool pipelined = UseDrawPipe() && FilterDrawPasses() &&
                           !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }
    const bool verify_memwait = WaitQueuedMemoryWritesForDraw();

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
        .is_indirect = true,
    };
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(params);
    if (verify_memwait) [[unlikely]] {
        VerifyRangeMemWaitPipeline(pipeline, false, params, nullptr);
    }
    if (!pipeline) {
        return;
    }
    const IndirectDraw indirect = {arg_address + offset, count_address, stride, max_count};
    if (pipelined) {
        PostDraw(pipeline, nullptr, is_indexed, 0, nullptr, &indirect);
        return;
    }
    DrawIndirectRecord(pipeline, is_indexed, indirect);
}

void Rasterizer::DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                                    const IndirectDraw& indirect) {
    buffer_cache.ApplyQueuedStores(); // bbport: guest stores emulated before this work
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    const VAddr count_address = indirect.count;
    const u32 stride = indirect.stride;
    const u32 max_count = indirect.max_count;

    // Indirect arguments may be GPU-written: leave these draws on camera fallback.
    motion_draw = false;
    motion_geometry = 0;
    PrepareRenderState(pipeline);
    if (upscaler->Enabled() && std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         cb_descs[0].first, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    if (!BindResources(pipeline)) {
        return;
    }
    const RenderState& state = BeginRendering(pipeline);
    const u64 hit_pass_seq = last_begin_hit ? begin_memo.pass_seq : 0;
    if (batch_draws != 0 && (!hit_pass_seq || scheduler.ActivePassSeq() != hit_pass_seq) &&
        scheduler.WillBeginRendering(state)) {
        FlushPendingBatch();
    }

    BindVertexBuffers(pipeline);
    if (is_indexed) {
        BindIndexBuffer();
    }

    const auto [buffer, base] =
        buffer_cache.ObtainBuffer(indirect.args, stride * max_count, false);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, stride * max_count);

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(count_address, 4, false);
        needs_barrier |= runtime.IsBufferAccessed(count_buffer, count_offset, 4);
    }

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    // bbport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    pipeline->BindResources(
        std::span<vk::WriteDescriptorSet>{set_writes.data(), set_write_index}, push_data);
    draw_jitter = {};
    if (drive_aa->Active() && db_desc.first && db_desc.first == fg_depth) {
        draw_jitter = drive_aa->Jitter();
    } else if (upscaler->Active() && db_desc.first && db_desc.first == camera_motion->Depth()) {
        draw_jitter = upscaler->Jitter();
    }
    UpdateDynamicState(pipeline, is_indexed);
    if (!hit_pass_seq || scheduler.ActivePassSeq() != hit_pass_seq) {
        MarkPass(pipeline, state);
        scheduler.BeginRendering(state, hit_pass_seq);
        if (begin_memo.valid) {
            begin_memo.pass_seq = scheduler.ActivePassSeq();
        }
    }

    ASSERT(stride == (is_indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand)));
    const vk::Pipeline handle = pipeline->Handle();
    const vk::Buffer args = buffer->Handle();
    const u64 args_offset = base;
    const vk::Buffer counts = count_address != 0 ? count_buffer->Handle() : vk::Buffer{};
    const u64 counts_offset = count_address != 0 ? count_offset : 0;
    const bool bind_pipeline = scheduler.NeedBindGraphicsPipeline(handle);
    const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
    auto* sched = &scheduler;
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (bind_pipeline) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            if (verify_binds) {
                sched->GetRecorderBindShadow().graphics_pipeline = handle;
            }
        } else if (verify_binds) {
            auto& st = sched->GetBindSkipStats();
            st.verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (sched->GetRecorderBindShadow().graphics_pipeline != handle) {
                st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (is_indexed) {
            if (counts) {
                cmdbuf.drawIndexedIndirectCount(args, args_offset, counts, counts_offset, max_count,
                                                stride);
            } else {
                cmdbuf.drawIndexedIndirect(args, args_offset, max_count, stride);
            }
        } else if (counts) {
            cmdbuf.drawIndirectCount(args, args_offset, counts, counts_offset, max_count, stride);
        } else {
            cmdbuf.drawIndirect(args, args_offset, max_count, stride);
        }
    });
    DebugState.IncDrawCall();

    ResetBindings(false);
    scheduler.KickRecording();
}

void Rasterizer::DispatchDirect() {
    RENDERER_TRACE;
    BB_NVTX_SCOPE(BbNvtx::ADispatch);
    if constexpr (BB_DIAGNOSTICS) BbStats::dispatches.fetch_add(1, std::memory_order_relaxed);
    // bbport: like draws, handed to the draw recording thread after the pipeline selection.
    const bool pipelined = UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedDispatch);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const bool verify_memwait = WaitQueuedMemoryWritesForDispatch();
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (verify_memwait) [[unlikely]] {
        VerifyRangeMemWaitPipeline(pipeline, true);
    }
    if (!pipeline) {
        return;
    }
    if (pipelined) {
        PostDraw(pipeline, nullptr, false, 0, &CsRegs());
        return;
    }
    DispatchRecord(pipeline);
}

void Rasterizer::DispatchRecord(const ComputePipeline* pipeline) {
    // BB_B_PHASES (profiling builds): the steps of a recorded dispatch, in cycles.
    BbPhase::Seq cseq;
    cseq.Next(BbPhase::CsPre);
    buffer_cache.ApplyQueuedStores();
    fg_in_display = false;
    FrameCapture::Poll();
    gbuffer_draw = false;
    skip_mirror_dispatch = false;

    scheduler.PopPendingOperations();

    const auto& cs_program = CsRegs();

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    if (BbQuarantine::Contains(cs.pgm_hash)) {
        return;
    }
    // After the resource binding: its transfers (image uploads, downloads) mark themselves.
    const auto mark = [&] {
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->Mark(cs.pgm_hash ^ 0xD15Aull, [&] {
                return fmt::format("dispatch cs {:016x} ({}x{}x{} groups)", cs.pgm_hash,
                                   cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
            });
        }
    };
    if (upscaler->Enabled()) {
        upscaler->OnDispatch(cs.pgm_hash);
    }
    if (ExecuteShaderHLE(cs, Regs(), cs_program, *this)) {
        return;
    }

    // The game's light culling reads the depth tile bounds (HTILE). Depth here is a plain image, so
    // that memory is never written: hand the shader expanded tiles that cover the full depth range,
    // so no light is dropped or kept by mistake.
    {
        static const bool fill_htile = [] {
            const char* env = std::getenv("BB_HTILE_FILL");
            return env && std::atoi(env) != 0;  // off unless BB_HTILE_FILL=1: it ran and changed nothing visible
        }();
        if (fill_htile) {
            static struct {
                VAddr address;
                u32 bytes;
                u64 frame;
            } done[16];
            const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial() || desc.is_written) {
                    continue;
                }
                const auto sharp = desc.GetSharp(cs);
                const VAddr address = sharp.base_address;
                const auto meta = texture_cache.IsMeta(address);
                if (!meta || *meta != VideoCore::TextureCache::MetaType::HTile) {
                    continue;
                }
                const u32 bytes = sharp.GetSize() & ~3u;
                if (!bytes || bytes >= (64u << 20)) {
                    continue;
                }
                bool fresh = false;
                for (auto& d : done) {
                    if (d.address == address && d.bytes == bytes) {
                        fresh = d.frame != frame;
                        d.frame = frame;
                        goto found;
                    }
                }
                {
                    static u32 next;
                    auto& d = done[next++ % 16];
                    d = {address, bytes, frame};
                    fresh = true;
                }
            found:
                if (fresh) {
                    FillBuffer(address, bytes, 0xFFFC000Fu, false);
                    static u32 logged;
                    if (logged++ < 4) {
                        LOG_WARNING(Render_Vulkan, "HTILE read by a compute shader: filled {:#x} ({} bytes)",
                                 address, bytes);
                    }
                }
            }
        }
    }

    if (batch_draws != 0) {
        FlushPendingBatch();
    }
    cseq.Next(BbPhase::CsBindTotal);
    if (!BindResources(pipeline)) {
        return;
    }
    if (skip_mirror_dispatch) {
        skip_mirror_dispatch = false;
        if constexpr (BB_DIAGNOSTICS) BbStats::mirror_dispatch_skipped.fetch_add(1, std::memory_order_relaxed);
        ResetBindings(true);
        return;
    }

    cseq.Next(BbPhase::CsTaaCheck);
    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    static const bool skip_dead_taa_enabled = [] {
        const char* env = std::getenv("BB_SKIP_DEAD_TAA");
        return !(env && env[0] == '0');
    }();

    // Dead TAA history copy: when DriveAA replaced a maskless 6-image TAA dispatch this frame,
    // the immediate history-copy dispatch writes only to the game's TAA history buffers that are
    // read solely by that skipped TAA shader.
    if (skip_dead_taa_enabled && dead_taa_output && drive_aa->Active() &&
        bound_images.size() == 4 && cs.images.size() == 4 &&
        std::ranges::none_of(cs.buffers, [](const auto& b) { return b.is_written; })) {
        bool reads_out = false;
        bool writes_hist_color = false;
        bool writes_hist_depth = false;
        bool writes_other = false;
        for (u32 i = 0; i < 4; ++i) {
            const auto id = bound_images[i];
            if (cs.images[i].is_written) {
                if (id == dead_taa_hist_color) {
                    writes_hist_color = true;
                } else if (id == dead_taa_hist_depth) {
                    writes_hist_depth = true;
                } else {
                    writes_other = true;
                }
            } else if (id == dead_taa_output) {
                reads_out = true;
            }
        }
        if (reads_out && writes_hist_color && writes_hist_depth && !writes_other) {
            dead_taa_output = {};
            dead_taa_hist_color = {};
            dead_taa_hist_depth = {};
            ResetBindings(true);
            return;
        }
    }

    // Detect the game's temporal anti-aliasing pass BEFORE dispatching it: when image_count == 6
    // (racing, no menu/fade masks written) and no other image or SSBO is written, DriveAA replaces
    // 100% of bound_images[out] without reading it, so the game's own TAA dispatch is dead work.
    bool matched_taa = false;
    bool skip_game_taa = false;
    u32 taa_out = 0;
    bool taa_dc_ok = false;
    DriveAA::DcInputs taa_dc_inputs{};
    if (drive_aa->Active() && fg_depth) {
        const auto format = [&](u32 i) {
            return texture_cache.GetImage(bound_images[i]).info.pixel_format;
        };
        constexpr auto hdr = vk::Format::eB10G11R11UfloatPack32;
        const u32 image_count = static_cast<u32>(bound_images.size());
        if ((image_count == 6 || image_count == 7 || image_count == 8) && cs.images.size() == image_count &&
            format(0) == hdr && format(1) == vk::Format::eR8G8B8A8Unorm &&
            format(2) == vk::Format::eR32Sfloat &&
            format(image_count - 1) == vk::Format::eR32Sfloat) {
            // Menu cameras use one or two R8 masks before the HDR result. The
            // eight-image variant appears across pre-race camera fade transitions.
            // Keep the game's dispatch when masks are present so later passes get them.
            const bool one_mask = image_count == 7;
            const bool two_masks = image_count == 8;
            const bool valid_mask = image_count == 6 ||
                (one_mask &&
                 (format(3) == vk::Format::eR8Srgb || format(3) == vk::Format::eR8Uint) &&
                 format(5) == hdr) ||
                (two_masks && format(3) == vk::Format::eR8Srgb && cs.images[3].is_written &&
                 format(4) == vk::Format::eR8Uint && !cs.images[4].is_written &&
                 format(6) == hdr);
            const u32 out = two_masks ? 5 : one_mask ? 4 :
                cs.images[3].is_written ? 3 : cs.images[4].is_written ? 4 : 0;
            if (valid_mask && out && cs.images[out].is_written && format(out) == hdr) {
                matched_taa = true;
                taa_out = out;
                if (cs.buffers.size() >= 3 &&
                    !cs.buffers[0].IsSpecial() && !cs.buffers[1].IsSpecial() && !cs.buffers[2].IsSpecial()) {
                    const u64 alignment = instance.StorageMinAlignment();
                    taa_dc_ok = true;
                    for (u32 b = 0; b < 3; ++b) {
                        const auto sharp = cs.buffers[b].GetSharp(cs);
                        const VAddr addr = sharp.base_address;
                        const u32 size = sharp.GetSize();
                        if (!addr || !size) {
                            taa_dc_ok = false;
                            break;
                        }
                        auto [buf, offset] = buffer_cache.ObtainBuffer(addr, size, false);
                        if (!buf) {
                            taa_dc_ok = false;
                            break;
                        }
                        const u64 offset_aligned = Common::AlignDown(offset, alignment);
                        const u64 adjust = offset - offset_aligned;
                        taa_dc_inputs.buffers[b] = {
                            .buffer = buf->Handle(),
                            .offset = offset_aligned,
                            .size = size + adjust,
                        };
                        taa_dc_inputs.dword_offsets[b] = static_cast<u32>(adjust / 4);
                    }
                    if (taa_dc_ok && memory->IsValidGpuMapping(cs.buffers[0].GetSharp(cs).base_address, 0)) {
                        const auto* f0 = reinterpret_cast<const float*>(cs.buffers[0].GetSharp(cs).base_address);
                        taa_dc_inputs.tan_half_fov_y = f0[93];
                    }
                }
                if (skip_dead_taa_enabled && image_count == 6 &&
                    std::ranges::none_of(cs.buffers, [](const auto& b) { return b.is_written; })) {
                    bool only_out_written = true;
                    for (u32 i = 0; i < image_count; ++i) {
                        if (i != out && cs.images[i].is_written) {
                            only_out_written = false;
                            break;
                        }
                    }
                    if (only_out_written &&
                        drive_aa->WillReplaceTaa(bound_images[0], fg_depth, bound_images[out], taa_dc_ok)) {
                        skip_game_taa = true;
                    }
                }
            }
        }
    }

    cseq.Next(BbPhase::CsPipelineBind);
    scheduler.EndRendering();
    if (!skip_game_taa) {
        mark();
        pipeline->BindResources(
            std::span<vk::WriteDescriptorSet>{set_writes.data(), set_write_index}, push_data);

        cseq.Next(BbPhase::CsEmit);
        const vk::Pipeline handle = pipeline->Handle();
        const u32 dim_x = cs_program.dim_x, dim_y = cs_program.dim_y, dim_z = cs_program.dim_z;
        const vk::Buffer crumb_handle = BB_DIAGNOSTICS && BbRecent::crumb ? crumb_buffer->Handle() : vk::Buffer{};
        const u32 crumb = BB_DIAGNOSTICS ? BbRecent::next.load(std::memory_order_relaxed) + 1 : 0;
        BbRecent::Dispatch(cs.pgm_hash, dim_x, dim_y, dim_z);
        if (FrameCapture::Active()) {
            FrameCapture::Dispatch(cs.pgm_hash, dim_x, dim_y, dim_z);
        }
        const bool bind_pipeline = scheduler.NeedBindComputePipeline(handle);
        const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
        if (!verify_binds) [[likely]] {
            scheduler.Record([=](vk::CommandBuffer cmdbuf) {
                if (bind_pipeline) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
                if (crumb_handle) {
                    cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, crumb_handle, 0, crumb);
                }
            });
        } else {
            auto* sched = &scheduler;
            scheduler.Record([=](vk::CommandBuffer cmdbuf) {
                auto& sh = sched->GetRecorderBindShadow();
                if (bind_pipeline) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
                    sh.compute_pipeline = handle;
                } else {
                    auto& st = sched->GetBindSkipStats();
                    st.verify_checks.fetch_add(1, std::memory_order_relaxed);
                    if (sh.compute_pipeline != handle) {
                        st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
                if (crumb_handle) {
                    cmdbuf.writeBufferMarkerAMD(vk::PipelineStageFlagBits::eTopOfPipe, crumb_handle, 0, crumb);
                }
            });
        }
        DebugState.IncDispatch();
    }

    cseq.Next(BbPhase::CsPost);
    if (matched_taa) {
        drive_aa->OnTaa(bound_images[0], fg_depth, bound_images[taa_out], bound_images[1],
                        taa_dc_ok ? &taa_dc_inputs : nullptr);
        if (skip_game_taa) {
            dead_taa_output = bound_images[taa_out];
            dead_taa_hist_color = bound_images[taa_out == 3 ? 4 : 3];
            dead_taa_hist_depth = bound_images[5];
        }
    }

    ResetBindings(true);
    scheduler.KickRecording();
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    RENDERER_TRACE;
    // bbport: handed to the recording thread like direct dispatches.
    const bool pipelined = UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const bool verify_memwait = WaitQueuedMemoryWritesForDispatch();
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (verify_memwait) [[unlikely]] {
        VerifyRangeMemWaitPipeline(pipeline, true);
    }
    if (!pipeline) {
        return;
    }
    if (pipelined) {
        const IndirectDraw indirect = {address + offset, 0, size, 1};
        PostDraw(pipeline, nullptr, false, 0, &CsRegs(), &indirect);
        return;
    }
    DispatchIndirectRecord(pipeline, address + offset, size);
}

void Rasterizer::DispatchIndirectRecord(const ComputePipeline* pipeline, VAddr address,
                                        u32 size) {
    buffer_cache.ApplyQueuedStores(); // bbport: guest stores emulated before this work
    scheduler.PopPendingOperations();
    const u32 offset = 0;

    if (!BindResources(pipeline)) {
        return;
    }

    const auto [buffer, base] = buffer_cache.ObtainBuffer(address + offset, size, false);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    pipeline->BindResources(
        std::span<vk::WriteDescriptorSet>{set_writes.data(), set_write_index}, push_data);

    const vk::Pipeline handle = pipeline->Handle();
    const vk::Buffer args = buffer->Handle();
    const u64 args_offset = base;
    const bool bind_pipeline = scheduler.NeedBindComputePipeline(handle);
    const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
    auto* sched = &scheduler;
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (bind_pipeline) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
            if (verify_binds) {
                sched->GetRecorderBindShadow().compute_pipeline = handle;
            }
        } else if (verify_binds) {
            auto& st = sched->GetBindSkipStats();
            st.verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (sched->GetRecorderBindShadow().compute_pipeline != handle) {
                st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
        cmdbuf.dispatchIndirect(args, args_offset);
    });
    DebugState.IncDispatch();

    ResetBindings(true);
    scheduler.KickRecording();
}

u64 Rasterizer::Flush() {
    DrainDrawPipe();
    const u64 current_tick = scheduler.CurrentTick();
    SubmitInfo info{};
    scheduler.Flush(info);
    return current_tick;
}

void Rasterizer::Finish() {
    DrainDrawPipe();
    scheduler.Finish(7);
}

void Rasterizer::OnSubmit() {
    DrainDrawPipe();
    if (fault_process_pending) {
        fault_process_pending = false;
        buffer_cache.ProcessFaultBuffer();
    }
    texture_cache.ProcessDownloadImages();
    texture_cache.RunGarbageCollector();
    buffer_cache.TickGc();
    runtime.TickFrame();
}

const PreparedStage* Rasterizer::FindPreparedStage(const Shader::Info& stage) const {
    // Sharps a draw-preparation worker read from the same flattened user data.
    if (!bind_prepared || BbToggle::Disabled(BbToggle::PreparedResources)) {
        return nullptr;
    }
    for (u32 i = 0; i < bind_prepared->num_stages; ++i) {
        const auto& candidate = bind_prepared->stages[i];
        if (&candidate.program->info == &stage &&
            candidate.num_images == stage.images.size() &&
            candidate.num_samplers == stage.samplers.size() &&
            candidate.num_buffers == stage.buffers.size()) {
            return &candidate;
        }
    }
    return nullptr;
}

bool Rasterizer::BindHelperWanted() {
    // A spinning helper pays off only with cores to spare (the recording thread spins too).
    const char* env = std::getenv("BB_TEXTURE_HELPER");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Measured neutral on 16 threads (docs/parallel_gpu.md): opt-in.
    return false;
}

bool Rasterizer::HelperEligible(const Pipeline* pipeline) const {
    if (pipeline->IsCompute() || !bind_helper.Available() || FrameCapture::Active() ||
        BbToggle::Disabled(BbToggle::TextureBindHelper) ||
        BbToggle::Disabled(BbToggle::TextureBindingMemo) ||
        BbToggle::Disabled(BbToggle::UpdateImageFastPath)) {
        return false;
    }
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        // Mip arrays make the descriptor layout depend on the T#s.
        for (const auto& image : stage->images) {
            if (image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
                return false;
            }
        }
        // Storage writes invalidate cached images from the buffer side.
        for (const auto& buffer : stage->buffers) {
            if (!buffer.IsSpecial() && buffer.is_written) {
                return false;
            }
        }
    }
    return true;
}

bool Rasterizer::TexturesBindableOnHelper(const Shader::Info& stage,
                                          const PreparedStage* prepared) {
    const u64 generation = texture_cache.RegistryGeneration();
    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        if (image_desc.is_written) {
            return false;
        }
        const auto tsharp =
            prepared ? prepared->image_sharps[image_index] : image_desc.GetSharp(stage);
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt)) {
            continue; // null descriptor
        }
        const auto& entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
        if (entry.found_generation != generation) {
            return false;
        }
        VideoCore::ImageId image_id = entry.found_id;
        auto* image = &texture_cache.GetImage(image_id);
        if (const auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
            image_id = depth_image_id;
            image = &texture_cache.GetImage(image_id);
        }
        if (image->binding.needs_rebind || !texture_cache.IsUpToDate(image_id) ||
            scene_targets->Tracks(image->image_uid) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
            return false;
        }
    }
    return true;
}

void Rasterizer::RunTextureTask(void* context) {
    auto& self = *static_cast<Rasterizer*>(context);
    auto& task = self.texture_task;
    for (u32 i = 0; i < task.count; ++i) {
        auto& stage = task.stages[i];
        if (!self.TexturesBindableOnHelper(*stage.info, stage.prepared)) {
            return;
        }
        auto binding = stage.binding;
        u32 write_index = stage.write_index;
        self.BindTextures(*stage.info, stage.prepared, binding, write_index, task.barrier, true);
        task.completed = i + 1;
    }
}

void Rasterizer::JoinBindHelper(void* context) {
    if (!BindHelper::OnHelper()) {
        static_cast<Rasterizer*>(context)->bind_helper.Join();
    }
}

bool Rasterizer::BindResources(const Pipeline* pipeline) {
    if (IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
        IsComputeImageClear(pipeline)) {
        return false;
    }

    set_write_index = 0;
    buffer_infos.clear();
    image_infos.clear();
    // bbport: G-buffer passes sample material textures for a scene rendered below the output
    // size; the temporal upscaler restores the detail of the output's mip level (FSR guide:
    // log2(render / output)). Shadows, post-processing and UI keep the guest's bias.
    sampler_lod_bias = 0.0f;
    if (!pipeline->IsCompute() && !BbToggle::Disabled(BbToggle::SceneMipBias) &&
        std::popcount(static_cast<const GraphicsPipeline*>(pipeline)->GetGraphicsKey().mrt_mask &
                      0xff) >= 5) {
        sampler_lod_bias = upscaler->SceneMipBias();
        static float reported = 0.0f;
        if (sampler_lod_bias != reported) {
            reported = sampler_lod_bias;
            std::printf("Upscaler: scene texture LOD bias %.2f\n", sampler_lod_bias);
        }
    } else if (!pipeline->IsCompute() && drive_aa->Upscaling() &&
               std::popcount(static_cast<const GraphicsPipeline*>(pipeline)->GetGraphicsKey().mrt_mask &
                             0xff) == 3) {
        // The G-buffer passes: material textures at the output size's detail.
        sampler_lod_bias = drive_aa->MipBias();
    }

    bool uses_dma = false;

    static const bool stats = BB_DIAGNOSTIC_ENV("BB_FRAME_STATS") != nullptr;
    if (stats && ((helper_full + helper_partial + helper_serial) & 1023) == 0) {
        static auto window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - window >= std::chrono::seconds(5)) {
            window = now;
            const double forks = std::max<double>(1, helper_full + helper_partial);
            std::printf("Texture helper: %llu binds in parallel, %llu partly, %llu serial; "
                        "per fork %.0f cycles helper task, %.0f cycles GPU thread wait\n",
                        static_cast<unsigned long long>(helper_full),
                        static_cast<unsigned long long>(helper_partial),
                        static_cast<unsigned long long>(helper_serial),
                        bind_helper.task_cycles.exchange(0) / forks,
                        bind_helper.wait_cycles / forks);
            bind_helper.wait_cycles = 0;
            helper_full = helper_partial = helper_serial = 0;
        }
    }

    // Bind resource buffers and textures.
    Shader::Backend::Bindings binding{};
    push_data = MakeUserData(Regs());
    if (!HelperEligible(pipeline)) {
        ++helper_serial;
        size_t total_writes = 0;
        for (const auto* stage : pipeline->GetStages()) {
            if (stage) {
                total_writes += stage->buffers.size() + stage->images.size() + stage->samplers.size();
            }
        }
        if (set_writes.size() < total_writes) [[unlikely]] {
            set_writes.resize(total_writes);
        }
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            {
                BbPhase::Scope phase_buffers{BbPhase::BindBuffers};
                BindBuffers(*stage, prepared, binding, push_data, set_write_index);
            }
            {
                BbPhase::Scope phase_textures{BbPhase::BindTextures};
                BindTextures(*stage, prepared, binding, set_write_index, needs_barrier);
            }
            uses_dma |= stage->uses_dma;
        }
    } else {
        // bbport: textures on the helper, buffers here. Without mip arrays every stage's
        // descriptors are [buffers][images][samplers], one each, so both sides know their
        // binding numbers and descriptor write slots up front.
        struct BufferStage {
            const Shader::Info* info;
            const PreparedStage* prepared;
            Shader::Backend::Bindings binding;
            u32 write_index;
        };
        std::array<BufferStage, Shader::MaxStageTypes> buffer_stages;
        auto& task = texture_task;
        task.count = 0;
        task.completed = 0;
        task.barrier = false;
        size_t total_writes = 0;
        for (const auto* stage : pipeline->GetStages()) {
            if (stage) {
                total_writes += stage->buffers.size() + stage->images.size() + stage->samplers.size();
            }
        }
        if (set_writes.size() < total_writes) [[unlikely]] {
            set_writes.resize(total_writes);
        }
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            const u32 num_buffers = static_cast<u32>(stage->buffers.size());
            const u32 num_descriptors =
                num_buffers + static_cast<u32>(stage->images.size() + stage->samplers.size());
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            buffer_stages[task.count] = {stage, prepared, binding, set_write_index};
            auto texture_binding = binding;
            texture_binding.buffer += num_buffers;
            texture_binding.unified += num_buffers;
            task.stages[task.count] = {stage, prepared, texture_binding,
                                       set_write_index + num_buffers};
            ++task.count;
            binding.buffer += num_buffers;
            binding.unified += num_descriptors;
            set_write_index += num_descriptors;
            uses_dma |= stage->uses_dma;
        }
        bind_helper.Fork(&RunTextureTask, this);
        for (u32 i = 0; i < task.count; ++i) {
            auto& stage = buffer_stages[i];
            BindBuffers(*stage.info, stage.prepared, stage.binding, push_data, stage.write_index);
        }
        if (draw_inputs.pending && !BbToggle::Disabled(BbToggle::EarlyDrawInputs)) {
            ResolveVertexBuffers(draw_inputs.pipeline, draw_inputs.prepared);
            if (draw_inputs.is_indexed) {
                ResolveIndexBuffer(draw_inputs.index_offset);
            }
            draw_inputs.resolved = true;
        }
        bind_helper.Join();
        needs_barrier |= task.barrier;
        ++(task.completed == task.count ? helper_full
                                        : task.completed ? helper_partial : helper_serial);
        // Stages the helper left (an image needing work that records commands).
        for (u32 i = task.completed; i < task.count; ++i) {
            auto& stage = task.stages[i];
            u32 write_index = stage.write_index;
            BindTextures(*stage.info, stage.prepared, stage.binding, write_index, needs_barrier);
        }
    }

    if (uses_dma) {
        buffer_cache.SynchronizeDmaBuffers();
        fault_process_pending = true;
    }

    return true;
}

void Rasterizer::BindVertexBuffers(const GraphicsPipeline* pipeline, const PreparedDraw* prepared) {
    ResolveVertexBuffers(pipeline, prepared);
    EmitVertexBuffers();
}

void Rasterizer::EmitVertexBuffers() {
    // bbport: only the used entries go into the recording chunk (the static vectors hold 32 of
    // each: ~3 KiB copied per draw). Batch chunk allocations and fuse vertex input + bind into
    // one recorded command when deferred. BB_SKIP_REDUNDANT_BINDS elides unchanged vertex input
    // and/or vertex buffer binds.
    auto& v = vertex_binds;
    const bool dynamic_input = instance.IsVertexInputDynamicState();
    const u32 num_buffers = v.num_buffers;
    const size_t n_bind = v.bindings.size();
    const size_t n_attr = v.attributes.size();
    const bool need_input =
        dynamic_input &&
        scheduler.NeedSetVertexInput(
            {v.bindings.data(), n_bind}, {v.attributes.data(), n_attr});
    const bool need_buffers =
        num_buffers > 0 &&
        scheduler.NeedBindVertexBuffers(v.host_buffers.data(), v.host_offsets.data(),
                                        v.host_sizes.data(), v.host_strides.data(), num_buffers,
                                        !dynamic_input);
    const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
    if (!verify_binds && !need_input && !need_buffers) {
        return;
    }
    const bool deferred = scheduler.IsRecordingDeferred();
    if (!deferred) {
        if (need_input) {
            scheduler.Record([bindings = std::span<const vk::VertexInputBindingDescription2EXT>{v.bindings.data(), n_bind},
                              attributes = std::span<const vk::VertexInputAttributeDescription2EXT>{
                                  v.attributes.data(), n_attr}](vk::CommandBuffer cmdbuf) {
                cmdbuf.setVertexInputEXT(bindings, attributes);
            });
            if (verify_binds) [[unlikely]] {
                auto& sh = scheduler.GetRecorderBindShadow().vertex_input;
                if (n_bind <= sh.bindings.size() && n_attr <= sh.attributes.size()) {
                    std::copy_n(v.bindings.data(), n_bind, sh.bindings.begin());
                    std::copy_n(v.attributes.data(), n_attr, sh.attributes.begin());
                    sh.num_bindings = static_cast<u32>(n_bind);
                    sh.num_attributes = static_cast<u32>(n_attr);
                    sh.valid = true;
                } else {
                    sh.valid = false;
                }
            }
        } else if (dynamic_input && verify_binds) [[unlikely]] {
            auto& sh = scheduler.GetRecorderBindShadow().vertex_input;
            auto& st = scheduler.GetBindSkipStats();
            st.verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (!sh.valid || sh.num_bindings != n_bind || sh.num_attributes != n_attr ||
                !std::equal(v.bindings.begin(), v.bindings.end(), sh.bindings.begin()) ||
                !std::equal(v.attributes.begin(), v.attributes.end(), sh.attributes.begin())) {
                st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (need_buffers) {
            if (dynamic_input) {
                scheduler.Record([num_buffers, buffers = v.host_buffers.data(),
                                  offsets = v.host_offsets.data()](vk::CommandBuffer cmdbuf) {
                    cmdbuf.bindVertexBuffers(0, num_buffers, buffers, offsets);
                });
            } else {
                scheduler.Record([num_buffers, buffers = v.host_buffers.data(),
                                  offsets = v.host_offsets.data(), sizes = v.host_sizes.data(),
                                  strides = v.host_strides.data()](vk::CommandBuffer cmdbuf) {
                    cmdbuf.bindVertexBuffers2(0, num_buffers, buffers, offsets, sizes, strides);
                });
            }
            if (verify_binds) [[unlikely]] {
                auto& sh = scheduler.GetRecorderBindShadow().vertex_buffers;
                if (num_buffers <= sh.buffers.size()) {
                    if (!sh.valid || sh.has_sizes_strides != !dynamic_input) {
                        sh.count = num_buffers;
                    } else if (num_buffers > sh.count) {
                        sh.count = num_buffers;
                    }
                    std::memcpy(sh.buffers.data(), v.host_buffers.data(),
                                num_buffers * sizeof(vk::Buffer));
                    std::memcpy(sh.offsets.data(), v.host_offsets.data(),
                                num_buffers * sizeof(vk::DeviceSize));
                    if (!dynamic_input) {
                        std::memcpy(sh.sizes.data(), v.host_sizes.data(),
                                    num_buffers * sizeof(vk::DeviceSize));
                        std::memcpy(sh.strides.data(), v.host_strides.data(),
                                    num_buffers * sizeof(vk::DeviceSize));
                    }
                    sh.has_sizes_strides = !dynamic_input;
                    sh.valid = true;
                } else {
                    sh.valid = false;
                }
            }
        } else if (num_buffers > 0 && verify_binds) [[unlikely]] {
            auto& sh = scheduler.GetRecorderBindShadow().vertex_buffers;
            auto& st = scheduler.GetBindSkipStats();
            st.verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (!sh.valid || sh.has_sizes_strides != !dynamic_input || sh.count < num_buffers ||
                std::memcmp(sh.buffers.data(), v.host_buffers.data(),
                            num_buffers * sizeof(vk::Buffer)) != 0 ||
                std::memcmp(sh.offsets.data(), v.host_offsets.data(),
                            num_buffers * sizeof(vk::DeviceSize)) != 0 ||
                (!dynamic_input &&
                 (std::memcmp(sh.sizes.data(), v.host_sizes.data(),
                              num_buffers * sizeof(vk::DeviceSize)) != 0 ||
                  std::memcmp(sh.strides.data(), v.host_strides.data(),
                              num_buffers * sizeof(vk::DeviceSize)) != 0))) {
                st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }

    if (verify_binds) [[unlikely]] {
        auto* sched = &scheduler;
        const size_t reserve_bytes =
            n_bind * sizeof(v.bindings[0]) + n_attr * sizeof(v.attributes[0]) +
            num_buffers * (sizeof(vk::Buffer) + 3 * sizeof(vk::DeviceSize)) + 256;
        scheduler.ReserveRecordData(reserve_bytes);
        vk::VertexInputBindingDescription2EXT* b_dst = nullptr;
        vk::VertexInputAttributeDescription2EXT* a_dst = nullptr;
        if (dynamic_input) {
            b_dst = scheduler.AllocateRecordArray<vk::VertexInputBindingDescription2EXT>(n_bind);
            if (n_bind) std::memcpy(b_dst, v.bindings.data(), n_bind * sizeof(v.bindings[0]));
            a_dst = scheduler.AllocateRecordArray<vk::VertexInputAttributeDescription2EXT>(n_attr);
            if (n_attr) std::memcpy(a_dst, v.attributes.data(), n_attr * sizeof(v.attributes[0]));
        }
        vk::Buffer* buf_dst = nullptr;
        vk::DeviceSize* off_dst = nullptr;
        vk::DeviceSize* sz_dst = nullptr;
        vk::DeviceSize* st_dst = nullptr;
        if (num_buffers > 0) {
            buf_dst = scheduler.AllocateRecordArray<vk::Buffer>(num_buffers);
            off_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
            std::memcpy(buf_dst, v.host_buffers.data(), num_buffers * sizeof(vk::Buffer));
            std::memcpy(off_dst, v.host_offsets.data(), num_buffers * sizeof(vk::DeviceSize));
            if (!dynamic_input) {
                sz_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
                st_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
                std::memcpy(sz_dst, v.host_sizes.data(), num_buffers * sizeof(vk::DeviceSize));
                std::memcpy(st_dst, v.host_strides.data(), num_buffers * sizeof(vk::DeviceSize));
            }
        }
        scheduler.Record([=](vk::CommandBuffer cmdbuf) {
            if (dynamic_input) {
                auto& sh = sched->GetRecorderBindShadow().vertex_input;
                const std::span<const vk::VertexInputBindingDescription2EXT> bindings{b_dst, n_bind};
                const std::span<const vk::VertexInputAttributeDescription2EXT> attributes{a_dst, n_attr};
                if (need_input) {
                    cmdbuf.setVertexInputEXT(bindings, attributes);
                    if (n_bind <= sh.bindings.size() && n_attr <= sh.attributes.size()) {
                        std::copy_n(b_dst, n_bind, sh.bindings.begin());
                        std::copy_n(a_dst, n_attr, sh.attributes.begin());
                        sh.num_bindings = static_cast<u32>(n_bind);
                        sh.num_attributes = static_cast<u32>(n_attr);
                        sh.valid = true;
                    } else {
                        sh.valid = false;
                    }
                } else {
                    auto& st = sched->GetBindSkipStats();
                    st.verify_checks.fetch_add(1, std::memory_order_relaxed);
                    if (!sh.valid || sh.num_bindings != n_bind || sh.num_attributes != n_attr ||
                        !std::equal(bindings.begin(), bindings.end(), sh.bindings.begin()) ||
                        !std::equal(attributes.begin(), attributes.end(), sh.attributes.begin())) {
                        st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            if (num_buffers > 0) {
                auto& sh = sched->GetRecorderBindShadow().vertex_buffers;
                if (need_buffers) {
                    if (dynamic_input) {
                        cmdbuf.bindVertexBuffers(0, num_buffers, buf_dst, off_dst);
                    } else {
                        cmdbuf.bindVertexBuffers2(0, num_buffers, buf_dst, off_dst, sz_dst, st_dst);
                    }
                    if (num_buffers <= sh.buffers.size()) {
                        if (!sh.valid || sh.has_sizes_strides != !dynamic_input) {
                            sh.count = num_buffers;
                        } else if (num_buffers > sh.count) {
                            sh.count = num_buffers;
                        }
                        std::memcpy(sh.buffers.data(), buf_dst, num_buffers * sizeof(vk::Buffer));
                        std::memcpy(sh.offsets.data(), off_dst, num_buffers * sizeof(vk::DeviceSize));
                        if (!dynamic_input) {
                            std::memcpy(sh.sizes.data(), sz_dst, num_buffers * sizeof(vk::DeviceSize));
                            std::memcpy(sh.strides.data(), st_dst, num_buffers * sizeof(vk::DeviceSize));
                        }
                        sh.has_sizes_strides = !dynamic_input;
                        sh.valid = true;
                    } else {
                        sh.valid = false;
                    }
                } else {
                    auto& st = sched->GetBindSkipStats();
                    st.verify_checks.fetch_add(1, std::memory_order_relaxed);
                    if (!sh.valid || sh.has_sizes_strides != !dynamic_input || sh.count < num_buffers ||
                        std::memcmp(sh.buffers.data(), buf_dst, num_buffers * sizeof(vk::Buffer)) != 0 ||
                        std::memcmp(sh.offsets.data(), off_dst, num_buffers * sizeof(vk::DeviceSize)) != 0 ||
                        (!dynamic_input &&
                         (std::memcmp(sh.sizes.data(), sz_dst, num_buffers * sizeof(vk::DeviceSize)) != 0 ||
                          std::memcmp(sh.strides.data(), st_dst, num_buffers * sizeof(vk::DeviceSize)) != 0))) {
                        st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
        return;
    }

    scheduler.ReserveRecordData(
        (need_input ? n_bind * sizeof(v.bindings[0]) + n_attr * sizeof(v.attributes[0]) : 0) +
        (need_buffers ? num_buffers * (sizeof(vk::Buffer) + (dynamic_input ? 1 : 3) * sizeof(vk::DeviceSize)) : 0) +
        192);
    if (dynamic_input) {
        if (need_input && !need_buffers) {
            auto* b_dst = scheduler.AllocateRecordArray<vk::VertexInputBindingDescription2EXT>(n_bind);
            if (n_bind) std::memcpy(b_dst, v.bindings.data(), n_bind * sizeof(v.bindings[0]));
            auto* a_dst = scheduler.AllocateRecordArray<vk::VertexInputAttributeDescription2EXT>(n_attr);
            if (n_attr) std::memcpy(a_dst, v.attributes.data(), n_attr * sizeof(v.attributes[0]));
            const std::span<const vk::VertexInputBindingDescription2EXT> bindings{b_dst, n_bind};
            const std::span<const vk::VertexInputAttributeDescription2EXT> attributes{a_dst, n_attr};
            scheduler.Record([bindings, attributes](vk::CommandBuffer cmdbuf) {
                cmdbuf.setVertexInputEXT(bindings, attributes);
            });
            return;
        }
        if (!need_input && need_buffers) {
            auto* buf_dst = scheduler.AllocateRecordArray<vk::Buffer>(num_buffers);
            auto* off_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
            std::memcpy(buf_dst, v.host_buffers.data(), num_buffers * sizeof(vk::Buffer));
            std::memcpy(off_dst, v.host_offsets.data(), num_buffers * sizeof(vk::DeviceSize));
            scheduler.Record([num_buffers, buf_dst, off_dst](vk::CommandBuffer cmdbuf) {
                cmdbuf.bindVertexBuffers(0, num_buffers, buf_dst, off_dst);
            });
            return;
        }
        auto* b_dst = scheduler.AllocateRecordArray<vk::VertexInputBindingDescription2EXT>(n_bind);
        if (n_bind) std::memcpy(b_dst, v.bindings.data(), n_bind * sizeof(v.bindings[0]));
        auto* a_dst = scheduler.AllocateRecordArray<vk::VertexInputAttributeDescription2EXT>(n_attr);
        if (n_attr) std::memcpy(a_dst, v.attributes.data(), n_attr * sizeof(v.attributes[0]));
        const std::span<const vk::VertexInputBindingDescription2EXT> bindings{b_dst, n_bind};
        const std::span<const vk::VertexInputAttributeDescription2EXT> attributes{a_dst, n_attr};
        auto* buf_dst = scheduler.AllocateRecordArray<vk::Buffer>(num_buffers);
        auto* off_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
        std::memcpy(buf_dst, v.host_buffers.data(), num_buffers * sizeof(vk::Buffer));
        std::memcpy(off_dst, v.host_offsets.data(), num_buffers * sizeof(vk::DeviceSize));
        scheduler.Record([bindings, attributes, num_buffers, buf_dst, off_dst](vk::CommandBuffer cmdbuf) {
            cmdbuf.setVertexInputEXT(bindings, attributes);
            cmdbuf.bindVertexBuffers(0, num_buffers, buf_dst, off_dst);
        });
        return;
    }
    if (!need_buffers) {
        return;
    }
    auto* buf_dst = scheduler.AllocateRecordArray<vk::Buffer>(num_buffers);
    auto* off_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
    auto* sz_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
    auto* st_dst = scheduler.AllocateRecordArray<vk::DeviceSize>(num_buffers);
    std::memcpy(buf_dst, v.host_buffers.data(), num_buffers * sizeof(vk::Buffer));
    std::memcpy(off_dst, v.host_offsets.data(), num_buffers * sizeof(vk::DeviceSize));
    std::memcpy(sz_dst, v.host_sizes.data(), num_buffers * sizeof(vk::DeviceSize));
    std::memcpy(st_dst, v.host_strides.data(), num_buffers * sizeof(vk::DeviceSize));
    scheduler.Record([num_buffers, buf_dst, off_dst, sz_dst, st_dst](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindVertexBuffers2(0, num_buffers, buf_dst, off_dst, sz_dst, st_dst);
    });
}

void Rasterizer::ResolveVertexBuffers(const GraphicsPipeline* pipeline,
                                      const PreparedDraw* prepared) {
    const auto& regs = Regs();
    auto& v = vertex_binds;
    BbPhase::Scope phase_inputs{BbPhase::VxInputs};  // stopped before the buffer lookups
    v.num_buffers = 0;
    v.host_buffers.clear();
    v.host_offsets.clear();
    v.host_sizes.clear();
    v.host_strides.clear();
    auto& attributes = v.attributes;
    auto& bindings = v.bindings;
    attributes.clear();
    bindings.clear();
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> divisors;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    // Inputs a draw-preparation worker read from the same registers and (verified) user data.
    const auto& fetch = pipeline->GetFetchShader();
    const PreparedVertexInputs* ready =
        prepared && prepared->vertex.valid && instance.IsVertexInputDynamicState() && fetch &&
                fetch->attributes.size() == prepared->vertex.count && !FrameCapture::Active() &&
                !BbToggle::Disabled(BbToggle::PreparedResources)
            ? &prepared->vertex
            : nullptr;
    if (ready) {
        attributes.assign(ready->attributes, ready->attributes + ready->count);
        bindings.assign(ready->bindings, ready->bindings + ready->count);
        guest_buffers.assign(ready->buffers, ready->buffers + ready->count);
    } else {
        pipeline->GetVertexInputs(attributes, bindings, divisors, guest_buffers,
                                  regs.vgt_instance_step_rate_0, regs.vgt_instance_step_rate_1);
    }

    if (bindings.empty()) {
        // If there are no bindings, there is nothing further to do.
        return;
    }
    if (motion_draw && !guest_buffers.empty()) {
        // Include every stream: identical position buffers can be paired with different
        // skinning/instance data. Index topology and base offsets are matched separately.
        motion_geometry = ready ? ready->buffers_hash
                                : XXH3_64bits(guest_buffers.data(),
                                              guest_buffers.size() * sizeof(AmdGpu::Buffer));
    }
    // Object motion research: vertex streams of G-buffer draws.
    if (FrameCapture::Active() && gbuffer_draw) {
        for (const auto& vb : guest_buffers) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  gb vb at %#llx size %u stride %u",
                          (unsigned long long)vb.base_address, u32(vb.GetSize()),
                          u32(vb.GetStride()));
            FrameCapture::Note(note);
        }
    }

    struct BufferRange {
        VAddr base_address;
        VAddr end_address;
        const VideoCore::Buffer* buffer;
        u64 offset;

        [[nodiscard]] size_t GetSize() const {
            return end_address - base_address;
        }
    };

    phase_inputs.Stop();
    BbPhase::Scope phase_obtain{BbPhase::VxObtain};
    // Build list of ranges covering the requested buffers
    VertexInputs<BufferRange> ranges{};
    VertexInputs<BufferRange> ranges_merged{};
    if (ready) {
        for (u32 i = 0; i < ready->num_ranges; ++i) {
            ranges_merged.emplace_back(ready->ranges[i].base, ready->ranges[i].end);
        }
    } else {
        for (const auto& buffer : guest_buffers) {
            if (buffer.base_address != 0 && buffer.GetSize() > 0) {
                ranges.emplace_back(buffer.base_address, buffer.base_address + buffer.GetSize());
            }
        }
    }

    // Merge connecting ranges together
    if (!ranges.empty()) {
        std::ranges::sort(ranges, [](const BufferRange& lhv, const BufferRange& rhv) {
            return lhv.base_address < rhv.base_address;
        });
        ranges_merged.emplace_back(ranges[0]);
        for (auto range : ranges) {
            auto& prev_range = ranges_merged.back();
            if (prev_range.end_address < range.base_address) {
                ranges_merged.emplace_back(range);
            } else {
                prev_range.end_address = std::max(prev_range.end_address, range.end_address);
            }
        }
    }

    // Map buffers for merged ranges
    {
        BbPhase::Scope phase_buffer{BbPhase::VxBuffer};
        for (auto& range : ranges_merged) {
            const u64 size = memory->ClampRangeSize(range.base_address, range.GetSize());
            std::tie(range.buffer, range.offset) =
                buffer_cache.ObtainBuffer(range.base_address, size, false);
            needs_barrier |= runtime.IsBufferAccessed(range.buffer, range.offset, size);
        }
    }
#if BB_NVTX
    // BB_B_PHASES: vertex ranges per draw, and how many take the small-buffer (stream copy) path.
    if (BbPhase::counting) {
        u32 small = 0;
        for (const auto& range : ranges_merged) {
            small += range.GetSize() <= 16_KB;
        }
        BbPhase::Note(BbPhase::EvVxDraws);
        BbPhase::Note(BbPhase::EvVxRanges, ranges_merged.size());
        BbPhase::Note(BbPhase::EvVxSmall, small);
    }
#endif

    // Bind vertex buffers
    auto& host_buffers = v.host_buffers;
    auto& host_offsets = v.host_offsets;
    auto& host_sizes = v.host_sizes;
    auto& host_strides = v.host_strides;
    u32 stream_with_memory = 0;
    for (const auto& buffer : guest_buffers) {
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            const auto host_buffer_info =
                ready ? ranges_merged.begin() + ready->range_index[stream_with_memory++]
                      : std::ranges::find_if(ranges_merged, [&](const BufferRange& range) {
                            return buffer.base_address >= range.base_address &&
                                   buffer.base_address < range.end_address;
                        });
            ASSERT(host_buffer_info != ranges_merged.cend());
            host_buffers.emplace_back(host_buffer_info->buffer->Handle());
            host_offsets.push_back(host_buffer_info->offset + buffer.base_address -
                                   host_buffer_info->base_address);
        } else {
            host_buffers.emplace_back(VK_NULL_HANDLE);
            host_offsets.push_back(0);
        }
        host_sizes.push_back(buffer.GetSize());
        host_strides.push_back(buffer.GetStride());
    }

    v.num_buffers = static_cast<u32>(guest_buffers.size());
}

void Rasterizer::BindIndexBuffer(u32 index_offset) {
    ResolveIndexBuffer(index_offset);
    EmitIndexBuffer();
}

void Rasterizer::EmitIndexBuffer() {
    const bool need_ibo =
        scheduler.NeedBindIndexBuffer(index_bind.handle, index_bind.offset, index_bind.type);
    const bool verify_binds = Scheduler::SkipRedundantBindsMode() == 2;
    if (!verify_binds) [[likely]] {
        if (!need_ibo) {
            return;
        }
        scheduler.Record([handle = index_bind.handle, offset = index_bind.offset,
                          type = index_bind.type](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindIndexBuffer(handle, offset, type);
        });
        return;
    }
    auto* sched = &scheduler;
    scheduler.Record([sched, need_ibo, handle = index_bind.handle, offset = index_bind.offset,
                      type = index_bind.type](vk::CommandBuffer cmdbuf) {
        auto& sh = sched->GetRecorderBindShadow().index_buffer;
        if (need_ibo) {
            cmdbuf.bindIndexBuffer(handle, offset, type);
            sh = {handle, offset, type, true};
        } else {
            auto& st = sched->GetBindSkipStats();
            st.verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (!sh.valid || sh.handle != handle || sh.offset != offset || sh.type != type) {
                st.verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
}

void Rasterizer::ResolveIndexBuffer(u32 index_offset) {
    const auto& regs = Regs();

    // Figure out index type and size.
    const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
    const vk::IndexType index_type = is_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr index_address =
        regs.index_base_address.Address<VAddr>() + index_offset * index_size;

    // Bind index buffer.
    const u32 index_buffer_size = regs.num_indices * index_size;
    const auto [buffer, offset] =
        buffer_cache.ObtainBuffer(index_address, index_buffer_size, false);
    needs_barrier |= runtime.IsBufferAccessed(buffer, offset, index_buffer_size);
    index_bind = {buffer->Handle(), offset, index_type};
}

void Rasterizer::ResetBindings(bool is_compute) {
    buffer_cache.NoteBindingsRecorded();
    for (auto& image_id : bound_images) {
        texture_cache.GetImage(image_id).binding = {};
    }
    for (const auto [buffer, offset, size, is_written] : bound_buffers) {
        const auto dst_stage = is_compute ? vk::PipelineStageFlagBits2::eComputeShader
                                          : vk::PipelineStageFlagBits2::eAllGraphics;
        const auto write_flag =
            is_written ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlagBits2::eNone;
        runtime.AccessBuffer(buffer, offset, size, dst_stage,
                             vk::AccessFlagBits2::eShaderRead | write_flag);
    }
    bound_images.clear();
    bound_buffers.clear();
    needs_barrier = false;
}

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Most of the time when a metadata is updated with a shader it gets cleared. It means
    // we can skip the whole dispatch and update the tracked state instead. Also, it is not
    // intended to be consumed and in such rare cases (e.g. HTile introspection, CRAA) we
    // will need its full emulation anyways.
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);

    // Assume if a shader reads metadata, it is a copy shader.
    for (const auto& desc : info.buffers) {
        const VAddr address = desc.GetSharp(info).base_address;
        if (!desc.IsSpecial() && !desc.is_written && texture_cache.IsMeta(address)) {
            return false;
        }
    }

    // Metadata surfaces are tiled and thus need address calculation to be written properly.
    // If a shader wants to encode HTILE, for example, from a depth image it will have to compute
    // proper tile address from dispatch invocation id. This address calculation contains an xor
    // operation so use it as a heuristic for metadata writes that are probably not clears.
    if (!info.has_bitwise_xor) {
        // Assume if a shader writes metadata without address calculation, it is a clear shader.
        for (const auto& desc : info.buffers) {
            const VAddr address = desc.GetSharp(info).base_address;
            if (!desc.IsSpecial() && desc.is_written && texture_cache.ClearMeta(address)) {
                // Assume all slices were updates
                LOG_TRACE(Render_Vulkan, "Metadata update skipped");
                // bbport: the next draw takes the full path, which turns the pending clear into one (the memo only
                // looks at register clears). Same recording thread as BeginRendering.
                begin_memo.valid = false;
                return true;
            }
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // Those 2 buffers must both be formatted. One must be source and another destination.
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }

    // Buffers must have the same size and each thread of the dispatch must copy 1 dword of data
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs_pgm.dim_x != (buf0.GetSize() / 256)) {
        return false;
    }

    // Find images the buffer alias
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return false;
    }
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image copy must be valid
    VideoCore::Image& image0 = texture_cache.GetImage(image0_id);
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image0.info.guest_size != image1.info.guest_size ||
        image0.info.pitch != image1.info.pitch || image0.info.guest_size != buf0.GetSize() ||
        image0.info.num_bits != image1.info.num_bits) {
        return false;
    }

    // Perform image copy
    VideoCore::Image& src_image = desc0.is_written ? image1 : image0;
    VideoCore::Image& dst_image = desc0.is_written ? image0 : image1;
    // Render-pass setup normally resolves HTILE fast clears. A compute copy can be
    // the first reader when an empty depth pass has no draws, so materialize the
    // clear before copying the source's old pixels (including depth-to-color copies).
    if (src_image.info.props.is_depth) {
        const VAddr htile_address = src_image.info.meta_info.htile_addr;
        // HTILE metadata tracks up to 32 independently cleared slices.
        const u32 num_slices = std::min(src_image.info.resources.layers, 32u);
        for (u32 slice = 0; slice < num_slices; ++slice) {
            if (!texture_cache.IsMetaCleared(htile_address, slice)) {
                continue;
            }
            VideoCore::SubresourceRange range;
            range.base.layer = slice;
            range.extent.layers = 1;
            runtime.ClearDepth(&src_image, range, Regs().depth_clear);
            texture_cache.TouchMeta(htile_address, slice, false);
        }
    }
    // When the two forms cannot be copied between, let the game's own compute copy run.
    return runtime.CopyColorAndDepth(&src_image, &dst_image);
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // From those 2 buffers, first must hold the clear vector and second the image being cleared
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (desc0.is_formatted || !desc1.is_formatted || desc0.is_written || !desc1.is_written) {
        return false;
    }

    // First buffer must have size of vec4 and second the size of a single layer
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    const u32 buf1_bpp = AmdGpu::NumBitsPerBlock(buf1.GetDataFmt());
    if (buf0.GetSize() != 16 || (cs_pgm.dim_x * 128ULL * (buf1_bpp / 8)) != buf1.GetSize()) {
        return false;
    }

    // Find image the buffer alias
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image clear must be valid
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image1.info.guest_size != buf1.GetSize() || image1.info.num_bits != buf1_bpp ||
        image1.info.props.is_depth) {
        return false;
    }

    // Perform image clear
    const float* values = reinterpret_cast<float*>(buf0.base_address);
    const vk::ClearValue clear = {
        .color = {.float32 = std::array<float, 4>{values[0], values[1], values[2], values[3]}},
    };
    const VideoCore::SubresourceRange range = {
        .base =
            {
                .level = 0,
                .layer = 0,
            },
        .extent = image1.info.resources,
    };
    runtime.ClearImage(&image1, range, clear);
    return true;
}

void Rasterizer::BindBuffers(const Shader::Info& stage, const PreparedStage* prepared,
                             Shader::Backend::Bindings& binding,
                             Shader::PushData& push_data, u32& write_index) {
    const u64 alignment = instance.StorageMinAlignment();
    // bbport: the anti-aliasing pass's camera (NoteTaaBuffer) only feeds frame generation and DriveAA. Recognising
    // it reads every 416/512-byte constant buffer of slots 0 and 1, and from 1080p render the constant ring is in VRAM:
    // uncached reads over PCIe, ~14% of the draw recording thread at 1440p.
    // Skipped while neither runs (checked per call: both can be switched on in game); BB_TAA_SNIFF=1 always.
    static const bool sniff_always = [] {
        const char* env = std::getenv("BB_TAA_SNIFF");
        return env && env[0] == '1';
    }();
    const bool note_taa = sniff_always || BbSettings::Get().frame_gen != BbSettings::FrameGenOff ||
                          drive_aa->Active();
    // While neither consumer runs the camera is not refreshed: its readiness is dropped when they go off, so one
    // switched back on waits for both constant buffers again instead of an old camera.
    if (g_taa_noted && !note_taa && g_drive_motion) {
        g_drive_motion->Consume();
    }
    g_taa_noted = note_taa;
    const RingStage* ring_stage = nullptr;
    for (u32 i = 0; i < num_ring_stages; ++i) {
        if (ring_stages[i].info == &stage) {
            ring_stage = &ring_stages[i];
            break;
        }
    }
    u32 ring_cursor = 0;
    for (u32 buffer_index = 0; buffer_index < stage.buffers.size(); ++buffer_index) {
        const auto& desc = stage.buffers[buffer_index];
        const RingBinding* ring = nullptr;
        if (ring_stage && ring_cursor < ring_stage->count &&
            ring_stage->bindings[ring_cursor].index == buffer_index) {
            ring = &ring_stage->bindings[ring_cursor++];
        }
        if (ring) {
            // Copied by the GPU command thread into the constant ring (read-only).
            if (!desc.IsSpecial()) {
                // The copy the draw binds, made at decode: the guest memory may hold a later draw's values.
                const u8* ring_data = ring->host_copy ? constant_ring->HostCopy(ring->offset)
                                                      : constant_ring->Data(ring->offset);
                if (ring->size == 864 && gbuffer_draw) {
                    camera_motion->OnConstants(reinterpret_cast<const float*>(ring_data));
                }
                if (note_taa) {
                    NoteTaaBuffer(stage.pgm_hash, buffer_index, ring_data, ring->size);
                }
                push_data.AddOffset(binding.buffer, 0);
            }
            buffer_infos.emplace_back(constant_ring->Handle(), ring->offset, ring->size);
        } else if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::GdsBuffer) {
                const auto* gds_buf = buffer_cache.GetGdsBuffer();
                buffer_infos.emplace_back(gds_buf->Handle(), 0, gds_buf->SizeBytes());
                needs_barrier |= runtime.IsBufferAccessed(gds_buf, 0, gds_buf->SizeBytes(), desc.is_written);
                // The GDS writes of a shader (the count of rain drops) are noted like any other buffer's, so the
                // copy that reads the count into memory waits for that shader.
                bound_buffers.emplace_back(gds_buf, 0, gds_buf->SizeBytes(), desc.is_written);
            } else if (desc.buffer_type == Shader::BufferType::Flatbuf) {
                auto& vk_buffer = buffer_cache.GetStreamBuffer();
                const u32 ubo_size = stage.FlatUserData().size() * sizeof(u32);
                const u64 offset =
                    vk_buffer.Copy(stage.FlatUserData().data(), ubo_size, alignment);
                buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
            } else if (desc.buffer_type == Shader::BufferType::ClipPlanes) {
                // Permutations compiled without enabled planes never read the buffer, so the
                // declared binding is satisfied with a null descriptor instead of a copy.
                if (Regs().clipper_control.user_clip_plane_enable == 0) {
                    buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
                } else {
                    auto& vk_buffer = buffer_cache.GetStreamBuffer();
                    std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                        const auto& plane = Regs().clip_user_data[i];
                        planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                        planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                        planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                        planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                    }
                    const u32 ubo_size = static_cast<u32>(sizeof(planes));
                    const u64 offset = vk_buffer.Copy(planes.data(), ubo_size, alignment);
                    buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
                }
            } else if (desc.buffer_type == Shader::BufferType::BdaPagetable) {
                const auto* bda_buffer = buffer_cache.GetBdaPageTableBuffer();
                buffer_infos.emplace_back(bda_buffer->Handle(), 0, bda_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::FaultBuffer) {
                const auto* fault_buffer = buffer_cache.GetFaultBuffer();
                buffer_infos.emplace_back(fault_buffer->Handle(), 0, fault_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::SharedMemory) {
                auto& lds_buffer = buffer_cache.GetStreamBuffer();
                const auto& cs_program = CsRegs();
                const auto lds_size = cs_program.SharedMemSize() * cs_program.NumWorkgroups();
                const auto [data, offset] = lds_buffer.Map(lds_size, alignment);
                std::memset(data, 0, lds_size);
                lds_buffer.Commit();
                buffer_infos.emplace_back(lds_buffer.Handle(), offset, lds_size);
            } else {
                UNREACHABLE_MSG("Unexpected buffer type {}", u32(desc.buffer_type));
            }
        } else {
            const auto vsharp =
                prepared ? prepared->buffer_sharps[buffer_index] : desc.GetSharp(stage);
            if (note_taa && vsharp.base_address != 0 && memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                NoteTaaBuffer(stage.pgm_hash, buffer_index, reinterpret_cast<const void*>(vsharp.base_address),
                              vsharp.GetSize());
            }
            if (vsharp.GetSize() == 864 && gbuffer_draw &&
                memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                camera_motion->OnConstants(reinterpret_cast<const float*>(vsharp.base_address));
            }
            // Object motion research: the vertex shader buffers of G-buffer draws.
            if (FrameCapture::Active() && gbuffer_draw && stage.sw_stage == Shader::SwStage::Vertex &&
                vsharp.base_address != 0 && memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                const auto* f = reinterpret_cast<const float*>(vsharp.base_address);
                char note[192];
                std::snprintf(note, sizeof(note),
                              "\n  gb vs %08x slot %u at %#llx size %u stride %u: %g %g %g %g",
                              u32(stage.pgm_hash), binding.buffer,
                              (unsigned long long)vsharp.base_address, u32(vsharp.GetSize()),
                              u32(vsharp.GetStride()), f[0], f[1], f[2], f[3]);
                FrameCapture::Note(note);
            }
            if (FrameCapture::Active() && vsharp.base_address != 0 && vsharp.GetSize() != 0 &&
                memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                FrameCapture::Buffer(stage.pgm_hash, binding.buffer, vsharp.base_address,
                                     reinterpret_cast<const void*>(vsharp.base_address),
                                     memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize()));
            }
            if (vsharp.base_address == 0 || vsharp.GetSize() == 0) {
                buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
            } else {
                u64 size = memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize());
                if (size != vsharp.GetSize()) {
                    LOG_ERROR(Render, "Clamped size from {} to {} for stage {:#x}",
                              vsharp.GetSize(), size, stage.pgm_hash);
                }
                if (desc.is_written) {
                    // bbport: BB_READBACK_LOG names the shader that wrote what the guest reads back.
                    if constexpr (BB_DIAGNOSTICS) BbTrace::writer_tag.store(stage.pgm_hash ^ (u64(stage.sw_stage) << 60), std::memory_order_relaxed);
                }
                auto [buffer, offset] = buffer_cache.ObtainBuffer(
                    vsharp.base_address, size, desc.is_written, desc.is_formatted);
                // The non-ring path needs its own immutable copy as well. Never modify
                // shared guest constants or a GPU-written buffer in place.
                if (!desc.is_written && MotionBlurConstants(stage, buffer_index, size) &&
                    !buffer_cache.IsRegionGpuModified(vsharp.base_address, size)) {
                    std::array<float, DriveMotionBlur::Bytes / sizeof(float)> shadow;
                    memory->CopySparseMemory(vsharp.base_address, reinterpret_cast<u8*>(shadow.data()), size);
                    if (CorrectMotionBlur(stage, shadow.data(), size)) {
                        auto& stream = buffer_cache.GetStreamBuffer();
                        offset = stream.Copy(shadow.data(), size, alignment);
                        buffer = &stream;
                    }
                }
                // DriveClub reads hardware HTILE for local-light/probe culling. Vulkan depth
                // writes do not update that guest metadata; captured tiles stay at 0x0000000f.
                // In this shader bits 18..31 are Zmin and bits 12..17 encode the Z span through
                // a 64-entry table. Index 63 expands to 16383, so 0x0003f00f covers [0,1].
                // Local volumes are tested against actual per-pixel positions by 2c918c06.
                static const bool lighting_cull_fix = [] {
                    const char* value = std::getenv("BB_LIGHTING_CULL_FIX");
                    return !value || std::atoi(value) != 0; // enabled by default; 0 restores baseline
                }();
                if (lighting_cull_fix && stage.pgm_hash == 0xbfce517cull && buffer_index == 1) {
                    runtime.FillBuffer(buffer, offset, size, 0x0003f00fu);
                    static u32 logged{};
                    if (logged++ < 8) {
                        LOG_WARNING(Render_Vulkan,
                                    "DriveClub culling: expanded HTILE at {:#x}, {} bytes",
                                    vsharp.base_address, size);
                    }
                }
                bool host_lighting_list = false;
                const bool list_writer = stage.pgm_hash == 0xbfce517cull && buffer_index == 5;
                const bool list_reader = stage.pgm_hash == 0x2c918c06ull && buffer_index == 1;
                if (lighting_cull_fix && (list_writer || list_reader) && !stage.buffers.empty()) {
                    const auto constants = stage.buffers[0].GetSharp(stage);
                    if (constants.GetSize() >= 112 &&
                        memory->IsValidGpuMapping(constants.base_address, 112)) {
                        const auto* words = reinterpret_cast<const u32*>(constants.base_address);
                        const u32 w = words[22], h = words[23];
                        if (w > 0 && h > 0 && w <= 8192 && h <= 8192) {
                            const u64 tiles = u64((w + 15) / 16) * ((h + 15) / 16);
                            const u64 required = tiles * 100; // count + up to 24 volume IDs
                            if (required > size) {
                                auto& replacement = lighting_lists[vsharp.base_address];
                                if (list_writer && (!replacement || replacement->SizeBytes() < required)) {
                                    if (replacement) {
                                        scheduler.DeferOperation([old = std::move(replacement)] {});
                                    }
                                    replacement = std::make_unique<VideoCore::Buffer>(
                                        instance, 0, required, VideoCore::MemoryType::DeviceLocal,
                                        "DriveClub expanded lighting tile list");
                                    LOG_WARNING(Render_Vulkan,
                                                "DriveClub culling: resized host tile list {} -> {} bytes ({}x{})",
                                                size, required, w, h);
                                }
                                if (replacement && replacement->SizeBytes() >= required) {
                                    buffer = replacement.get();
                                    offset = 0;
                                    size = required;
                                    host_lighting_list = true;
                                    if (list_writer) {
                                        // The cached culling shader also guards writes with the
                                        // original descriptor's record count in the first live UD.
                                        push_data.ud_regs[0] = static_cast<u32>(tiles);
                                    }
                                }
                            }
                        }
                    }
                }
                const u64 offset_aligned = Common::AlignDown(offset, alignment);
                const u64 adjust = offset - offset_aligned;
                if (adjust % 4 != 0) {
                    LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                                stage.pgm_hash);
                }
                push_data.AddOffset(binding.buffer, adjust);
                buffer_infos.emplace_back(buffer->Handle(), offset_aligned, size + adjust);
                // bbport: the stream buffer is only written by the host (copies of read-only
                // guest data, reused after the GPU finished with it): no GPU hazard to track.
                // ~500k such binds per second in DriveClub each inserted a barrier tracker range.
                static const bool track_stream = [] {
                    const char* env = std::getenv("BB_TRACK_STREAM");
                    return env && env[0] == '1';
                }();
                if (track_stream || desc.is_written || !buffer_cache.IsHostWrittenBuffer(buffer)) {
                    bound_buffers.emplace_back(buffer, offset, size, desc.is_written);
                    needs_barrier |=
                        runtime.IsBufferAccessed(buffer, offset, size, desc.is_written);
                }
                if (desc.is_written && !host_lighting_list) {
                    // Raw storage-buffer writes can also make an aliased cached image stale.
                    texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size);
                }
            }
        }

        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eStorageBuffer;
        set_write.pImageInfo = nullptr;
        set_write.pBufferInfo = &buffer_infos.back();
        set_write.pTexelBufferView = nullptr;
        ++binding.buffer;
    }
}

Rasterizer::ImageDescCacheEntry& Rasterizer::CachedImageDescEntry(const AmdGpu::Image& sharp,
                                                                   const Shader::ImageResource& res,
                                                                   u64 hash) {
    std::array<u64, 4> key;
    std::memcpy(key.data(), &sharp, sizeof(key));
    const u32 flags = u32(res.is_written) | u32(res.is_depth) << 1 | u32(res.is_array) << 2 |
                      u32(res.native_cube) << 3;
    // Two-way set associative: a frame binds a few thousand distinct T#s.
    auto* set = &image_desc_cache[(hash % (image_desc_cache.size() / 2)) * 2];
    const auto matches = [&](const ImageDescCacheEntry& e) {
        return e.flags == flags && e.sharp == key;
    };
    const bool disabled = BbToggle::Disabled(BbToggle::ImageDescCache);
    ImageDescCacheEntry* slot = nullptr;
    if (!disabled && matches(set[0])) {
        slot = &set[0];
    } else if (!disabled && matches(set[1])) {
        slot = &set[1];
    } else {
        // Replace the least recently used way that no binding of this call points at.
        slot = set[0].last_use <= set[1].last_use ? &set[0] : &set[1];
        if (slot->pinned == bind_epoch) {
            slot = slot == &set[0] ? &set[1] : &set[0];
        }
        if (slot->pinned == bind_epoch) {
            slot = &image_desc_overflow.emplace_back();
        }
    }
    slot->last_use = ++desc_use_counter;
    auto& entry = *slot;
    if (entry.flags != flags || entry.sharp != key ||
        BbToggle::Disabled(BbToggle::ImageDescCache)) {
        BbPhase::Note(BbPhase::EvTexDescMiss);
        entry.desc = VideoCore::TextureCache::ImageDesc{sharp, res};
        entry.sharp = key;
        entry.flags = flags;
        entry.found_generation = ~0ULL;
        entry.view_memo = {};
    }
    return entry;
}


// BB_RANGE_BARRIERS: see BindTextures.
static bool RangeBarriers() {
    static const bool on = [] {
        const char* env = std::getenv("BB_RANGE_BARRIERS");
        return !env || env[0] != '0';
    }();
    return on;
}

static bool Overlap(const VideoCore::SubresourceRange& a, const VideoCore::SubresourceRange& b) {
    return a.base.level < b.base.level + b.extent.levels && b.base.level < a.base.level + a.extent.levels &&
           a.base.layer < b.base.layer + b.extent.layers && b.base.layer < a.base.layer + a.extent.layers;
}

/// Whether a compute dispatch using `image` in GENERAL can go without a barrier after the dispatches since the
/// image's last barrier; if so its ranges join theirs.
template <typename Ranges>
static bool ContinueGeneralRun(VideoCore::Image& image, const Ranges& read, const Ranges& written) {
    auto& run = image.backing->general_ranges;
    const auto& state = image.backing->state;
    static std::atomic<u64> skipped{0}, barriers{0}, logged{0};
    const bool same_state = run.valid && run.epoch == image.backing->access_epoch &&
                            image.backing->subresource_states.empty() && state.layout == vk::ImageLayout::eGeneral &&
                            state.access_mask == (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite) &&
                            run.read.size() + read.size() <= 64 && run.written.size() + written.size() <= 64;
    const auto hits = [](const auto& ranges, const auto& others) {
        for (const auto& r : ranges) {
            for (const auto& o : others) {
                if (Overlap(r, o)) {
                    return true;
                }
            }
        }
        return false;
    };
    const bool skip =
        same_state && !hits(read, run.written) && !hits(written, run.written) && !hits(written, run.read);
    if (logged.fetch_add(1, std::memory_order_relaxed) < 24) {
        std::string text;
        for (const auto* ranges : {&read, &written}) {
            text += ranges == &read ? " reads" : " writes";
            for (const auto& r : *ranges) {
                text += fmt::format(" [mip {}+{} layer {}+{}]", r.base.level, r.extent.levels, r.base.layer,
                                    r.extent.layers);
            }
        }
        std::printf("BB_RANGE_BARRIERS: image %llx %ux%u%s: %s\n",
                    static_cast<unsigned long long>(image.info.guest_address),
                    image.info.size.width, image.info.size.height, text.c_str(),
                    skip ? "no barrier" : same_state ? "barrier (overlap)" : "barrier (new run)");
    }
    if (!skip) {
        barriers.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    run.read.insert(run.read.end(), read.begin(), read.end());
    run.written.insert(run.written.end(), written.begin(), written.end());
    if ((skipped.fetch_add(1, std::memory_order_relaxed) & 4095) == 0) {
        std::printf("BB_RANGE_BARRIERS: %llu compute barriers skipped, %llu kept (image %llx %ux%u, %u mips, %u layers)\n",
                    static_cast<unsigned long long>(skipped.load()), static_cast<unsigned long long>(barriers.load()),
                    static_cast<unsigned long long>(image.info.guest_address), image.info.size.width,
                    image.info.size.height, image.info.resources.levels, image.info.resources.layers);
    }
    return true;
}

void Rasterizer::BindTextures(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding, u32& write_index,
                              bool& barrier, bool on_helper) {
    if (stage.images.empty()) {
        BindSamplers(stage, prepared, binding, write_index);
        return;
    }
    const u32 first_image_idx = image_infos.size();
    TextureSet* set_slot = nullptr;
    // A draw into the display buffer may be the one OnComposite waits for: never a memoized set.
    const bool composite_pending = fg_in_display && (drive_aa->LatePending() || hdr_capture_next);
    bool set_hit = false;
    if (!on_helper && !composite_pending) {
        BbPhase::Scope phase_set{BbPhase::TexSetCheck};
        set_hit = BindTexturesFromSet(stage, prepared, first_image_idx, barrier, set_slot);
    }
    if (set_hit) {
        // Descriptor writes: one per image (no mip arrays in a memoized set).
        for (u32 i = 0; i < stage.images.size(); ++i) {
            auto& set_write = set_writes[write_index++];
            set_write.dstSet = VK_NULL_HANDLE;
            set_write.dstBinding = binding.unified++;
            set_write.dstArrayElement = 0;
            set_write.descriptorCount = 1;
            set_write.descriptorType = vk::DescriptorType::eSampledImage;
            set_write.pImageInfo = &image_infos[first_image_idx + i];
            set_write.pBufferInfo = nullptr;
            set_write.pTexelBufferView = nullptr;
        }
        BindSamplers(stage, prepared, binding, write_index);
        return;
    }
    BbPhase::Scope phase_resolve{BbPhase::TexResolve};
    image_bindings.clear();
    image_binding_entries.clear();
    image_desc_overflow.clear();
    image_desc_storage.clear();
    ++bind_epoch;
    // To emulate storing to explicit mip levels, build a descriptor array with each mip level.
    boost::container::small_vector<u32, 8> image_descriptor_array_sizes;
    // TextureSetMemo: what this call resolves, to remember when the set qualifies.
    std::array<TextureSetEntry, TextureSet::MaxImages> resolved{};
    TextureSetRanges resolved_ranges{};
    bool set_ok = set_slot != nullptr;
    std::optional<TextureSetScope> scope;
    if (const auto* pages = texture_cache.MemoPages(); set_ok && pages) {
        scope.emplace(pages->Snapshot());
    }
#if BB_DIAGNOSTICS
    std::optional<BbTextureAudit::Entry> audit;
    if (set_ok && BbTextureAudit::Enabled()) {
        audit.emplace().stamp = BbTextureAudit::Snapshot();
    }
#endif
    // SampleSceneProxies: bindings that may read a reduced scene proxy instead of the native
    // image (normalized sampling only; see Shader::ImageResource::needs_native).
    boost::container::small_vector<bool, 16> binding_proxy_ok;
    const bool sample_proxies = !BbToggle::Disabled(BbToggle::SampleSceneProxies) &&
                                !on_helper && scene_targets->Reduced();
    // Upscaling: the game's anti-aliased picture is replaced by the upscaled one where it is
    // sampled by UV.
    const bool drive_redirect = !on_helper && drive_aa->Upscaling();

    BbPhase::Seq rseq; // BB_B_PHASES (profiling builds)
    rseq.Next(BbPhase::TrFind);
    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        const auto tsharp =
            prepared ? prepared->image_sharps[image_index] : image_desc.GetSharp(stage);
#if BB_DIAGNOSTICS
        if (audit && (tsharp.Address() == 0 ||
                          tsharp.GetDataFmt() == AmdGpu::DataFormat::FormatInvalid)) {
            audit->complete = false;
        }
#endif
        // bbport: a hash lookup per texture per draw for a diagnostic only.
        static const bool warn_meta = std::getenv("BB_WARN_META_TEXTURE") != nullptr;
        if (warn_meta && texture_cache.IsMeta(tsharp.Address())) {
            LOG_WARNING(Render_Vulkan, "Unexpected metadata read by a shader (texture)");
        }

        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid) {
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        if (!memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt)) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid T# address={:#x}, pitch={}, width={}, "
                        "data_format={}, num_format={}",
                        tsharp.Address(), tsharp.pitch, tsharp.width, static_cast<u32>(data_fmt),
                        static_cast<u32>(num_fmt));
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        const Shader::MipStorageFallbackMode mip_fallback_mode = image_desc.mip_fallback_mode;
        // Same as image_desc.NumBindings(stage), without fetching the T# again.
        const u32 num_bindings =
            mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex
                ? static_cast<u32>(tsharp.last_level - tsharp.base_level + 1)
                : 1u;
        const bool proxy_candidate = (sample_proxies || drive_redirect) && num_bindings == 1 &&
                                     !image_desc.needs_native && !image_desc.is_written &&
                                     mip_fallback_mode == Shader::MipStorageFallbackMode::None;

        auto& desc_entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
#if BB_DIAGNOSTICS
        if (audit) {
            audit->Add(desc_entry.desc.info.guest_address, desc_entry.desc.info.guest_size);
        }
#endif
        // BB_SCENE_DEBUG: proxied scene targets this binding reads at the native size, and why.
        const auto debug_native = [&](const VideoCore::Image& image) {
            if (!scene_debug_frame || proxy_candidate || !image.scene_proxy) return;
            std::printf("Scene native read: %s %016llx %s %ux%u needs_native %d written %d "
                        "bindings %u mip_fallback %d\n",
                        stage.sw_stage == Shader::SwStage::Compute ? "cs" : "gfx",
                        (unsigned long long)stage.pgm_hash,
                        vk::to_string(image.info.pixel_format).c_str(), image.info.size.width,
                        image.info.size.height, int(image_desc.needs_native),
                        int(image_desc.is_written), num_bindings, int(mip_fallback_mode));
        };
        for (auto i = 0; i < num_bindings; i++) {
            // bbport: a plain binding (no mip override) of the same T# resolves to the same image
            // while no image was registered or unregistered.
            // BB_TEX_REVALIDATE=1 (opt-in): ... or while no registry change since then touched the memory of the T#
            // or of the image it found (TextureCache::RegistryChangedIn). DriveClub switches ~7 images a frame between
            // their depth and color forms, and each switch reset every memoized binding: ~270 full FindImage calls a
            // frame, half of the lookups. On: 97% fewer FindImage calls, 0 of 389k revalidations resolved
            // differently (BB_TEX_REVALIDATE_VERIFY), stage B -0.22 ms a frame; FPS inconclusive over 5 rounds
            // (62.9 vs 63.5, two runs with a hitch), so off by default.
            static const bool tex_revalidate = [] {
                const char* env = std::getenv("BB_TEX_REVALIDATE");
                return env && env[0] == '1';
            }();
            const u64 registry_now = texture_cache.RegistryGeneration();
            if (tex_revalidate && mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                desc_entry.found_generation != registry_now && desc_entry.found_generation != ~0ULL &&
                desc_entry.found_id &&
                !texture_cache.RegistryChangedIn(desc_entry.found_generation, desc_entry.found_begin,
                                                 desc_entry.found_end)) {
#if BB_NVTX
                // Profiling builds: BB_TEX_REVALIDATE_VERIFY=1 runs the lookup anyway and counts disagreements.
                static const bool verify = std::getenv("BB_TEX_REVALIDATE_VERIFY") != nullptr;
                if (verify) {
                    static u64 checks = 0, mismatches = 0;
                    auto check_desc = desc_entry.desc;
                    const VideoCore::ImageId again = texture_cache.FindImage(check_desc);
                    ++checks;
                    mismatches += again != desc_entry.found_id;
                    if ((checks & 4095) == 0) {
                        std::printf("Texture binding revalidation check: %llu checked, %llu resolved differently\n",
                                    (unsigned long long)checks, (unsigned long long)mismatches);
                        std::fflush(stdout);
                    }
                }
#endif
                if (texture_cache.RegistryGeneration() == registry_now) {
                    desc_entry.found_generation = registry_now;
                }
            }
            if (mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                desc_entry.found_generation == texture_cache.RegistryGeneration() &&
                !BbToggle::Disabled(BbToggle::TextureBindingMemo)) {
                BbPhase::Note(BbPhase::EvTexMemo);
                desc_entry.pinned = bind_epoch;
                auto& [image_id, _] =
                    image_bindings.emplace_back(desc_entry.found_id, &desc_entry.found_desc);
                image_binding_entries.push_back(&desc_entry);
                binding_proxy_ok.push_back(proxy_candidate);
                texture_cache.MarkFound(image_id);
                auto* image = &texture_cache.GetImage(image_id);
                if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                    scope.reset();
                    image_id = depth_image_id;
                    image = &texture_cache.GetImage(image_id);
                }
                debug_native(*image);
                if (image->binding.is_bound) {
                    image->binding.force_general |= image_desc.is_written;
                }
                image->binding.is_bound = 1u;
                continue;
            }
            auto& desc = image_desc_storage.emplace_back(desc_entry.desc);
            auto& [image_id, _] = image_bindings.emplace_back(VideoCore::ImageId{}, &desc);
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(proxy_candidate);

            if (mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(num_bindings == 1);
                desc.view_info.range.base.level += image_desc.constant_mip_index;
                desc.view_info.range.extent.levels = 1;
            } else if (mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                desc.view_info.range.base.level += i;
                desc.view_info.range.extent.levels = 1;
            }

            const u64 generation = texture_cache.RegistryGeneration();
            BbPhase::Note(BbPhase::EvTexFind);
            image_id = texture_cache.FindImage(desc);
            if (mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                generation == texture_cache.RegistryGeneration() &&
                desc_entry.pinned != bind_epoch) {
                desc_entry.found_generation = generation;
                desc_entry.found_id = image_id;
                desc_entry.found_desc = desc;
                desc_entry.view_memo = {};
                if (image_id) {
                    const auto& found = texture_cache.GetImage(image_id).info;
                    desc_entry.found_begin = std::min(desc.info.guest_address, found.guest_address);
                    desc_entry.found_end = std::max(desc.info.guest_address + desc.info.guest_size,
                                                    found.guest_address + found.guest_size);
                }
            }
            auto* image = &texture_cache.GetImage(image_id);
            if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                // If this image has an associated depth image, it's a stencil attachment.
                // Redirect the access to the actual depth-stencil buffer.
                scope.reset();
                image_id = depth_image_id;
                image = &texture_cache.GetImage(image_id);
            }
            debug_native(*image);
            if (BbStats::mirror_skipping.load(std::memory_order_relaxed) && image->info.size.width == 768 &&
                image->info.size.height == 512 && BbStats::IsMirrorTarget(image->info.guest_address)) {
                if (BbStats::enabled) {
                    BbStats::NoteMirrorConsumer(image->info.guest_address,
                                                stage.pgm_hash ^ (image_desc.is_written ? (1ull << 63) : 0ull));
                }
                // A compute pass working from a picture that was not redrawn this frame would apply the same input
                // again (a simulation that accumulates, such as water on the windscreen, then jumps): it is dropped
                // together with the draws, so its result simply stays as it was.
                if (stage.sw_stage == Shader::SwStage::Compute && BbStats::MirrorStale(image->info.guest_address)) {
                    skip_mirror_dispatch = true;
                }
                // A draw into the mirror scene that reads one of its pictures is a feedback pass: learn its shader.
                if (!image_desc.is_written && stage.sw_stage != Shader::SwStage::Compute &&
                    Regs().color_buffers[0] && Regs().color_buffers[0].Pitch() == 768 &&
                    Regs().color_buffers[0].Height() == 512) {
                    BbStats::NoteMirrorFeedback(stage.pgm_hash);
                }
            }
            if (image->binding.is_bound) {
                // The image is already bound. In case if it is about to be used as storage we
                // need to force general layout on it.
                image->binding.force_general |= image_desc.is_written;
            }
            image->binding.is_bound = 1u;
        }

        image_descriptor_array_sizes.push_back(num_bindings);
    }

    // bbport: BB_RANGE_BARRIERS (default on, =0 off). A compute dispatch that samples an image and stores into it
    // binds the whole image in GENERAL, and every such dispatch emitted a full barrier: DriveClub's cube prefilter
    // (cs c56053b9, 54 dispatches a frame, one mip of one face each) ran one dispatch at a time, ~10 us each even for
    // 1x1 mips. Such a dispatch needs no barrier when what it reads does not
    // overlap what the dispatches since the last barrier wrote, and what it writes overlaps nothing they read or
    // wrote; any other access to the image (GetBarriers bumps access_epoch) ends that run.
    struct GeneralUse {
        VideoCore::ImageId id;
        boost::container::small_vector<VideoCore::SubresourceRange, 4> read, written;
        bool handled;
        bool narrowed;
    };
    boost::container::small_vector<GeneralUse, 4> general_uses;
    // bbport: BB_CUBE_LOD_RANGE (=2 default, =1, =0 off). The cube prefilter (cs c56053b9) samples the cube with one
    // explicit LOD, CB dword 22 converted from an integer, and stores one face of one mip. Its read range is the levels
    // that LOD selects (Vulkan level selection with the sampler's clamps and mip mode) instead of the whole view, so
    // the faces of one mip need no barrier between them. Gated on: sampler bias 0 (it applies to an explicit LOD), no
    // view minimum LOD, the ring copy of the CB (the bytes the GPU reads), one sampled image and one sampler.
    // =1 narrows only for an isotropic sampler (BB_ANISO forces anisotropy on this one), and a
    // linear mip mode keeps the next level as read (fetched with weight 0). =2 narrows at an integer LOD and samples
    // that dispatch with point mips and no anisotropy (the same texels and weights: one level, zero derivatives), after
    // CubeLodSelfTest showed on this GPU that the two samplers return identical bits (once per S# and format; a
    // failure keeps the whole view; BB_CUBE_LOD_RANGE_SELFTEST=0 skips it). Any doubt: the whole view.
    struct CubeLod {
        float lambda;
        bool linear;
        AmdGpu::Sampler sharp;
    };
    std::optional<CubeLod> cube_lod;
    u32 cube_sampler = 0; // BindSamplers: 1 isotropic, 2 point mips
    static const int cube_mode = [] {
        // Default =2; =0 off.
        const char* env = std::getenv("BB_CUBE_LOD_RANGE");
        return !env ? 2 : env[0] == '0' ? 0 : env[0] == '1' ? 1 : 2;
    }();
    if (cube_mode && RangeBarriers() && stage.sw_stage == Shader::SwStage::Compute &&
        stage.pgm_hash == 0xc56053b9 && stage.samplers.size() == 1 && !stage.buffers.empty() &&
        !stage.buffers[0].IsSpecial() && !stage.samplers[0].is_depth &&
        std::ranges::count_if(image_bindings, [](const auto& b) {
            return b.second->type != VideoCore::TextureCache::BindingType::Storage;
        }) == 1) {
        const RingBinding* ring = num_ring_stages ? FindRingBinding(stage, 0) : nullptr;
        const auto ssharp = prepared ? prepared->sampler_sharps[0] : stage.samplers[0].GetSharp(stage);
        const bool anisotropic = VideoCore::UsesAnisotropy(instance, ssharp, false);
        u32 lod = ~0u;
        if (ring && ring->size >= 23 * sizeof(u32) && ssharp.LodBias() == 0.0f &&
            ssharp.MinLod() <= ssharp.MaxLod() && (cube_mode == 2 || !anisotropic)) {
            const u8* ring_data = ring->host_copy ? constant_ring->HostCopy(ring->offset)
                                                  : constant_ring->Data(ring->offset);
            std::memcpy(&lod, ring_data + 22 * sizeof(u32), sizeof(lod));
            cube_lod = CubeLod{std::min(std::max(float(lod), ssharp.MinLod()), ssharp.MaxLod()),
                               ssharp.mip_filter == AmdGpu::MipFilter::Linear, ssharp};
        }
        static std::atomic<u32> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            std::printf("BB_CUBE_LOD_RANGE: ring %s lod %u bias %.3f min %.3f max %.3f mip filter %u%s -> %s\n",
                        ring ? "yes" : "no", lod, ssharp.LodBias(), ssharp.MinLod(), ssharp.MaxLod(),
                        u32(ssharp.mip_filter.Value()), anisotropic ? " anisotropic" : "",
                        cube_lod ? "narrow" : "whole view");
        }
    }
    // BB_CUBE_LOD_RANGE=2: whether the swapped sampler samples like the game's on this GPU (CubeLodSelfTest).
    const auto cube_sampler_verified = [&](const AmdGpu::Sampler& game, const AmdGpu::Sampler& swapped,
                                           const VideoCore::ImageViewInfo& view) {
        static const bool skip = [] {
            const char* env = std::getenv("BB_CUBE_LOD_RANGE_SELFTEST");
            return env && env[0] == '0';
        }();
        if (skip) {
            return true;
        }
        static std::mutex mutex;
        static std::unordered_map<u64, bool> verified;
        // The test image is shaped like the sampled view: its format, swizzle, level count, and a cube view when the
        // shader samples the cube natively (seamless filtering across faces).
        const bool cube = view.type == AmdGpu::ImageType::Cube;
        const std::array<u32, 7> shape{u32(view.format),      view.range.extent.levels, u32(view.mapping.r),
                                       u32(view.mapping.g), u32(view.mapping.b),       u32(view.mapping.a),
                                       u32(cube)};
        const u64 hash = XXH3_64bits(&game, sizeof(game)) ^ (XXH3_64bits(shape.data(), sizeof(shape)) * 31);
        std::scoped_lock lk{mutex};
        if (const auto it = verified.find(hash); it != verified.end()) {
            return it->second;
        }
        const auto reference = texture_cache.GetSampler(game, Regs().ta_bc_base, false, 0.0f);
        const auto candidate = texture_cache.GetSampler(swapped, Regs().ta_bc_base, false, 0.0f, true);
        const bool ok = CubeLodSelfTest(instance, reference, candidate, view.format, view.range.extent.levels,
                                        view.mapping,
                                        VideoCore::UsesAnisotropy(instance, game, false)
                                            ? "game sampler (anisotropic) vs point mips, isotropic"
                                            : "game sampler vs point mips, isotropic",
                                        cube);
        verified.emplace(hash, ok);
        return ok;
    };
    if (RangeBarriers() && stage.sw_stage == Shader::SwStage::Compute) {
        for (const auto& [id, desc_ptr] : image_bindings) {
            if (!id) {
                continue;
            }
            const auto& image = texture_cache.GetImage(id);
            if (!image.binding.force_general || image.binding.is_target || image.info.props.is_depth ||
                image.scene_proxy) {
                continue;
            }
            const auto it = std::ranges::find(general_uses, id, &GeneralUse::id);
            GeneralUse& use =
                it != general_uses.end() ? *it : general_uses.emplace_back(GeneralUse{id, {}, {}, false, false});
            const bool stored = desc_ptr->type == VideoCore::TextureCache::BindingType::Storage;
            auto range = desc_ptr->view_info.range;
            if (!stored && cube_lod && range.extent.levels > 0 && desc_ptr->view_info.min_lod == 0) {
                // Vulkan: d' = clamp(lambda, 0, q); nearest: ceil(d' + 0.5) - 1 or floor(d' + 0.5) (both
                // allowed); linear: floor(d') and min(floor(d') + 1, q).
                const u32 q = range.extent.levels - 1;
                const float d = std::min(std::max(cube_lod->lambda, 0.0f), float(q));
                const bool integer = float(u32(d)) == d;
                bool narrow = true;
                u32 lo, hi;
                if (cube_mode == 2) {
                    // One level, sampled with point mips and no anisotropy.
                    auto swapped = cube_lod->sharp;
                    swapped.mip_filter.Assign(AmdGpu::MipFilter::Point);
                    narrow = integer && cube_sampler_verified(cube_lod->sharp, swapped, desc_ptr->view_info);
                    lo = hi = u32(d);
                } else if (cube_lod->linear) {
                    lo = u32(std::floor(d));
                    hi = std::min(lo + 1, q);
                } else {
                    lo = u32(std::ceil(d + 0.5f)) - 1;
                    hi = std::min(u32(std::floor(d + 0.5f)), q);
                }
                if (narrow) {
                    const auto view = range;
                    range.base.level += lo;
                    range.extent.levels = hi - lo + 1;
                    use.narrowed = true;
                    cube_sampler = cube_mode == 2 ? 3 : 0;
                    static std::atomic<u32> logged{0};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                        std::printf("BB_CUBE_LOD_RANGE: image %llx lambda %.3f %s view [mip %u+%u] -> reads [mip "
                                    "%u+%u layer %u+%u]%s\n",
                                    static_cast<unsigned long long>(image.info.guest_address), cube_lod->lambda,
                                    cube_lod->linear ? "linear" : "nearest", view.base.level, view.extent.levels,
                                    range.base.level, range.extent.levels, range.base.layer, range.extent.layers,
                                    cube_sampler ? " (point mips, isotropic)" : "");
                    }
                }
            }
            (stored ? use.written : use.read).push_back(range);
        }
    }

    rseq.End();
    // Second pass to re-bind images that were updated after binding
    for (u32 binding_index = 0; binding_index < image_bindings.size(); ++binding_index) {
        auto& [image_id, desc_ptr] = image_bindings[binding_index];
        auto* memo_entry = image_binding_entries[binding_index];
        const auto& desc = *desc_ptr;
        bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        } else {
            if (auto& old_image = texture_cache.GetImage(image_id);
                old_image.binding.needs_rebind) {
                old_image.binding = {};
                auto& rebind_desc = image_desc_storage.emplace_back(desc);
                desc_ptr = &rebind_desc;
                image_id = texture_cache.FindImage(rebind_desc);
                memo_entry = nullptr;
                set_ok = false;
            }

            bound_images.emplace_back(image_id);

            auto& image = texture_cache.GetImage(image_id);
#if BB_DIAGNOSTICS
            if (audit) {
                audit->Add(image.info.guest_address, image.info.guest_size);
            }
#endif
            BbPhase::Scope phase_view{BbPhase::TrView};
            auto& image_view = texture_cache.FindTexture(
                image_id, desc, memo_entry ? &memo_entry->view_memo : nullptr, !on_helper);
            phase_view.Stop();
            const auto binding = image.binding;

            // Upscaling: the draw scaling the game's picture into the display buffer gets it
            // upscaled by FSR or DLSS (DriveAA::OnComposite) and samples that instead, below.
            if (drive_redirect && composite_pending && binding_proxy_ok[binding_index] && !is_storage &&
                !binding.is_target && drive_aa->WantsComposite(image)) {
                drive_aa->OnComposite(image_id);
            }
            // HDR output: the scene picture the composite samples (the upscaled one when it
            // stands in), copied with the picture before the UI.
            if (hdr_capture_next && fg_in_display && !on_helper && !is_storage) {
                if (drive_redirect && drive_aa->Redirects(image_id)) {
                    hdr_scene_upscaled = true;
                } else if (image.info.pixel_format == vk::Format::eB10G11R11UfloatPack32 &&
                           (!hdr_scene_image ||
                            u64(image.info.size.width) * image.info.size.height >
                                u64(texture_cache.GetImage(hdr_scene_image).info.size.width) *
                                    texture_cache.GetImage(hdr_scene_image).info.size.height)) {
                    hdr_scene_image = image_id;
                }
            }
            if (drive_redirect && binding_proxy_ok[binding_index] && !is_storage &&
                !binding.force_general && !binding.is_target && drive_aa->Redirects(image_id)) {
                vk::ImageView redirected;
                vk::ImageLayout redirected_layout;
                drive_aa->Redirect(image_view.info.mapping, redirected, redirected_layout);
                image.usage.texture = 1u;
                image_infos.emplace_back(VK_NULL_HANDLE, redirected, redirected_layout);
                set_ok = false;
                continue;
            }
            // bbport: a proxied scene image sampled with normalized coordinates reads the proxy:
            // no resample to the native size (the native image is not touched).
            if (binding_proxy_ok[binding_index] && !is_storage && !binding.force_general &&
                !binding.is_target &&
                !(upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
                if (const auto proxy = scene_targets->SampleProxy(image, desc.view_info)) {
                    image.usage.texture = 1u;
                    image_infos.emplace_back(VK_NULL_HANDLE, proxy->view, proxy->layout);
                    if (set_ok && binding_index < resolved.size()) {
                        auto& re = resolved[binding_index];
                        re = {};
                        re.view = proxy->view;
                        re.backing = image.backing;
                        re.id = image_id;
                        re.SetRange(desc.view_info.range);
                        re.proxy = true;
                        re.is_depth = image.info.props.is_depth;
                        resolved_ranges.bounds[binding_index] = {
                            std::min(desc.info.guest_address, image.info.guest_address),
                            std::max(desc.info.guest_address + desc.info.guest_size,
                                     image.info.guest_address + image.info.guest_size),
                        };
                    }
                    ++proxy_samples;
                    continue;
                }
            }
            // The image is either bound as storage in a separate descriptor or bound as render
            // target in feedback loop. Depth images are excluded because they can't be bound as
            // storage and feedback loop doesn't make sense for them
            BbPhase::Scope phase_transit{BbPhase::TrTransit};
            if ((binding.force_general || binding.is_target) && !image.info.props.is_depth) {
                const auto use = std::ranges::find(general_uses, image_id, &GeneralUse::id);
                if (instance.IsAttachmentFeedbackLoopLayoutSupported() && image.binding.is_target) {
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                        vk::PipelineStageFlagBits2::eAllGraphics, vk::AccessFlagBits2::eShaderRead);
                } else if (use != general_uses.end()) {
                    // BB_RANGE_BARRIERS: once per image and dispatch.
                    if (!use->handled) {
                        use->handled = true;
                        const bool joined = ContinueGeneralRun(image, use->read, use->written);
                        if (use->narrowed) {
                            static std::atomic<u64> cube_skips{0}, cube_total{0};
                            cube_skips.fetch_add(joined, std::memory_order_relaxed);
                            if ((cube_total.fetch_add(1, std::memory_order_relaxed) & 2047) == 0) {
                                std::printf("BB_CUBE_LOD_RANGE: %llu of %llu dispatches without a barrier\n",
                                            static_cast<unsigned long long>(cube_skips.load()),
                                            static_cast<unsigned long long>(cube_total.load()));
                            }
                        }
                        if (!joined) {
                            static const bool cs_stage_barrier = [] {
                                const char* env = std::getenv("BB_COMPUTE_STAGE_BARRIER");
                                return !env || env[0] != '0';
                            }();
                            const auto dst_stage =
                                (cs_stage_barrier && stage.sw_stage == Shader::SwStage::Compute)
                                    ? vk::PipelineStageFlagBits2::eComputeShader
                                    : vk::PipelineStageFlagBits2::eAllCommands;
                            barrier |= runtime.Transit(
                                &image, vk::ImageLayout::eGeneral, dst_stage,
                                vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
                            auto& run = image.backing->general_ranges;
                            run.read.assign(use->read.begin(), use->read.end());
                            run.written.assign(use->written.begin(), use->written.end());
                            run.epoch = image.backing->access_epoch;
                            run.valid = true;
                        }
                    }
                } else {
                    static const bool cs_stage_barrier = [] {
                        const char* env = std::getenv("BB_COMPUTE_STAGE_BARRIER");
                        return !env || env[0] != '0';
                    }();
                    const auto dst_stage =
                        (cs_stage_barrier && stage.sw_stage == Shader::SwStage::Compute)
                            ? vk::PipelineStageFlagBits2::eComputeShader
                            : vk::PipelineStageFlagBits2::eAllCommands;
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, dst_stage,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
                }
            } else {
                if (is_storage) {
                    static const bool cs_stage_barrier = [] {
                        const char* env = std::getenv("BB_COMPUTE_STAGE_BARRIER");
                        return !env || env[0] != '0';
                    }();
                    const auto dst_stage =
                        (cs_stage_barrier && stage.sw_stage == Shader::SwStage::Compute)
                            ? vk::PipelineStageFlagBits2::eComputeShader
                            : vk::PipelineStageFlagBits2::eAllCommands;
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, dst_stage,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                } else {
                    const auto new_layout = image.info.props.is_depth
                                                ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                                : vk::ImageLayout::eShaderReadOnlyOptimal;
                    if (FrameCapture::Active() && stage.sw_stage == Shader::SwStage::Vertex &&
                        !image.info.props.is_depth) {
                        DumpVertexTexture(instance, scheduler, runtime, image);
                    }
                    barrier |= runtime.Transit(
                        &image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead, desc.view_info.range);
                }
            }
            phase_transit.Stop();
            image.usage.storage |= is_storage;
            image.usage.texture |= !is_storage;
            if (FrameCapture::Active()) {
                FrameCapture::Sampled(image.info, is_storage);
            }

            vk::ImageView view = *image_view.image_view;
            vk::ImageLayout layout = image.backing->state.layout;
            if (upscaler->Enabled()) {
                // bbport: the display pass reads the upscaled frame (scaled presets).
                upscaler->RedirectSampled(image_id, image_view.info, view, layout);
            }
            image_infos.emplace_back(VK_NULL_HANDLE, view, layout);
            if (set_ok && binding_index < resolved.size()) {
                auto& re = resolved[binding_index];
                re = {};
                re.view = *image_view.image_view;
                re.backing = image.backing;
                re.id = image_id;
                re.SetRange(desc.view_info.range);
                re.proxy = false;
                re.is_depth = image.info.props.is_depth;
                resolved_ranges.bounds[binding_index] = {
                    std::min(desc.info.guest_address, image.info.guest_address),
                    std::max(desc.info.guest_address + desc.info.guest_size,
                             image.info.guest_address + image.info.guest_size),
                };
                set_ok = !is_storage && !binding.force_general && !binding.is_target;
                // An exact match can only be replaced by another image on the same pages.
                // Leave overlap resolution, depth/stencil and scene proxies on the global path.
                const auto& requested = desc.info;
                const auto& actual = image.info;
                if (scope && !actual.props.is_depth && !image.depth_id && !image.scene_proxy &&
                    actual.guest_address == requested.guest_address &&
                    actual.guest_size == requested.guest_size && actual.size == requested.size &&
                    actual.type == requested.type && actual.pixel_format == requested.pixel_format &&
                    !(actual.resources < requested.resources)) {
                    scope->ranges[binding_index] = VideoCore::TextureCache::MemoPageEpochs::Pages(
                        requested.guest_address, requested.guest_size);
                    scope->uids[binding_index] = image.image_uid;
                }
            }
        }
    }
    if (set_ok && image_bindings.size() == stage.images.size()) {
        const size_t slot_idx = static_cast<size_t>(set_slot - texture_sets.data());
        set_slot->generation = texture_cache.MembershipGeneration();
        set_slot->scene_generation = scene_targets->Generation();
        set_slot->count = static_cast<u32>(stage.images.size());
        set_slot->scoped = false;
        std::copy_n(resolved.begin(), set_slot->count, set_slot->entries.begin());
        std::copy_n(resolved_ranges.bounds.begin(), set_slot->count,
                    texture_set_ranges[slot_idx].bounds.begin());
        if (texture_cache.MemoPages()) {
            auto& saved = texture_set_scopes[slot_idx];
            if (scope && std::all_of(scope->ranges.begin(), scope->ranges.begin() + set_slot->count,
                                     [](auto range) {
                                         return range.count != 0 && range.count <=
                                             VideoCore::TextureCache::MemoPageEpochs::MaxCheckedPages;
                                     })) {
                if (!saved) {
                    saved = std::make_unique<TextureSetScope>(*scope);
                } else {
                    *saved = *scope;
                }
                set_slot->scoped = true;
                set_slot->generation = scope->stamp;
            } else {
                saved.reset();
            }
        }
#if BB_DIAGNOSTICS
        if (audit) {
            audit->complete &= audit->count == set_slot->count * 2;
            BbTextureAudit::Save(set_slot, *audit);
        }
#endif
    } else if (set_slot) {
        set_slot->key = 0;
    }

    u32 image_info_idx = first_image_idx;
    u32 image_binding_idx = 0;
    for (u32 array_size : image_descriptor_array_sizes) {
        const auto& desc = *image_bindings[image_binding_idx].second;
        const bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = array_size;
        set_write.descriptorType =
            is_storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        set_write.pImageInfo = &image_infos[image_info_idx];
        set_write.pBufferInfo = nullptr;
        set_write.pTexelBufferView = nullptr;

        image_info_idx += array_size;
        image_binding_idx += array_size;
        binding.unified += array_size;
    }

    BindSamplers(stage, prepared, binding, write_index, cube_sampler);
}

void Rasterizer::BindSamplers(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding, u32& write_index, u32 sampler0) {
    BbPhase::Scope phase_samplers{BbPhase::Samplers}; // BB_B_PHASES (profiling builds)
    const u32 count = static_cast<u32>(stage.samplers.size());
    if (count == 0) {
        return;
    }
    static const int tex_fast = [] {
        const char* env = std::getenv("BB_TEX_FAST");
        return env ? std::atoi(env) : 1;
    }();
    if (tex_fast != 0) {
        const auto ta_bc = Regs().ta_bc_base;
        const VAddr ta_bc_addr = ta_bc.Address();
        const u64 gen = texture_cache.SamplerGeneration();
        const u64 tick = texture_cache.CurrentGcTick();
        const u32 base_lod_bits = std::bit_cast<u32>(sampler_lod_bias);
        for (u32 sampler_index = 0; sampler_index < count; ++sampler_index) {
            const auto& sampler = stage.samplers[sampler_index];
            auto ssharp =
                prepared ? prepared->sampler_sharps[sampler_index] : sampler.GetSharp(stage);
            const bool isotropic = sampler_index == 0 && (sampler0 & 1);
            if (sampler_index == 0 && (sampler0 & 2)) {
                ssharp.mip_filter.Assign(AmdGpu::MipFilter::Point);
            }
            u64 s0 = 0, s1 = 0;
            std::memcpy(&s0, &ssharp, 8);
            std::memcpy(&s1, reinterpret_cast<const u8*>(&ssharp) + 8, 8);
            const u32 lod_bits = sampler.is_depth ? 0u : base_lod_bits;
            const u32 flags = u32(sampler.is_depth) | (u32(isotropic) << 1);
            const u64 mix = (s0 ^ (s1 * 0x9E3779B97F4A7C15ull) ^ (u64(lod_bits) << 32) ^
                             (u64(flags) << 17)) *
                            0xFF51AFD7ED558CCDull;
            auto& memo = local_sampler_memo[(mix ^ (mix >> 32)) & (local_sampler_memo.size() - 1)];
            vk::Sampler vk_sampler{};
            if (memo.generation == gen && memo.tick == tick && memo.s0 == s0 && memo.s1 == s1 &&
                memo.lod_bits == lod_bits && memo.flags == flags && memo.ta_bc_base == ta_bc_addr)
                [[likely]] {
                ++sampler_set_hits;
                vk_sampler = memo.handle;
                if (tex_fast == 2) [[unlikely]] {
                    const auto expected = texture_cache.GetSampler(
                        ssharp, ta_bc, sampler.is_depth,
                        sampler.is_depth ? 0.0f : sampler_lod_bias, isotropic);
                    ++tex_fast_verify_checks;
                    tex_fast_verify_mismatches[0] += expected != vk_sampler;
                }
            } else {
                ++sampler_set_misses;
                vk_sampler = texture_cache.GetSampler(
                    ssharp, ta_bc, sampler.is_depth,
                    sampler.is_depth ? 0.0f : sampler_lod_bias, isotropic);
                memo = {gen, tick, ta_bc_addr, s0, s1, lod_bits, flags, vk_sampler};
            }
            image_infos.emplace_back(vk_sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            auto& set_write = set_writes[write_index++];
            set_write.dstSet = VK_NULL_HANDLE;
            set_write.dstBinding = binding.unified++;
            set_write.dstArrayElement = 0;
            set_write.descriptorCount = 1;
            set_write.descriptorType = vk::DescriptorType::eSampler;
            set_write.pImageInfo = &image_infos.back();
            set_write.pBufferInfo = nullptr;
            set_write.pTexelBufferView = nullptr;
        }
        return;
    }
    for (u32 sampler_index = 0; sampler_index < count; ++sampler_index) {
        const auto& sampler = stage.samplers[sampler_index];
        auto ssharp =
            prepared ? prepared->sampler_sharps[sampler_index] : sampler.GetSharp(stage);
        // BB_CUBE_LOD_RANGE=2 (BindTextures): sampler 0 with point mips (2) and without anisotropy (1).
        const bool isotropic = sampler_index == 0 && (sampler0 & 1);
        if (sampler_index == 0 && (sampler0 & 2)) {
            ssharp.mip_filter.Assign(AmdGpu::MipFilter::Point);
        }
        const auto vk_sampler = texture_cache.GetSampler(
            ssharp, Regs().ta_bc_base, sampler.is_depth, sampler.is_depth ? 0.0f : sampler_lod_bias, isotropic);
        image_infos.emplace_back(vk_sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eSampler;
        set_write.pImageInfo = &image_infos.back();
        set_write.pBufferInfo = nullptr;
        set_write.pTexelBufferView = nullptr;
    }
}

Rasterizer::BeginSignature Rasterizer::MakeBeginSignature(const GraphicsPipeline* pipeline) {
    static const int rt_fast = [] {
        const char* env = std::getenv("BB_RT_FAST");
        return env ? std::atoi(env) : 1;
    }();
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    BeginSignature sig;
    const u32 num_color = std::bit_width(key.mrt_mask);
    for (u32 cb = 0; cb < num_color && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        sig.ids[cb] = cb_descs[cb].first;
        if (cb_descs[cb].first) {
            sig.views[cb] = cb_descs[cb].second.view_info;
            const auto& img = texture_cache.GetImage(cb_descs[cb].first);
            sig.guest_ranges[cb] = {img.info.guest_address,
                                    img.info.guest_address + img.info.guest_size};
        }
        sig.color_samples[cb] = key.color_samples[cb];
    }
    sig.ids[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.first;
    if (db_desc.first) {
        sig.views[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.second.view_info;
        const auto& img = texture_cache.GetImage(db_desc.first);
        sig.guest_ranges[AmdGpu::NUM_COLOR_BUFFERS] = {
            img.info.guest_address, img.info.guest_address + img.info.guest_size};
    }
    sig.mrt_mask = key.mrt_mask;
    sig.num_samples = key.num_samples;
    sig.motion = key.motion_vectors;
    sig.scene_started = scene_started;
    sig.raster_scaling = upscaler->RasterScaling();
    sig.upscaler_state = upscaler->RedirectState();
    sig.generation = texture_cache.RegistryGeneration();
    if (rt_fast != 0) {
        // BeginRenderingFull only reads depth_control.stencil_enable when !depth_clear_enable
        // (depth_write_enable is already captured in db_desc.second.view_info.is_storage).
        sig.depth_control = regs.depth_control.stencil_enable;
    } else {
        std::memcpy(&sig.depth_control, &regs.depth_control, sizeof(u32));
    }
    sig.depth_valid = regs.depth_buffer.DepthValid();
    sig.stencil_valid = regs.depth_buffer.StencilValid();
    return sig;
}

bool Rasterizer::BindTexturesFromSet(const Shader::Info& stage, const PreparedStage* prepared,
                                     u32 first_image_idx, bool& barrier, TextureSet*& slot) {
    const u32 count = static_cast<u32>(stage.images.size());
    // bbport: without a prepared draw (draw preparation is off in DriveClub) the T# hashes are
    // computed here from the current user data, so the set memo works on its own. Opt out with
    // BB_TEXTURE_SET_LOCAL=0.
    static const bool local_sets = [] {
        const char* env = std::getenv("BB_TEXTURE_SET_LOCAL");
        return !(env && env[0] == '0');
    }();
    if ((!prepared && !local_sets) || count == 0 || count > TextureSet::MaxImages ||
        BbToggle::Disabled(BbToggle::TextureSetMemo) || FrameCapture::Active()) {
        return false;
    }
    for (const auto& image : stage.images) {
        if (image.is_written || image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
            return false;
        }
    }
    BbPhase::Seq tseq;  // BB_B_PHASES (profiling builds): hash and key, validation, emit
    tseq.Next(BbPhase::TsHash);
    std::array<u64, TextureSet::MaxImages> local_hashes;
    const u64* image_hashes = prepared ? prepared->image_hashes : local_hashes.data();
    if (!prepared) {
        for (u32 i = 0; i < count; ++i) {
            local_hashes[i] = ImageDescHash(stage.images[i].GetSharp(stage), stage.images[i]);
        }
    }
    u64 key = reinterpret_cast<u64>(&stage) * 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < count; ++i) {
        key = (key ^ image_hashes[i]) * 0xFF51AFD7ED558CCDull;
        key ^= key >> 32;
    }
    key |= 1; // 0 marks an empty slot
    static const int tex_fast = [] {
        const char* env = std::getenv("BB_TEX_FAST");
        return env ? std::atoi(env) : 1;
    }();
    const u64 bucket = (key & (TextureSetBuckets - 1)) * TextureSetWays;
    size_t index = bucket;
    if (texture_sets[bucket].key == key) {
        index = bucket;
    } else if (texture_sets[bucket + 1].key == key) {
        index = bucket + 1;
    } else if (texture_sets[bucket].key == 0) {
        index = bucket;
    } else if (texture_sets[bucket + 1].key == 0) {
        index = bucket + 1;
    } else {
        index = bucket + (texture_set_misses & 1);
    }
    auto& set = texture_sets[index];
    slot = &set;
    const auto* pages = set.scoped ? texture_cache.MemoPages() : nullptr;
    const u64 generation = pages ? pages->Snapshot() : texture_cache.MembershipGeneration();
    const bool same_generation = set.generation == generation;
    const bool same_content = set.key == key && set.stage == &stage && set.count == count &&
                              set.scene_generation == scene_targets->Generation() &&
                              std::equal(set.hashes.begin(), set.hashes.begin() + count, image_hashes);
    const bool same_set = (same_generation || pages) && same_content;
    // bbport: BB_TEXSET_REVALIDATE (default on, =0 off): an image registered or unregistered since the set was
    // made only matters if its memory overlaps the set's bindings (TextureCache::MembershipChangedIn). Otherwise
    // the set is checked like any other (the image checks below) and kept. Each change used to reset all ~240
    // memoized sets: ~120 full lookups a frame at ~4.4 us each in the eight-car rain race.
    static const bool revalidate = [] {
        const char* env = std::getenv("BB_TEXSET_REVALIDATE");
        return !(env && env[0] == '0');
    }();
    bool revalidated = false;
    if (revalidate && !same_generation && !pages && same_content && set.generation != ~0ull) {
        revalidated = true;
        const auto& ranges = texture_set_ranges[index].bounds;
        for (u32 i = 0; i < count && revalidated; ++i) {
            const auto& entry = set.entries[i];
            revalidated = !entry.id || !texture_cache.MembershipChangedIn(
                                           set.generation, ranges[i].first, ranges[i].second);
        }
    }
    const TextureSetScope* scope = nullptr;
    if (same_set && !same_generation && pages && set.generation != ~0ull) {
#if BB_DIAGNOSTICS
        ++texture_scope_checks;
#endif
        if (const auto* saved = texture_set_scopes[index].get(); saved &&
            pages->Unchanged(saved->stamp, {saved->ranges.data(), count})) {
            scope = saved;
        }
    }
    const bool match = (same_set && (same_generation || scope)) || revalidated;
    if (!match) {
#if BB_DIAGNOSTICS
        if (BbTextureAudit::Enabled() && set.generation != generation && set.key == key &&
            set.stage == &stage && set.count == count &&
            set.scene_generation == scene_targets->Generation() &&
            std::equal(set.hashes.begin(), set.hashes.begin() + count, image_hashes)) {
            BbTextureAudit::Check(&set);
        }
#endif
        ++texture_set_why[set.key != key ? 0 : set.generation != generation ? 1 : 3];
        ++texture_set_misses;
        set.key = key;
        set.stage = &stage;
        set.count = 0;
        set.scoped = false;
        set.generation = ~0ull;
        std::copy_n(image_hashes, count, set.hashes.begin());
        return false;
    }
    // Every image still has the backing its view belongs to and needs no refresh.
    tseq.Next(BbPhase::TsValidate);
    std::array<VideoCore::Image*, TextureSet::MaxImages> imgs{};
    if (tex_fast != 0) {
        const bool proxies_on = !BbToggle::Disabled(BbToggle::SampleSceneProxies);
        const bool upscaler_on = upscaler->Enabled();
        const u64 gc_tick = texture_cache.CurrentGcTick();
        for (u32 i = 0; i < count; ++i) {
            const auto& entry = set.entries[i];
            if (!entry.id) {
                imgs[i] = nullptr;
                continue;
            }
            auto* checked = scope ? texture_cache.TryGetImage(entry.id, scope->uids[i])
                                  : &texture_cache.GetImage(entry.id);
            imgs[i] = checked;
            const bool up_to_date =
                checked && VideoCore::TextureCache::IsImageUpToDate(*checked, gc_tick);
            if (tex_fast == 2 && checked) [[unlikely]] {
                ++tex_fast_verify_checks;
                tex_fast_verify_mismatches[1] += (up_to_date != texture_cache.IsUpToDate(entry.id));
                tex_fast_verify_mismatches[2] +=
                    (entry.is_depth != static_cast<bool>(checked->info.props.is_depth));
            }
            if (!checked ||
                (scope && VideoCore::False(checked->flags & VideoCore::ImageFlagBits::Registered)) ||
                checked->backing != entry.backing || checked->binding.needs_rebind ||
                checked->binding.is_target || checked->binding.force_general ||
                drive_aa->Redirects(entry.id) || !up_to_date ||
                (entry.proxy ? !proxies_on ||
                                   !scene_targets->ProxyCurrent(*checked, entry.base_level,
                                                                entry.num_levels)
                             : checked->scene_proxy && proxies_on) ||
                (upscaler_on && upscaler->RedirectsSampled(entry.id))) {
                ++texture_set_why[2];
                ++texture_set_misses;
                set.generation = ~0ull;
                return false;
            }
        }
    } else {
        for (u32 i = 0; i < count; ++i) {
            const auto& entry = set.entries[i];
            if (!entry.id) {
                continue;
            }
            const auto* checked = scope ? texture_cache.TryGetImage(entry.id, scope->uids[i])
                                        : &texture_cache.GetImage(entry.id);
            // Proxy entries need a current proxy; native entries of a proxied image go through
            // BindTextures, which may sample the proxy instead.
            const bool proxies_on = !BbToggle::Disabled(BbToggle::SampleSceneProxies);
            if (!checked || (scope && VideoCore::False(checked->flags & VideoCore::ImageFlagBits::Registered)) ||
                checked->backing != entry.backing || checked->binding.needs_rebind ||
                checked->binding.is_target || checked->binding.force_general ||
                drive_aa->Redirects(entry.id) || !texture_cache.IsUpToDate(entry.id) ||
                (entry.proxy ? !proxies_on ||
                                   !scene_targets->ProxyCurrent(*checked, entry.base_level,
                                                                entry.num_levels)
                             : checked->scene_proxy && proxies_on) ||
                (upscaler->Enabled() && upscaler->RedirectsSampled(entry.id))) {
                ++texture_set_why[2];
                ++texture_set_misses;
                set.generation = ~0ull;
                return false;
            }
        }
    }
    if (scope) {
        set.generation = generation;
#if BB_DIAGNOSTICS
        ++texture_scope_hits;
#endif
    }
    if (revalidated) {
        set.generation = generation;
        ++texture_set_revalidated;
#if BB_NVTX
        // Profiling builds: BB_TEXSET_VERIFY=1 resolves each image of a kept set again and counts differences.
        static const bool verify = std::getenv("BB_TEXSET_VERIFY") != nullptr;
        if (verify && !prepared) {
            for (u32 i = 0; i < count; ++i) {
                const auto& entry = set.entries[i];
                if (!entry.id) {
                    continue;
                }
                auto desc = CachedImageDescEntry(stage.images[i].GetSharp(stage), stage.images[i]).desc;
                VideoCore::ImageId found = texture_cache.FindImage(desc);
                if (auto depth = texture_cache.GetAssociatedDepth(texture_cache.GetImage(found))) {
                    found = depth;
                }
                ++texture_set_verify_checks;
                texture_set_verify_mismatches += found != entry.id;
            }
            static auto window = std::chrono::steady_clock::now();
            if (const auto now = std::chrono::steady_clock::now(); now - window >= std::chrono::seconds(2)) {
                window = now;
                std::printf("Texture set revalidation check: %llu kept sets, %llu images checked, %llu resolved "
                            "differently\n",
                            static_cast<unsigned long long>(texture_set_revalidated),
                            static_cast<unsigned long long>(texture_set_verify_checks),
                            static_cast<unsigned long long>(texture_set_verify_mismatches));
                std::fflush(stdout);
            }
        }
#endif
    }
    ++texture_set_hits;
    tseq.Next(BbPhase::TsEmit);
    slot = nullptr;
    if (tex_fast != 0) {
        const u64 current_tick = scheduler.CurrentTick();
        for (u32 i = 0; i < count; ++i) {
            const auto& entry = set.entries[i];
            if (!entry.id) {
                image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
                continue;
            }
            auto& image = *imgs[i];
            image.tick_accessed_last = current_tick;
            image.binding.is_bound = 1u;
            bound_images.emplace_back(entry.id);
            image.usage.texture = 1u;
            if (entry.proxy) {
                image_infos.emplace_back(VK_NULL_HANDLE, entry.view,
                                         scene_targets->PrepareSample(image, entry.base_level));
                ++proxy_samples;
                continue;
            }
            const auto new_layout = entry.is_depth
                                        ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                        : vk::ImageLayout::eShaderReadOnlyOptimal;
            bool fast_hit = false;
            barrier |= runtime.TransitSampledRead(
                image, new_layout, entry.Range(),
                tex_fast == 2 ? &fast_hit : nullptr);
            if (tex_fast == 2) [[unlikely]] {
                transit_fast_hits += fast_hit;
                transit_fast_misses += !fast_hit;
                ++tex_fast_verify_checks;
                tex_fast_verify_mismatches[3] +=
                    (fast_hit && image.backing->state.layout != new_layout);
            }
            image_infos.emplace_back(VK_NULL_HANDLE, entry.view, image.backing->state.layout);
        }
        static const bool tf_log =
            (tex_fast == 2) || (BB_NVTX && std::getenv("BB_B_PHASES") != nullptr);
        if (tf_log) {
            if ((texture_set_hits & 0x3FF) == 0) {
                static auto tf_window = std::chrono::steady_clock::now();
                const auto now = std::chrono::steady_clock::now();
                if (now - tf_window >= std::chrono::seconds(2)) {
                    tf_window = now;
                    const u64 ts_tot = texture_set_hits + texture_set_misses;
                    const u64 ss_tot = sampler_set_hits + sampler_set_misses;
                    const u64 tr_tot = transit_fast_hits + transit_fast_misses;
                    std::printf("TexFast (BB_TEX_FAST=%d): texSet %.2f%% (%llu/%llu, key %llu gen %llu chk %llu) "
                                "samplerSet %.2f%% (%llu/%llu)",
                                tex_fast,
                                ts_tot ? 100.0 * double(texture_set_hits) / double(ts_tot) : 0.0,
                                static_cast<unsigned long long>(texture_set_hits),
                                static_cast<unsigned long long>(ts_tot),
                                static_cast<unsigned long long>(texture_set_why[0]),
                                static_cast<unsigned long long>(texture_set_why[1]),
                                static_cast<unsigned long long>(texture_set_why[2]),
                                ss_tot ? 100.0 * double(sampler_set_hits) / double(ss_tot) : 0.0,
                                static_cast<unsigned long long>(sampler_set_hits),
                                static_cast<unsigned long long>(ss_tot));
                    if (tex_fast == 2) {
                        const u64 mm_tot = tex_fast_verify_mismatches[0] +
                                           tex_fast_verify_mismatches[1] +
                                           tex_fast_verify_mismatches[2] +
                                           tex_fast_verify_mismatches[3];
                        std::printf(" transitFast %.2f%% (%llu/%llu) | verify: %llu checked, %llu mismatches "
                                    "[sampler %llu, dirty %llu, depth %llu, transit %llu]",
                                    tr_tot ? 100.0 * double(transit_fast_hits) / double(tr_tot) : 0.0,
                                    static_cast<unsigned long long>(transit_fast_hits),
                                    static_cast<unsigned long long>(tr_tot),
                                    static_cast<unsigned long long>(tex_fast_verify_checks),
                                    static_cast<unsigned long long>(mm_tot),
                                    static_cast<unsigned long long>(tex_fast_verify_mismatches[0]),
                                    static_cast<unsigned long long>(tex_fast_verify_mismatches[1]),
                                    static_cast<unsigned long long>(tex_fast_verify_mismatches[2]),
                                    static_cast<unsigned long long>(tex_fast_verify_mismatches[3]));
                    }
                    std::printf("\n");
                    std::fflush(stdout);
                }
            }
        }
    } else {
        for (u32 i = 0; i < count; ++i) {
            const auto& entry = set.entries[i];
            if (!entry.id) {
                image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
                continue;
            }
            texture_cache.MarkFound(entry.id);
            auto& image = texture_cache.GetImage(entry.id);
            image.binding.is_bound = 1u;
            bound_images.emplace_back(entry.id);
            image.usage.texture = 1u;
            if (entry.proxy) {
                image_infos.emplace_back(VK_NULL_HANDLE, entry.view,
                                         scene_targets->PrepareSample(image, entry.base_level));
                ++proxy_samples;
                continue;
            }
            const auto new_layout = image.info.props.is_depth
                                        ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                        : vk::ImageLayout::eShaderReadOnlyOptimal;
            barrier |= runtime.Transit(&image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                       vk::AccessFlagBits2::eShaderRead, entry.Range());
            image_infos.emplace_back(VK_NULL_HANDLE, entry.view, image.backing->state.layout);
        }
    }
    (void)first_image_idx;
    return true;
}

const RenderState& Rasterizer::BeginRendering(const GraphicsPipeline* pipeline) {
    // bbport: RenderStateMemo (see BeginMemo). BB_RT_FAST: 0 = old behavior, 1 (default) = pass_seq check,
    // cleared-pass memo normalization, narrowed depth_control, generation revalidation, const-ref return;
    // 2 = verify every fast-path hit against BeginRenderingFull.
    static const int rt_fast = [] {
        const char* env = std::getenv("BB_RT_FAST");
        return env ? std::atoi(env) : 1;
    }();
    const bool memo_on = !BbToggle::Disabled(BbToggle::RenderStateMemo) && !FrameCapture::Active();
#if BB_NVTX
    static const bool rt_log = (rt_fast == 2) || (std::getenv("BB_B_PHASES") != nullptr);
    static u64 rt_hits = 0, rt_misses = 0, rt_reval = 0, rt_verify_checks = 0, rt_verify_mismatches = 0;
    static std::array<u64, 8> rt_why{}; // 0:invalid 1:pass_closed 2:clear_reg 3:gen 4:key 5:dctrl 6:db 7:cb
    static auto rt_window = std::chrono::steady_clock::now();
    if (rt_log && ((rt_hits + rt_misses) & 0x3FF) == 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - rt_window >= std::chrono::seconds(2)) {
            rt_window = now;
            std::printf("RT memo (BB_RT_FAST=%d): %llu hits (%llu reval), %llu misses "
                        "[invalid %llu, pass %llu, clear %llu, gen %llu, key %llu, dctrl %llu, db %llu, cb %llu]",
                        rt_fast, static_cast<unsigned long long>(rt_hits),
                        static_cast<unsigned long long>(rt_reval),
                        static_cast<unsigned long long>(rt_misses),
                        static_cast<unsigned long long>(rt_why[0]),
                        static_cast<unsigned long long>(rt_why[1]),
                        static_cast<unsigned long long>(rt_why[2]),
                        static_cast<unsigned long long>(rt_why[3]),
                        static_cast<unsigned long long>(rt_why[4]),
                        static_cast<unsigned long long>(rt_why[5]),
                        static_cast<unsigned long long>(rt_why[6]),
                        static_cast<unsigned long long>(rt_why[7]));
            if (rt_fast == 2) {
                std::printf(" | verify: %llu checked, %llu mismatches",
                            static_cast<unsigned long long>(rt_verify_checks),
                            static_cast<unsigned long long>(rt_verify_mismatches));
            }
            std::printf("\n");
            std::fflush(stdout);
            rt_hits = rt_misses = rt_reval = 0;
            rt_why = {};
        }
    }
#endif
    if (BbStats::enabled && ((begin_memo_hits + begin_memo_misses) & 0x3FFFF) == 0x3FFFF) {
        std::printf("Render state memo: %llu hits, %llu misses; texture sets: %llu hits, %llu "
                    "misses\n",
                    static_cast<unsigned long long>(begin_memo_hits),
                    static_cast<unsigned long long>(begin_memo_misses),
                    static_cast<unsigned long long>(texture_set_hits),
                    static_cast<unsigned long long>(texture_set_misses));
        std::printf("  texture set misses: other key %llu, generation %llu, image check %llu, "
                    "other %llu\n",
                    (unsigned long long)texture_set_why[0], (unsigned long long)texture_set_why[1],
                    (unsigned long long)texture_set_why[2], (unsigned long long)texture_set_why[3]);
        std::printf("  scene proxies sampled directly: %llu bindings\n",
                    static_cast<unsigned long long>(proxy_samples));
        std::printf("  dynamic state memo: %llu hits, %llu misses\n",
                    static_cast<unsigned long long>(dyn_memo_hits),
                    static_cast<unsigned long long>(dyn_memo_misses));
        dyn_memo_hits = dyn_memo_misses = 0;
        proxy_samples = 0;
#if BB_DIAGNOSTICS
        std::printf("  texture page revalidation: %llu checks, %llu hits\n",
                    static_cast<unsigned long long>(texture_scope_checks),
                    static_cast<unsigned long long>(texture_scope_hits));
        texture_scope_checks = texture_scope_hits = 0;
        BbTextureAudit::Report();
#endif
        texture_set_why = {};
        begin_memo_hits = begin_memo_misses = texture_set_hits = texture_set_misses = 0;
    }
    last_begin_hit = false;
    if (memo_on) {
        const auto& regs = Regs();
        const auto& key = pipeline->GetGraphicsKey();
        const auto& sig = begin_memo.signature;
        u32 depth_ctrl = 0;
        if (rt_fast != 0) {
            depth_ctrl = regs.depth_control.stencil_enable;
        } else {
            std::memcpy(&depth_ctrl, &regs.depth_control, sizeof(u32));
        }
        const u64 cur_gen = texture_cache.RegistryGeneration();
        int miss_why = -1;
        bool usable = true;
        if (!begin_memo.valid) {
            usable = false;
            miss_why = 0;
        } else if (rt_fast != 0 ? (begin_memo.pass_seq == 0 ||
                                   scheduler.ActivePassSeq() != begin_memo.pass_seq)
                                : !scheduler.IsRenderingWith(begin_memo.state)) {
            usable = false;
            miss_why = 1;
        } else if (regs.depth_render_control.depth_clear_enable ||
                   regs.depth_render_control.stencil_clear_enable) {
            usable = false;
            miss_why = 2;
        } else if (sig.mrt_mask != key.mrt_mask || sig.num_samples != key.num_samples ||
                   sig.motion != key.motion_vectors || sig.scene_started != scene_started ||
                   sig.depth_valid != regs.depth_buffer.DepthValid() ||
                   sig.stencil_valid != regs.depth_buffer.StencilValid() ||
                   sig.raster_scaling != upscaler->RasterScaling() ||
                   sig.upscaler_state != upscaler->RedirectState()) {
            usable = false;
            miss_why = 4;
        } else if (sig.depth_control != depth_ctrl) {
            usable = false;
            miss_why = 5;
        } else if (sig.ids[AmdGpu::NUM_COLOR_BUFFERS] != db_desc.first) {
            usable = false;
            miss_why = 6;
        }
        const u32 num_color = std::bit_width(key.mrt_mask);
        bool revalidated = false;
        if (usable && sig.generation != cur_gen) {
            if (rt_fast != 0) {
                revalidated = true;
                if (db_desc.first) {
                    const auto [gb, ge] = sig.guest_ranges[AmdGpu::NUM_COLOR_BUFFERS];
                    revalidated = !texture_cache.MembershipChangedIn(sig.generation, gb, ge);
                }
                for (u32 cb = 0; cb < num_color && cb < AmdGpu::NUM_COLOR_BUFFERS && revalidated;
                     ++cb) {
                    if (sig.ids[cb]) {
                        const auto [gb, ge] = sig.guest_ranges[cb];
                        revalidated = !texture_cache.MembershipChangedIn(sig.generation, gb, ge);
                    }
                }
                if (!revalidated) {
                    usable = false;
                    miss_why = 3;
                }
            } else {
                usable = false;
                miss_why = 3;
            }
        }
        if (usable && db_desc.first) {
            const auto& image = texture_cache.GetImage(db_desc.first);
            if (image.binding.is_bound || image.binding.needs_rebind ||
                sig.views[AmdGpu::NUM_COLOR_BUFFERS] != db_desc.second.view_info) {
                usable = false;
                miss_why = 6;
            }
        }
        if (usable) {
            for (u32 cb = 0; cb < num_color && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
                const auto id = cb_descs[cb].first;
                if (sig.ids[cb] != id || sig.color_samples[cb] != key.color_samples[cb]) {
                    usable = false;
                    miss_why = 7;
                    break;
                }
                if (id) {
                    const auto& image = texture_cache.GetImage(id);
                    if (image.binding.is_bound || image.binding.needs_rebind ||
                        sig.views[cb] != cb_descs[cb].second.view_info) {
                        usable = false;
                        miss_why = 7;
                        break;
                    }
                }
            }
        }
        if (usable) {
            if (revalidated) {
                begin_memo.signature.generation = cur_gen;
#if BB_NVTX
                ++rt_reval;
#endif
            }
            if (rt_fast == 2) {
                const bool saved_needs_barrier = needs_barrier;
                const RenderState verify = BeginRenderingFull(pipeline);
                const bool ok = (verify == begin_memo.state) &&
                                (push_data.scene_size == begin_memo.scene_size) &&
                                (target_scale == begin_memo.target_scale) &&
                                !attachment_feedback_loop;
                needs_barrier = saved_needs_barrier;
#if BB_NVTX
                ++rt_verify_checks;
                if (!ok) {
                    ++rt_verify_mismatches;
                    if (rt_verify_mismatches <= 5) {
                        std::printf("RT fast MISMATCH #%llu: state_eq=%d scene_eq=%d scale_eq=%d "
                                    "fb=%d (mrt=%#x db_clear=%d,%d cb0_clear=%d)\n",
                                    static_cast<unsigned long long>(rt_verify_mismatches),
                                    int(verify == begin_memo.state),
                                    int(push_data.scene_size == begin_memo.scene_size),
                                    int(target_scale == begin_memo.target_scale),
                                    int(attachment_feedback_loop), key.mrt_mask,
                                    int(verify.depth_stencil_attachment.depth_clear),
                                    int(verify.depth_stencil_attachment.stencil_clear),
                                    int(verify.color_attachments[0].is_clear));
                        std::fflush(stdout);
                    }
                }
#else
                (void)ok;
#endif
            }
            ++begin_memo_hits;
#if BB_NVTX
            ++rt_hits;
#endif
            attachment_feedback_loop = false;
            push_data.scene_size = begin_memo.scene_size;
            target_scale = begin_memo.target_scale;
            last_begin_hit = true;
            return begin_memo.state;
        }
        ++begin_memo_misses;
#if BB_NVTX
        ++rt_misses;
        if (miss_why >= 0 && miss_why < 8) {
            ++rt_why[miss_why];
        }
#else
        (void)miss_why;
#endif
    }
    begin_memo.valid = false;
    begin_memo.pass_seq = 0;
    last_render_state = BeginRenderingFull(pipeline);
    if (memo_on && !attachment_feedback_loop) {
        // (is_clear of the depth attachment shares its bytes with has_depth.)
        bool clears = last_render_state.depth_stencil_attachment.depth_clear ||
                      last_render_state.depth_stencil_attachment.stencil_clear;
        for (u32 i = 0; i < last_render_state.num_color_attachments; ++i) {
            clears |= last_render_state.color_attachments[i].is_clear != 0;
        }
        if (rt_fast != 0) {
            // If a read-only depth draw was promoted to a writable layout solely for clearing
            // (FewerBarriers), Draw 2 will use a read-only layout instead — let Draw 2 populate memo.
            const bool depth_layout_promoted =
                db_desc.first && !db_desc.second.view_info.is_storage &&
                (last_render_state.depth_stencil_attachment.depth_clear ||
                 last_render_state.depth_stencil_attachment.stencil_clear);
            if (!depth_layout_promoted) {
                RenderState memo_state = last_render_state;
                if (clears) {
                    for (u32 i = 0; i < memo_state.num_color_attachments; ++i) {
                        memo_state.color_attachments[i].is_clear = 0;
                        memo_state.color_attachments[i].clear_value = {};
                    }
                    memo_state.depth_stencil_attachment.depth_clear = false;
                    memo_state.depth_stencil_attachment.stencil_clear = false;
                    memo_state.depth_stencil_attachment.clear_value = {};
                }
                begin_memo = {true, 0, MakeBeginSignature(pipeline), memo_state,
                              push_data.scene_size, target_scale};
            }
        } else if (!clears) {
            // Recomputed after the full path: it may have started the scene (scene_started).
            begin_memo = {true, 0, MakeBeginSignature(pipeline), last_render_state,
                          push_data.scene_size, target_scale};
        }
    }
    return last_render_state;
}

RenderState Rasterizer::BeginRenderingFull(const GraphicsPipeline* pipeline) {
    attachment_feedback_loop = false;
    using VulkanUpscalerTarget = TemporalUpscaler::Target;
    VulkanUpscalerTarget redirect{};
    bool color_redirected = false, depth_redirected = false;
    std::pair<u32, u32> guest_extent{1, 1};
    std::pair<vk::ImageView, vk::ImageLayout> original_color{};
    const auto& regs = Regs();
    const auto& key = pipeline->GetGraphicsKey();
    if (std::popcount(key.mrt_mask & 0x7f) >= 5 && db_desc.first &&
        scene_targets->EligibleScene(texture_cache.GetImage(db_desc.first))) scene_started = true;
    // A proxy attachment cannot represent MSAA or a feedback loop that reads the
    // same image through the guest's native descriptor during this draw.
    bool reduced = scene_started && upscaler->RasterScaling() && key.num_samples == 1;
    // BB_SCENE_DEBUG=<file>: once the file exists, why the passes of one frame keep the
    // native size (see NoteFrameStart).
    const bool debug_pass = scene_debug_frame && scene_started;
    std::string why;
    if (debug_pass) {
        why = fmt::format("pass vs {:08x} ps {:08x} mrt {:#x} samples {} raster_scaling {}:",
                          pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                          key.mrt_mask ? pipeline->GetStage(Shader::SwStage::Fragment).pgm_hash
                                       : 0,
                          key.mrt_mask, u32(key.num_samples), upscaler->RasterScaling());
    }
    // Only this pass's attachments: slots past the mask's width keep earlier passes' targets,
    // often the G-buffer images the lighting passes sample (bound), which kept those native.
    const u32 num_attachments = BbToggle::Disabled(BbToggle::SceneAttachmentsOnly)
                                    ? u32(cb_descs.size())
                                    : u32(std::bit_width(key.mrt_mask));
    // All attachments of a reduced pass share one proxy size (scene or half resolution).
    std::optional<SceneResolution::Size> pass_size;
    const auto same_size = [&](const VideoCore::Image& image, u32 level) {
        const auto proxy = scene_targets->ProxySize(image, level);
        if (!pass_size) pass_size = proxy;
        return *pass_size == proxy;
    };
    for (u32 cb = 0; cb < num_attachments; ++cb) {
        const auto& [id, desc] = cb_descs[cb];
        if (id) {
            const auto& image = texture_cache.GetImage(id);
            // Mip levels of eligible chains have their own proxies (SceneTargets::Get).
            if (!scene_targets->Eligible(image) || image.binding.is_bound ||
                image.binding.needs_rebind || desc.view_info.range.base.layer ||
                !same_size(image, desc.view_info.range.base.level)) reduced = false;
            if (debug_pass) {
                why += fmt::format(" [{} {}x{} eligible {} bound {} rebind {} level {} layer {}]",
                                   vk::to_string(image.info.pixel_format), image.info.size.width,
                                   image.info.size.height, scene_targets->Eligible(image),
                                   u32(image.binding.is_bound), u32(image.binding.needs_rebind),
                                   desc.view_info.range.base.level,
                                   desc.view_info.range.base.layer);
            }
        }
    }
    if (db_desc.first && (!scene_targets->Eligible(texture_cache.GetImage(db_desc.first)) ||
                          !same_size(texture_cache.GetImage(db_desc.first), 0))) {
        reduced = false;
    }
    if (debug_pass) {
        if (db_desc.first) {
            const auto& depth = texture_cache.GetImage(db_desc.first);
            why += fmt::format(" depth [{} {}x{} eligible {}]",
                               vk::to_string(depth.info.pixel_format), depth.info.size.width,
                               depth.info.size.height, scene_targets->Eligible(depth));
        }
        std::printf("Scene pass: reduced %d %s\n", reduced, why.c_str());
    }
    push_data.scene_size = reduced ? SceneResolution::Pack(scene_targets->Size()) : 0;
    if (BbStats::enabled) {
        if constexpr (BB_DIAGNOSTICS) BbStats::reduced_draws.fetch_add(reduced, std::memory_order_relaxed);
        if constexpr (BB_DIAGNOSTICS) BbStats::scene_draws.fetch_add(scene_started, std::memory_order_relaxed);
    }
    RenderState state;
    state.width = instance.GetMaxFramebufferWidth();
    state.height = instance.GetMaxFramebufferHeight();
    state.num_layers = std::numeric_limits<u16>::max();
    state.num_color_attachments = std::bit_width(key.mrt_mask);
    for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            state.color_attachments[cb] = {};
            continue;
        }
        auto* image = &texture_cache.GetImage(image_id);
        if (image->binding.needs_rebind) {
            last_targets[cb].generation = ~0ULL; // FindImage may rewrite the description
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
            image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        runtime.SetBackingSamples(image, key.color_samples[cb]);
        const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
        const auto slice = image_view.info.range.base.layer;
        const auto mip = image_view.info.range.base.level;

        const auto& col_buf = regs.color_buffers[cb];
        const bool is_clear = texture_cache.IsMetaCleared(col_buf.CmaskAddress(), slice);
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);

        if (reduced) {
            // The native image is resolved lazily when a shader/copy actually reads it.
        } else if (image->binding.is_bound) {
            ASSERT_MSG(!image->binding.force_general,
                       "Having image both as storage and render target is unsupported");
            runtime.FlushBarriers();
            needs_barrier |=
                runtime.Transit(image,
                                instance.IsAttachmentFeedbackLoopLayoutSupported()
                                    ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
                                    : vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                vk::AccessFlagBits2::eColorAttachmentWrite |
                                    vk::AccessFlagBits2::eColorAttachmentRead);
            attachment_feedback_loop = true;
        } else {
            needs_barrier |= runtime.Transit(image, vk::ImageLayout::eColorAttachmentOptimal,
                                             vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                             vk::AccessFlagBits2::eColorAttachmentWrite |
                                                 vk::AccessFlagBits2::eColorAttachmentRead,
                                             desc.view_info.range);
        }

        state.width = std::min<u32>(state.width, std::max(image->info.size.width >> mip, 1u));
        state.height = std::min<u32>(state.height, std::max(image->info.size.height >> mip, 1u));
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        const auto clear_value =
            is_clear ? LiverpoolToVK::ColorBufferClearValue(col_buf) : vk::ClearValue{};
        auto& attachment = state.color_attachments[cb];
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image->backing->state.layout;
        attachment.clear_value = clear_value.color.uint32;
        attachment.is_clear = is_clear;

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.image_view = target.view;
            attachment.image_layout = target.layout;
        }
        image->usage.render_target = 1u;
        if (cb == 0 && upscaler->Enabled()) {
            color_redirected = upscaler->RedirectColor(image_id, desc.view_info, redirect);
            if (color_redirected) {
                guest_extent = {image->info.size.width, image->info.size.height};
                original_color = {attachment.image_view, attachment.image_layout};
                attachment.image_view = redirect.view;
                attachment.image_layout = redirect.layout;
            }
        }
    }
    for (u32 cb = state.num_color_attachments; cb < state.color_attachments.size(); ++cb) {
        state.color_attachments[cb] = {};
    }

    if (auto image_id = db_desc.first; image_id) {
        auto& desc = db_desc.second;
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& image_view = texture_cache.FindDepthTarget(image_id, desc);
        auto& image = texture_cache.GetImage(image_id);

        const auto slice = image_view.info.range.base.layer;
        const bool is_depth_clear =
            (regs.depth_render_control.depth_clear_enable && regs.depth_control.depth_enable &&
             regs.depth_control.depth_write_enable) ||
            texture_cache.IsMetaCleared(htile_address, slice);
        const bool is_stencil_clear = regs.depth_render_control.stencil_clear_enable;
        texture_cache.TouchMeta(htile_address, slice, false);
        ASSERT(desc.view_info.range.extent.levels == 1 && !image.binding.needs_rebind);

        const bool has_stencil = image.info.props.has_stencil;
        // Stencil writes can be enabled while depth writes are off.
        const bool stencil_write =
            has_stencil && regs.depth_control.stencil_enable && !desc.view_info.is_storage;
        auto new_layout = desc.view_info.is_storage
                                    ? has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                  : vk::ImageLayout::eDepthAttachmentOptimal
                                : stencil_write
                                    ? vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal
                                // BB_FEWER_BARRIERS: the layout textures sample depth in, also without stencil,
                                // so a read-only depth target that is also sampled stops flipping between two
                                // read-only layouts (a barrier each time).
                                : has_stencil || VideoCore::FewerBarriers()
                                    ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                    : vk::ImageLayout::eDepthReadOnlyOptimal;
        // BB_FEWER_BARRIERS: a pass that clears depth or stencil writes them whatever the draw's write enables
        //: it gets a writable layout and write access.
        const bool clears = (is_depth_clear && regs.depth_buffer.DepthValid()) ||
                            (is_stencil_clear && regs.depth_buffer.StencilValid());
        if (VideoCore::FewerBarriers() && clears &&
            (new_layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
             new_layout == vk::ImageLayout::eDepthReadOnlyOptimal ||
             new_layout == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal)) {
            new_layout = has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                     : vk::ImageLayout::eDepthAttachmentOptimal;
        }
        // BB_FEWER_BARRIERS: a read-only depth target only reads (its store op is NONE, vk_scheduler.cpp
        // BeginRendering), so sampling it next needs no barrier.
        const bool depth_read_only = VideoCore::FewerBarriers() &&
                                     (new_layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
                                      new_layout == vk::ImageLayout::eDepthReadOnlyOptimal);
        if (!reduced) needs_barrier |= runtime.Transit(&image, new_layout,
                                         vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                             vk::PipelineStageFlagBits2::eLateFragmentTests,
                                         depth_read_only ? vk::AccessFlagBits2::eDepthStencilAttachmentRead
                                                         : vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                                               vk::AccessFlagBits2::eDepthStencilAttachmentRead,
                                         desc.view_info.range);

        state.width = std::min<u32>(state.width, image.info.size.width);
        state.height = std::min<u32>(state.height, image.info.size.height);
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        auto& attachment = state.depth_stencil_attachment;
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image.backing->state.layout;
        attachment.clear_value = {};
        attachment.is_clear = 0;

        if (regs.depth_buffer.DepthValid()) {
            attachment.clear_value[0] = is_depth_clear ? std::bit_cast<u32>(regs.depth_clear) : 0u;
            attachment.has_depth = true;
            attachment.depth_clear = is_depth_clear;
        }
        if (regs.depth_buffer.StencilValid()) {
            attachment.clear_value[1] = is_stencil_clear ? regs.stencil_clear : 0u;
            attachment.has_stencil = true;
            attachment.stencil_clear = is_stencil_clear;
        }

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.image_view = target.view;
            attachment.image_layout = target.layout;
        }
        image.usage.depth_target = true;
        if (upscaler->Enabled()) {
            VulkanUpscalerTarget depth_redirect;
            depth_redirected = upscaler->RedirectDepth(image_id, depth_redirect);
            if (depth_redirected) {
                guest_extent = {image.info.size.width, image.info.size.height};
                attachment.image_view = depth_redirect.view;
                attachment.image_layout = depth_redirect.layout;
                redirect = depth_redirect;
            }
        }
    } else {
        state.depth_stencil_attachment = {};
    }

    // bbport: a pass drawn into the upscaler's output-size images (UI, display pass): every
    // attachment must be redirected, viewports and scissors are scaled.
    target_scale = {1.0f, 1.0f};
    if (color_redirected || depth_redirected) {
        u32 color_targets = 0;
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            color_targets += state.color_attachments[cb].image_view ? 1 : 0;
        }
        const bool has_depth = bool(db_desc.first);
        if ((color_targets > 0 && !color_redirected) || (has_depth && !depth_redirected) ||
            color_targets > 1) {
            static u32 warned = 0;
            if (warned < 8) {
                ++warned;
                const auto describe = [&](VideoCore::ImageId id) {
                    if (!id) {
                        return std::string{"-"};
                    }
                    const auto& info = texture_cache.GetImage(id).info;
                    return fmt::format("{:#x} {}x{} {}", info.guest_address, info.size.width,
                                       info.size.height, vk::to_string(info.pixel_format));
                };
                std::printf("Upscaler: pass not redirected (color %s: %s, depth %s: %s, %u "
                            "targets)\n",
                            color_redirected ? "yes" : "no", describe(cb_descs[0].first).c_str(),
                            depth_redirected ? "yes" : "no", describe(db_desc.first).c_str(),
                            state.num_color_attachments);
            }
            if (color_redirected) {
                state.color_attachments[0].image_view = original_color.first;
                state.color_attachments[0].image_layout = original_color.second;
            }
            if (depth_redirected) {
                auto& depth_image = texture_cache.GetImage(db_desc.first);
                state.depth_stencil_attachment.image_view =
                    *texture_cache.FindDepthTarget(db_desc.first, db_desc.second).image_view;
                state.depth_stencil_attachment.image_layout = depth_image.backing->state.layout;
            }
        } else {
            state.width = redirect.width;
            state.height = redirect.height;
            // The UI movie viewport is now 1920x1080 even when the scene is 960x540.
            // A native viewport (or native window-space UI vertices) must not be doubled
            // again. The final display copy still uses the guest render-size coordinates.
            const auto& viewport = regs.viewports[0];
            const bool native_coordinates = redirect.native_ui &&
                (UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2) ||
                 (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
                  !regs.viewport_control.yscale_enable));
            target_scale = UiComposition::Scale(guest_extent.first, guest_extent.second,
                                                redirect.width, redirect.height,
                                                native_coordinates);
        }
    }

    if (state.num_layers == std::numeric_limits<u16>::max()) {
        state.num_layers = 1;
    }

    if (reduced) {
        // Half-resolution passes keep the scene's factor (proxy / native = scene / 1920).
        const auto size = scene_targets->Size();
        const auto proxy = pass_size.value_or(size);
        state.width = proxy.width;
        state.height = proxy.height;
        target_scale = {float(size.width) / 1920.0f, float(size.height) / 1080.0f};
    }
    if (FrameCapture::Active()) {
        std::array<const VideoCore::ImageInfo*, AmdGpu::NUM_COLOR_BUFFERS> colors{};
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            if (cb_descs[cb].first) {
                colors[cb] = &texture_cache.GetImage(cb_descs[cb].first).info;
            }
        }
        const auto* depth =
            db_desc.first ? &texture_cache.GetImage(db_desc.first).info : nullptr;
        FrameCapture::BeginPass(colors.data(), state.num_color_attachments, depth);
    }
    // bbport: object motion vector attachment of G-buffer pipelines.
    if (key.motion_vectors) {
        object_motion->Attach(state, state.width, state.height);
    }
    return state;
}

void Rasterizer::Resolve() {
    const auto& mrt0_hint = CbExtent(0);
    const auto& mrt1_hint = CbExtent(1);
    VideoCore::TextureCache::ImageDesc mrt0_desc{Regs().color_buffers[0], mrt0_hint};
    VideoCore::TextureCache::ImageDesc mrt1_desc{Regs().color_buffers[1], mrt1_hint};
    auto& mrt0_image = texture_cache.GetImage(texture_cache.FindImage(mrt0_desc, true));
    auto& mrt1_image = texture_cache.GetImage(texture_cache.FindImage(mrt1_desc, true));

    ScopeMarkerBegin(fmt::format("Resolve:MRT0={:#x}:MRT1={:#x}",
                                 Regs().color_buffers[0].Address(),
                                 Regs().color_buffers[1].Address()));
    runtime.ResolveImage(&mrt0_image, &mrt1_image, mrt0_desc.view_info.range,
                         mrt1_desc.view_info.range);
    ScopeMarkerEnd();
}

void Rasterizer::DepthStencilCopy(bool is_depth, bool is_stencil) {
    auto& regs = Regs();

    auto read_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), false);
    auto write_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), true);

    auto& read_image = texture_cache.GetImage(texture_cache.FindImage(read_desc));
    auto& write_image = texture_cache.GetImage(texture_cache.FindImage(write_desc));

    VideoCore::SubresourceRange sub_range;
    sub_range.base.layer = Regs().depth_view.slice_start;
    sub_range.extent.layers = Regs().depth_view.NumSlices() - sub_range.base.layer;

    ScopeMarkerBegin(fmt::format(
        "DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}", regs.depth_buffer.DepthAddress(),
        regs.depth_buffer.StencilAddress(), regs.depth_buffer.DepthWriteAddress(),
        regs.depth_buffer.StencilWriteAddress()));

    // bbport: BB_DEPTH_COPY_ASPECTS (default on, =0 off): only the planes the guest copies (force_z / force_stencil
    // dirty+valid) instead of both planes of a D32S8 image. A correctness change: this path never ran in a race
    //, so it is unmeasured; the ~1 ms once blamed on it was the depth->R32F form copy.
    static const bool aspects_only = [] {
        const char* env = std::getenv("BB_DEPTH_COPY_ASPECTS");
        return !env || env[0] != '0';
    }();
    vk::ImageAspectFlags aspects = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
    if (aspects_only) {
        aspects = (is_depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlags{}) |
                  (is_stencil ? vk::ImageAspectFlagBits::eStencil : vk::ImageAspectFlags{});
    }
    if (BbStats::enabled) {
        static std::mutex logged_mutex;
        static std::unordered_set<VAddr> logged;
        std::scoped_lock lk{logged_mutex};
        if (logged.size() < 16 && logged.insert(regs.depth_buffer.DepthWriteAddress()).second) {
            std::printf("Depth-stencil copy %#llx -> %#llx %ux%u %s, depth %d stencil %d, layers %u+%u\n",
                        static_cast<unsigned long long>(regs.depth_buffer.DepthAddress()),
                        static_cast<unsigned long long>(regs.depth_buffer.DepthWriteAddress()),
                        write_image.info.size.width, write_image.info.size.height,
                        vk::to_string(write_image.info.pixel_format).c_str(), int(is_depth), int(is_stencil),
                        sub_range.base.layer, sub_range.extent.layers);
        }
    }
    runtime.CopyDepthStencil(&read_image, &write_image, aspects, sub_range);

    ScopeMarkerEnd();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    DrainDrawPipe(); // stage B must be idle before this thread records (the queued stores included)
    buffer_cache.ApplyQueuedStores(); // bbport: guest stores emulated before this work
    ASSERT_MSG(address % 4 == 0 && num_bytes % 4 == 0,
               "FillBuffer address and size must be a multiple of 4 bytes");
    if (!is_gds) {
        if (texture_cache.ClearMeta(address)) {
            begin_memo.valid = false; // as in IsComputeMetaClear (the draw pipe is drained above)
        }
        if (!buffer_cache.IsRegionGpuModified(address, num_bytes)) {
            u32* buffer = std::bit_cast<u32*>(address);
            std::fill(buffer, buffer + (num_bytes / sizeof(u32)), value);
            return;
        }
    }
    const auto [buffer, offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (is_gds) {
            return {buffer_cache.GetGdsBuffer(), address};
        }
        if constexpr (BB_DIAGNOSTICS) BbTrace::writer_tag.store(0xF111000000000000ull | num_bytes, std::memory_order_relaxed);
        return buffer_cache.ObtainBuffer(address, num_bytes, true);
    }();
    runtime.FillBuffer(buffer, offset, num_bytes, value);
    buffer_cache.NoteBindingsRecorded(); // the fill that wrote the stamped window is recorded
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    DrainDrawPipe(); // stage B must be idle before this thread records (the queued stores included)
    buffer_cache.ApplyQueuedStores(); // bbport: guest stores emulated before this work
    if (!dst_gds && !buffer_cache.IsRegionGpuModified(dst, num_bytes)) {
        if (!src_gds && !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
            !texture_cache.FindImageFromRange(src, num_bytes)) {
            // Both buffers were not transferred to GPU yet. Can safely copy in host memory.
            std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
            return;
        }
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    const auto [src_buffer, src_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (src_gds) {
            return {gds_buffer, src};
        }
        return buffer_cache.ObtainBuffer(src, num_bytes, false, true);
    }();
    const auto [dst_buffer, dst_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (dst_gds) {
            return {gds_buffer, dst};
        }
        if constexpr (BB_DIAGNOSTICS) BbTrace::writer_tag.store(0xC0B7000000000000ull | (src & 0xffffffffffull), std::memory_order_relaxed);
        return buffer_cache.ObtainBuffer(dst, num_bytes, true, true);
    }();
    const vk::BufferCopy copy = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = num_bytes,
    };
    runtime.CopyBuffer(src_buffer, dst_buffer, std::span{&copy, 1});
    buffer_cache.NoteBindingsRecorded(); // the copy that wrote the stamped window is recorded
}

u32 Rasterizer::ReadDataFromGds(u32 gds_offset) {
    DrainDrawPipe();
    auto* gds_buf = buffer_cache.GetGdsBuffer();
    u32 value;
    std::memcpy(&value, gds_buf->mapped_data.data() + gds_offset, sizeof(u32));
    return value;
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.InvalidateMemory(addr, size, assume_locks);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

bool Rasterizer::OnWriteFault(VAddr addr, bool assume_locks) {
    DrainDrawPipe();
    if (!InvalidateMemory(addr, 8, assume_locks)) {
        return false;
    }
    buffer_cache.ExtendWriteFault(addr);
    return true;
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    buffer_cache.ReadMemory(addr, size, false, assume_locks);
    return true;
}

bool Rasterizer::IsRangeGpuWritten(VAddr addr, u64 size) {
    if (!IsMapped(addr, size)) {
        return true;
    }
    return buffer_cache.IsRangeGpuWritten(addr, size); // lock-free (gpu_byte_map.h)
}

bool Rasterizer::StoreUntracked(VAddr addr, const void* data, u32 size) {
    if (!IsMapped(addr, size) || !buffer_cache.CanQueueUntrackedStore(addr, size)) {
        return false;
    }
    // As for a write fault: images over the range learn of the write before it happens (their hash reads the
    // backing view: the page is still protected).
    texture_cache.InvalidateMemory(addr, size);
    return buffer_cache.QueueUntrackedStore(addr, data, size);
}

bool Rasterizer::IsPageGpuModified(VAddr addr) {
    const VAddr page = Common::AlignDown(addr, 4096);
    return IsMapped(page, 4096) && buffer_cache.IsRegionGpuModified(page, 4096);
}

void Rasterizer::ProcessDownloadImages() {
    DrainDrawPipe();
    texture_cache.ProcessDownloadImages();
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0) {
        // There is no memory, so not mapped.
        return false;
    }
    if (static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        // Memory range wrapped the address space, cannot be mapped.
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);

    // bbport: each thread checks its own copy of the set, taken again after a map or unmap: the
    // shared lock (a mutex and a condition variable per call) showed in the CPU profile. BB_MAPPED_COPIES=0 locks.
    static const bool copies = [] {
        const char* env = std::getenv("BB_MAPPED_COPIES");
        return !(env && env[0] == '0');
    }();
    if (!copies || BbToggle::Disabled(BbToggle::MappedRangeCopies)) {
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        return boost::icl::contains(mapped_ranges, range);
    }
    thread_local std::vector<std::pair<VAddr, VAddr>> flat_ranges;
    thread_local VAddr last_lo = 0, last_hi = 0;
    thread_local u64 generation = ~u64{0};
    const u64 cur_gen = mapped_ranges_generation.load(std::memory_order_acquire);
    if (cur_gen != generation) [[unlikely]] {
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        flat_ranges.clear();
        for (const auto& iv : mapped_ranges) {
            flat_ranges.emplace_back(iv.lower(), iv.upper());
        }
        last_lo = last_hi = 0;
        generation = mapped_ranges_generation.load(std::memory_order_relaxed);
    }
    const VAddr end = addr + size;
    if (last_lo <= addr && end <= last_hi) [[likely]] {
        return true;
    }
    for (const auto& [lo, hi] : flat_ranges) {
        if (addr < lo) {
            return false;
        }
        if (end <= hi) {
            last_lo = lo;
            last_hi = hi;
            return true;
        }
    }
    return false;
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        mapped_ranges_generation.fetch_add(1, std::memory_order_release);
    }
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    page_manager.OnGpuMap(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    DrainDrawPipe();
    buffer_cache.InvalidateMemory(addr, size);
    texture_cache.UnmapMemory(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        mapped_ranges_generation.fetch_add(1, std::memory_order_release);
    }
}

void Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline, const bool is_indexed) const {
    static const bool memo_on = [] {
        const char* env = std::getenv("BB_DYN_MEMO");
        return !(env && env[0] == '0');
    }();
    auto& m = dyn_memo;
    const u32* reg_words = Regs().reg_array.data();
    const auto& write_masks = pipeline->GetGraphicsKey().write_masks;
    bool same = memo_on && m.valid && m.is_indexed == is_indexed &&
                m.feedback_loop == attachment_feedback_loop && m.jitter == draw_jitter &&
                m.scale == target_scale;
    if (same) {
        // Fixed-size SSE compares (a memcmp call per range costs more than the work it saves).
        const u32* c = m.words.data();
        same = Common::BytesEqual<20 * 4>(reg_words + 0xA000, c) &&
               Common::BytesEqual<52 * 4>(reg_words + 0xA080, c + 20) &&
               Common::BytesEqual<108 * 4>(reg_words + 0xA103, c + 72) &&
               Common::BytesEqual<7 * 4>(reg_words + 0xA200, c + 180) && reg_words[0xA282] == c[187] &&
               reg_words[0xA292] == c[188] && reg_words[0xA2A5] == c[189] &&
               Common::BytesEqual<5 * 4>(reg_words + 0xA2DF, c + 190) && reg_words[0xC242] == c[195];
    }
    if (same) {
        // The only pipeline-dependent dynamic state is color write masks; update just that if needed.
        if (m.write_masks != write_masks) {
            scheduler.GetDynamicState().SetColorWriteMasks(write_masks);
            m.write_masks = write_masks;
        }
        ++dyn_memo_hits;
    } else {
        ++dyn_memo_misses;
        UpdateViewportScissorState();
        UpdateDepthStencilState();
        UpdatePrimitiveState(is_indexed);
        UpdateRasterizationState();
        UpdateColorBlendingState(pipeline);
        if (memo_on) {
            u32* cached = m.words.data();
            for (const auto& [first, count] : DynMemo::Ranges) {
                std::memcpy(cached, reg_words + first, count * sizeof(u32));
                cached += count;
            }
            m.write_masks = write_masks;
            m.is_indexed = is_indexed;
            m.feedback_loop = attachment_feedback_loop;
            m.jitter = draw_jitter;
            m.scale = target_scale;
            m.valid = true;
        }
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.CommitWith(instance.IsDepthBoundsSupported(),
                             instance.IsDynamicColorWriteMaskSupported(),
                             instance.IsAttachmentFeedbackLoopLayoutSupported(),
                             [&](auto&& command) { scheduler.Record(std::move(command)); });

    const u8 num_samples = pipeline->GetGraphicsKey().num_samples;
    if (num_samples > 1) [[unlikely]] {
        const auto vk_samples = LiverpoolToVK::NumSamples(
            num_samples, instance.GetColorSampleCounts() & instance.GetDepthSampleCounts());
        if (instance.IsSampleLocationsSupported(vk_samples)) {
            static_assert(offsetof(AmdGpu::Regs, aa_sample_locs_pixel) == 0xA2FE * sizeof(u32));
            const auto& regs = Regs();
            const u32 word0 = regs.aa_sample_locs_pixel[0];
            const u32 word1 = regs.aa_sample_locs_pixel[1];
            const u32 count = u32(vk_samples);
            if (dynamic_state.sample_locs_dirty || dynamic_state.sample_locs_samples != count ||
                dynamic_state.sample_locs_word0 != word0 ||
                dynamic_state.sample_locs_word1 != word1) {
                dynamic_state.sample_locs_dirty = false;
                dynamic_state.sample_locs_samples = count;
                dynamic_state.sample_locs_word0 = word0;
                dynamic_state.sample_locs_word1 = word1;
                std::array<vk::SampleLocationEXT, 8> locs{};
                const u32 n = std::min(count, 8u);
                if (word0 == 0 && word1 == 0 && count == 4) {
                    locs[0] = {0.25f, 0.25f};
                    locs[1] = {0.75f, 0.25f};
                    locs[2] = {0.25f, 0.75f};
                    locs[3] = {0.75f, 0.75f};
                } else {
                    const auto decode_loc = [](u32 w, u32 idx) -> vk::SampleLocationEXT {
                        const u8 b = u8((w >> (idx * 8u)) & 0xFFu);
                        const s32 sx = s32(s8(b << 4)) >> 4;
                        const s32 sy = s32(s8(b)) >> 4;
                        return {float(sx + 8) / 16.0f, float(sy + 8) / 16.0f};
                    };
                    for (u32 i = 0; i < n; ++i) {
                        locs[i] = decode_loc(i < 4 ? word0 : word1, i & 3u);
                    }
                }
                scheduler.Record([vk_samples, locs, n](vk::CommandBuffer cmdbuf) {
                    const vk::SampleLocationsInfoEXT info = {
                        .sampleLocationsPerPixel = vk_samples,
                        .sampleLocationGridSize = {1, 1},
                        .sampleLocationsCount = n,
                        .pSampleLocations = locs.data(),
                    };
                    cmdbuf.setSampleLocationsEXT(info);
                });
            }
        }
    }
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = Regs();

    const auto combined_scissor_value_tl = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::max({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const auto combined_scissor_value_br = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::min({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const bool enable_offset = !regs.window_scissor.window_offset_disable;

    AmdGpu::Scissor scsr{};
    scsr.top_left_x = combined_scissor_value_tl(
        regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
        s16(regs.generic_scissor.top_left_x),
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.top_left_y = combined_scissor_value_tl(
        regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
        s16(regs.generic_scissor.top_left_y),
        enable_offset ? regs.window_offset.window_y_offset : 0);
    scsr.bottom_right_x = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
        regs.generic_scissor.bottom_right_x,
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.bottom_right_y = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
        regs.generic_scissor.bottom_right_y,
        enable_offset ? regs.window_offset.window_y_offset : 0);

    boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS> scissors;

    if (regs.polygon_control.enable_window_offset &&
        (regs.window_offset.window_x_offset != 0 || regs.window_offset.window_y_offset != 0)) {
        LOG_ERROR(Render_Vulkan,
                  "PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE support is not yet implemented.");
    }

    const auto& vp_ctl = regs.viewport_control;
    for (u32 i = 0; i < AmdGpu::NUM_VIEWPORTS; i++) {
        const auto& vp = regs.viewports[i];
        const auto& vp_d = regs.viewport_depths[i];
        if (vp.xscale == 0) {
            continue;
        }

        const auto zoffset = vp_ctl.zoffset_enable ? vp.zoffset : 0.f;
        const auto zscale = vp_ctl.zscale_enable ? vp.zscale : 1.f;

        vk::Viewport viewport{};

        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_pipeline_graphics.c#L688-689
        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_cmd_buffer.c#L3103-3109
        // When the clip space is ranged [-1...1], the zoffset is centered.
        // By reversing the above viewport calculations, we get the following:
        if (regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW) {
            viewport.minDepth = zoffset - zscale;
            viewport.maxDepth = zoffset + zscale;
        } else {
            viewport.minDepth = zoffset;
            viewport.maxDepth = zoffset + zscale;
        }

        if (!instance.IsDepthRangeUnrestrictedSupported()) {
            // Unrestricted depth range not supported by device. Restrict to valid range.
            viewport.minDepth = std::max(viewport.minDepth, 0.f);
            viewport.maxDepth = std::min(viewport.maxDepth, 1.f);
        }

        if (regs.IsClipDisabled()) {
            // In case if clipping is disabled we patch the shader to convert vertex position
            // from screen space coordinates to NDC by defining a render space as full hardware
            // window range [0..16383, 0..16383] and setting the viewport to its size.
            viewport.x = 0.f;
            viewport.y = 0.f;
            viewport.width = float(std::min<u32>(instance.GetMaxViewportWidth(), 16_KB));
            viewport.height = float(std::min<u32>(instance.GetMaxViewportHeight(), 16_KB));
        } else {
            const auto xoffset = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
            const auto xscale = vp_ctl.xscale_enable ? vp.xscale : 1.f;
            const auto yoffset = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
            const auto yscale = vp_ctl.yscale_enable ? vp.yscale : 1.f;

            // bbport: sub-pixel jitter of scene geometry for the temporal upscaler; the same
            // shift as jittering the projection.
            viewport.x = (xoffset - xscale) * target_scale[0] + draw_jitter[0];
            viewport.y = (yoffset - yscale) * target_scale[1] + draw_jitter[1];
            viewport.width = xscale * 2.0f * target_scale[0];
            viewport.height = yscale * 2.0f * target_scale[1];
        }

        viewports.push_back(viewport);

        auto vp_scsr = scsr;
        if (regs.mode_control.vport_scissor_enable) {
            vp_scsr.top_left_x =
                std::max(vp_scsr.top_left_x, s16(regs.viewport_scissors[i].top_left_x));
            vp_scsr.top_left_y =
                std::max(vp_scsr.top_left_y, s16(regs.viewport_scissors[i].top_left_y));
            vp_scsr.bottom_right_x = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_x),
                                              regs.viewport_scissors[i].bottom_right_x);
            vp_scsr.bottom_right_y = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_y),
                                              regs.viewport_scissors[i].bottom_right_y);
        }
        if (target_scale[0] != 1.0f || target_scale[1] != 1.0f) {
            const auto scale = [](s32 v, float f) { return s32(std::lround(float(v) * f)); };
            const s32 x0 = scale(vp_scsr.top_left_x, target_scale[0]);
            const s32 y0 = scale(vp_scsr.top_left_y, target_scale[1]);
            const s32 x1 = scale(vp_scsr.top_left_x + s32(vp_scsr.GetWidth()), target_scale[0]);
            const s32 y1 = scale(vp_scsr.top_left_y + s32(vp_scsr.GetHeight()), target_scale[1]);
            scissors.push_back({
                .offset = {x0, y0},
                .extent = {u32(std::max(x1 - x0, 0)), u32(std::max(y1 - y0, 0))},
            });
        } else {
            scissors.push_back({
                .offset = {vp_scsr.top_left_x, vp_scsr.top_left_y},
                .extent = {vp_scsr.GetWidth(), vp_scsr.GetHeight()},
            });
        }
    }

    if (viewports.empty()) {
        // Vulkan requires providing at least one viewport.
        constexpr vk::Viewport empty_viewport = {
            .x = -1.0f,
            .y = -1.0f,
            .width = 1.0f,
            .height = 1.0f,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        constexpr vk::Rect2D empty_scissor = {
            .offset = {0, 0},
            .extent = {1, 1},
        };
        viewports.push_back(empty_viewport);
        scissors.push_back(empty_scissor);
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto depth_test_enabled =
        regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    dynamic_state.SetDepthTestEnabled(depth_test_enabled);
    if (depth_test_enabled) {
        dynamic_state.SetDepthWriteEnabled(regs.depth_control.depth_write_enable &&
                                           !regs.depth_render_control.depth_clear_enable);
        dynamic_state.SetDepthCompareOp(LiverpoolToVK::CompareOp(regs.depth_control.depth_func));
    }

    const auto depth_bounds_test_enabled = regs.depth_control.depth_bounds_enable;
    dynamic_state.SetDepthBoundsTestEnabled(depth_bounds_test_enabled);
    if (depth_bounds_test_enabled) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }

    const auto depth_bias_enabled = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias_enabled);
    if (depth_bias_enabled) {
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        dynamic_state.SetDepthBias(
            front ? regs.poly_offset.front_offset : regs.poly_offset.back_offset,
            regs.poly_offset.depth_bias,
            (front ? regs.poly_offset.front_scale : regs.poly_offset.back_scale) / 16.f);
    }

    const auto stencil_test_enabled =
        regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    dynamic_state.SetStencilTestEnabled(stencil_test_enabled);
    if (stencil_test_enabled) {
        const StencilOps front_ops{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_front),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_front),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_front),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_ref_func),
        };
        const StencilOps back_ops = regs.depth_control.backface_enable ? StencilOps{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_back),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_back),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_back),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_bf_func),
        } : front_ops;
        dynamic_state.SetStencilOps(front_ops, back_ops);

        const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
        const auto front = regs.stencil_ref_front;
        const auto back =
            regs.depth_control.backface_enable ? regs.stencil_ref_back : regs.stencil_ref_front;
        // GCN REPLACE_OP writes DB_STENCILREFMASK.STENCILOPVAL, so a face whose stencil ops
        // include ReplaceOp takes its Vulkan reference from op_val.
        const auto& sc = regs.stencil_control;
        const auto uses_op_val = [](AmdGpu::StencilFunc fail, AmdGpu::StencilFunc zpass,
                                    AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const bool front_op =
            uses_op_val(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
        const bool back_op =
            regs.depth_control.backface_enable
                ? uses_op_val(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                : front_op;
        const auto ref_conflict = [](AmdGpu::CompareFunc func, const AmdGpu::StencilRefMask& ref) {
            return func != AmdGpu::CompareFunc::Always && func != AmdGpu::CompareFunc::Never &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        if ((front_op && ref_conflict(regs.depth_control.stencil_ref_func, front)) ||
            (back_op && regs.depth_control.backface_enable &&
             ref_conflict(regs.depth_control.stencil_bf_func, back))) {
            LOG_WARNING(Render_Vulkan, "Stencil test requires test_val while ReplaceOp requires "
                                       "op_val; the stencil test will use op_val");
        }
        dynamic_state.SetStencilReferences(front_op ? front.stencil_op_val : front.stencil_test_val,
                                           back_op ? back.stencil_op_val : back.stencil_test_val);
        dynamic_state.SetStencilWriteMasks(!stencil_clear ? front.stencil_write_mask : 0U,
                                           !stencil_clear ? back.stencil_write_mask : 0U);
        dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
    }
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto is_list_topology = [](const AmdGpu::PrimitiveType type) {
        const auto topology = LiverpoolToVK::PrimitiveType(type);
        return topology == vk::PrimitiveTopology::ePointList ||
               topology == vk::PrimitiveTopology::eLineList ||
               topology == vk::PrimitiveTopology::eTriangleList ||
               topology == vk::PrimitiveTopology::eLineListWithAdjacency ||
               topology == vk::PrimitiveTopology::eTriangleListWithAdjacency;
    };
    const auto is_patch_list_topology = [](const AmdGpu::PrimitiveType type) {
        // Quad and rect lists are emulated using tessellation.
        return type == AmdGpu::PrimitiveType::PatchPrimitive ||
               type == AmdGpu::PrimitiveType::QuadList || type == AmdGpu::PrimitiveType::RectList;
    };

    const auto prim_restart =
        (regs.enable_primitive_restart & 1) != 0 &&
        (instance.IsListRestartSupported() || !is_list_topology(regs.primitive_type)) &&
        (instance.IsPatchListRestartSupported() || !is_patch_list_topology(regs.primitive_type));
    ASSERT_MSG(!is_indexed || !prim_restart || regs.primitive_restart_index == 0xFFFF ||
                   regs.primitive_restart_index == 0xFFFFFFFF,
               "Primitive restart index other than -1 is not supported yet");

    const auto cull_mode = LiverpoolToVK::IsPrimitiveCulled(regs.primitive_type)
                               ? LiverpoolToVK::CullMode(regs.polygon_control.CullingMode())
                               : vk::CullModeFlagBits::eNone;
    const auto front_face = LiverpoolToVK::FrontFace(regs.polygon_control.front_face);

    dynamic_state.SetPrimitiveRestartEnabled(prim_restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(cull_mode);
    dynamic_state.SetFrontFace(front_face);
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
}

void Rasterizer::UpdateColorBlendingState(const GraphicsPipeline* pipeline) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(regs.blend_constants);
    dynamic_state.SetColorWriteMasks(pipeline->GetGraphicsKey().write_masks);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(attachment_feedback_loop);
}

void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    DrainDrawPipe();
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    DrainDrawPipe();
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.endDebugUtilsLabelEXT();
}

void Rasterizer::ScopedMarkerInsert(const std::string_view& str, bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    DrainDrawPipe();
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    DrainDrawPipe();
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
        .color = std::array<f32, 4>(
            {(f32)((color >> 16) & 0xff) / 255.0f, (f32)((color >> 8) & 0xff) / 255.0f,
             (f32)(color & 0xff) / 255.0f, (f32)((color >> 24) & 0xff) / 255.0f})});
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}

#if defined(__linux__) || defined(_WIN32)
u32 Rasterizer::GetGpuCommandProcessorThreadId() {
    return liverpool->GetGpuCommandProcessorThreadId();
}
#endif

} // namespace Vulkan

namespace Vulkan {

void Rasterizer::MarkPass(const GraphicsPipeline* pipeline, const RenderState& state) {
    auto* profiler = GpuProfiler::Get();
    if (!profiler || !scheduler.WillBeginRendering(state)) {
        return;
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    std::array<u64, AmdGpu::NUM_COLOR_BUFFERS + 6> parts{};
    parts[0] = state.width | u64(state.height) << 32;
    parts[1] = vs.pgm_hash;
    parts[2] = ps ? ps->pgm_hash : 0;
    parts[3] = db_desc.first ? u64(texture_cache.GetImage(db_desc.first).info.pixel_format) : 0;
    for (u32 cb = 0; cb < state.num_color_attachments && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        parts[4 + cb] = cb_descs[cb].first
                            ? u64(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format) + 1
                            : 0;
    }
    const u64 key = XXH3_64bits(parts.data(), sizeof(parts));
    profiler->Mark(key, [&] {
        std::string targets;
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            targets += cb_descs[cb].first
                           ? vk::to_string(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format)
                           : std::string{"-"};
            targets += ' ';
        }
        return fmt::format("pass {}x{} [{}] depth {} vs {:016x} ps {:016x}", state.width,
                           state.height, targets,
                           db_desc.first ? vk::to_string(
                                               texture_cache.GetImage(db_desc.first).info.pixel_format)
                                         : std::string{"-"},
                           vs.pgm_hash, ps ? ps->pgm_hash : 0);
    });
}

void Rasterizer::NoteFrameStart() {
    dead_taa_output = {};
    dead_taa_hist_color = {};
    dead_taa_hist_depth = {};
    if (auto* profiler = GpuProfiler::Get()) {
        profiler->BeginFrame();
    }
    const u64 frame = BbStats::gpu_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    // BB_BUFFER_STATS=1: how many earlier frames the GPU has not finished when the GPU thread
    // starts a frame - the lag that decides whether guest memory can be read in place.
    static const bool stats = [] {
        const char* value = BB_DIAGNOSTIC_ENV("BB_BUFFER_STATS");
        return value && value[0] == '1';
    }();
    if (!stats) {
        return;
    }
    static std::array<u64, 16> frame_ticks{};
    static std::array<u64, 17> lag_histogram{};
    u32 lag = 0;
    for (u32 back = 1; back < frame_ticks.size() && back < frame; ++back) {
        const u64 tick = frame_ticks[(frame - back) % frame_ticks.size()];
        if (tick && !scheduler.IsFree(tick)) {
            lag = back;
        }
    }
    ++lag_histogram[lag];
    frame_ticks[frame % frame_ticks.size()] = scheduler.CurrentTick();
    if (frame % 600 == 0) {
        std::printf("GPU lag at frame start (frames not finished: count):");
        for (u32 i = 0; i < lag_histogram.size(); ++i) {
            if (lag_histogram[i]) {
                std::printf(" %u:%llu", i, static_cast<unsigned long long>(lag_histogram[i]));
            }
        }
        std::printf("\n");
        lag_histogram = {};
    }
}

} // namespace Vulkan
