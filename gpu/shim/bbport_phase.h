// bbport: per-step CPU cycle counts of the draw recording thread (stage B), for profiling builds (BB_NVTX) only:
// BB_B_PHASES=1 sums TSC cycles per step of each recorded draw and prints, once a second, each step's share of
// the thread's time and its cost per call. A TSC read costs ~25 cycles, so ~15 per draw cost the thread ~2%,
// unlike NVTX ranges (~0.8 us each under Nsight Systems). Stage B only: the counters are not shared.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "bbport_nvtx.h"

#if BB_NVTX
#include <x86intrin.h>
#ifdef _WIN32
extern "C" char __ImageBase; // the module base (lld/MSVC), for the "B tasks" offsets
#else
// ELF: the linker-defined start of this module's ELF header is its load address (same use as __ImageBase).
extern "C" char __ehdr_start __attribute__((visibility("hidden")));
#define __ImageBase __ehdr_start
#endif
#endif

namespace BbPhase {

enum Id : std::uint32_t {
    PacketTotal,   // RunDrawPacket, whole
    Unpack,        // packet registers and stage snapshots applied
    Task,          // ordered task packets (fences, WriteData, DMA)
    EopDownloads,  //   RunEventWriteEop: ProcessDownloadImages
    EopExact,      //   RunEventWriteEop: ExposureExactAtEop (exact readback labels)
    EopSignal,     //   RunEventWriteEop: the fence hand-off (SignalAfterHostCopies or the waits)
    SigFlush,      //     of which BbCopy::FlushBatch
    SigRecord,     //     of which recording the signal closure
    SigKick,       //     of which KickRecording(true): the chunk hand-off
    SigWake,       //       of which waking the recorder (it was sleeping)
    HcRecorder,    //     WaitHostCopies: waiting for the recorder's host copies (any caller on stage B)
    HcPool,        //     WaitHostCopies: waiting for the copy threads (BbCopy::WaitAsync)
    Special,       // FilterDraw packets
    Dispatch,      // DispatchRecord / DispatchIndirectRecord, whole
    CsPre,         //   DispatchRecord before binding (queued stores, pending ops, HLE check)
    CsBindTotal,   //   Rasterizer::BindResources for the dispatch, whole
    CsBindBuffers, //     of which BindBuffers      (the draw ids below, re-routed while dispatching)
    CsBindTextures,//     of which BindTextures
    CsTexSetCheck, //       of which the texture set memo
    CsTexResolve,  //       of which resolving on a memo miss
    CsTaaCheck,    //   barrier flush, dead-TAA and TAA detection
    CsPipelineBind,//   EndRendering, Pipeline::BindResources (descriptor push)
    CsEmit,        //   profiler mark, recent-dispatch log, the recorded bind + dispatch
    CsPost,        //   DriveAA hand-off, ResetBindings, KickRecording
    DrawTotal,     // DrawRecord, whole
    DrawPre,       // DrawRecord before the render state (queued stores, pending ops, display/frame logic)
    RenderState,   // PrepareRenderState
    BindTotal,     // Rasterizer::BindResources, whole
    BindBuffers,   //   of which BindBuffers
    BindTextures,  //   of which BindTextures
    TexSetCheck,   //     of which the texture set memo (BindTexturesFromSet)
    TsHash,        //       of which the T# hashes, the key and the content comparison
    TsValidate,    //       of which the per-image checks of a matching set
    TsEmit,        //       of which the image infos of a hit
    TexResolve,    //     of which resolving each texture on a memo miss
    TrFind,        //       of which the first pass: T# fetch, desc entry, FindImage (or its memo)
    TrView,        //       of which FindTexture (view lookup, refresh check)
    TrTransit,     //       of which the layout transitions (Transit / ContinueGeneralRun)
    Samplers,      //     of which BindSamplers (GetSampler per S#), hits and misses
    CsTrFind, CsTrView, CsTrTransit, CsSamplers, // the same four while dispatching
    ObCe, ObArena, ObSync, ObWritten, // BufferCache::ObtainBuffer: CE conflict check, arena + residency, SynchronizeMemory, GPU-write marks
    CsObCe, CsObArena, CsObSync, CsObWritten, // the same four while dispatching
    BeginRendering,
    VertexIndex,   // vertex/index buffers resolved and emitted, barriers flushed
    VxInputs,      //   of which the vertex input layout and V#s (GetVertexInputs / prepared copy)
    VxObtain,      //   of which the range merge and buffer cache lookups of the vertex streams
    VxBuffer,      //     of which ClampRangeSize + ObtainBuffer + IsBufferAccessed per merged range
    IdxResolve,    //   of which the index buffer lookup
    VxEmit,        //   of which recording the vertex input, vertex and index buffer binds
    VxBarrier,     //   of which FlushBarriers
    Motion,        // object motion (vehicle motion vectors)
    PipelineBind,  // Pipeline::BindResources (descriptor push)
    DynState,      // UpdateDynamicState
    PassBegin,     // MarkPass, Scheduler::BeginRendering
    DrawEmit,      // the draw command and its bookkeeping
    Kick,          // Scheduler::KickRecording
    Flush,         // FlushLongBatch (submissions)
    PacketPost,    // after the draw: snapshot reset, ring stamp
    // Stage A (the GPU command thread), printed as "A phases":
    AIdle,         // waiting for guest submissions or commands
    ASubmission,   // a queue's submission task resumed, whole (graphics, compute queues, CE)
    ACommands,     //   commands from other threads (ProcessCommands with work)
    APacket,       //   a type-3 DCB packet, whole
    ARegs,         //     ApplyGraphicsRegisterPacket
    ADrain,        //     DrainDrawPipe + WaitDeferredSignals before a packet that is not pipelined
    ADraw,         //     Rasterizer::Draw, whole
    ADrawFilter,   //       mirror skip, filters, queued memory writes
    ADrawPipeline, //       GetGraphicsPipeline (pipeline key and lookup)
    APostDraw,     //       PostDraw, whole (draws and dispatches)
    APdPrep,       //         dirty blocks, vertex V# reads, written ranges noted
    APdRing,       //         CollectRingBindings: constants copied into the ring
    APdPack,       //         the packet: registers, user data, ring bindings
    APdPost,       //         after the hand-off: copy batch flush, pending writes, stats
    ASubmitEnd,    //   end of a submission batch: OnSubmit, Flush, drain, deferred signals
    ACsPacket,     //   a compute queue (ACB) packet, whole
    APlKey,        //       pipeline lookup: the key from the registers before the stages (targets, blend, state)
    APlStages,     //       pipeline lookup: RefreshGraphicsStages, whole
    APlRuntime,    //         BuildRuntimeInfo per stage
    APlFlat,       //         program lookup and RefreshFlatBuf (resource table walk) per stage
    APlMemo,       //         specialization memo check and binding (or the full specialization)
    APlTail,       //       pipeline lookup: after the stages (key tail, last-key check, map)
    ARgCheck,      //          ring copies: per buffer, sharp, clamp and GPU-write checks
    ARgMemo,       //          ring copies: memo lookup (and the reuse when it hits)
    ARgCopy,       //          ring copies: Allocate and the copy from guest memory
    ARgFinish,     //          ring copies: memo store, host copy, flush, binding
    RIdle,         // VkRecorder: spinning or sleeping for a chunk
    RExecute,      // VkRecorder: executing a chunk's commands (each command's own time: "R cmds")
    Count
};

#if BB_NVTX

inline constexpr const char* kNames[Count] = {
    "packet (whole)", "  unpack", "  task packets", "    eop downloads", "    eop exact", "    eop signal",
    "      sig flush batch", "      sig record", "      sig kick", "        sig wake",
    "      hc recorder wait", "      hc pool wait",
    "  special", "  dispatch",
    "    cs pre", "    cs bind resources", "      cs bind buffers", "      cs bind textures", "        cs set memo",
    "        cs resolve on miss", "    cs taa check", "    cs pipeline bind", "    cs emit", "    cs post",
    "  draw (whole)",
    "    pre", "    render state", "    bind resources", "      bind buffers", "      bind textures", "        set memo",
    "          memo hash and key", "          memo validate", "          memo emit", "        resolve on miss",
    "          res find image", "          res view", "          res transit", "        samplers",
    "          cs res find image", "          cs res view", "          cs res transit", "        cs samplers",
    "   ob ce check", "   ob arena", "   ob sync", "   ob written marks",
    "   cs ob ce check", "   cs ob arena", "   cs ob sync", "   cs ob written marks",
    "    begin rendering", "    vertex/index", "      vx inputs", "      vx obtain", "        vx buffer lookups", "      idx resolve", "      vx emit",
    "      vx barriers", "    motion", "    pipeline bind", "    dynamic state",
    "    pass begin", "    draw emit", "    kick recording", "    flush batch", "  post",
    "a idle", "a submission (whole)", "  a commands", "  a dcb packet", "    a registers", "    a drain",
    "    a draw", "      a filters", "      a pipeline lookup", "      a post draw", "        a pd prep",
    "        a pd ring copies", "        a pd pack", "        a pd after", "  a submit end",
    "  a acb packet", "        a pl key", "        a pl stages", "          a pl runtime info",
    "          a pl program and flat buf", "          a pl spec memo", "        a pl tail",
    "          a ring check", "          a ring memo", "          a ring copy", "          a ring finish",
    "r idle", "r execute"};
static_assert(kNames[Count - 1] != nullptr);

inline bool Enabled() {
    static const bool on = std::getenv("BB_B_PHASES") != nullptr;
    return on;
}
inline thread_local bool counting = false; ///< set on a marked stage thread (MarkThread)
/// Set while a dispatch is recorded: the shared binding steps (BindResources and below) count as Cs* steps.
inline thread_local bool dispatching = false;
/// Plain event counts (no timing), printed per second as "B counts".
enum Event : std::uint32_t {
    EvVxDraws,       // ResolveVertexBuffers with at least one binding
    EvVxRanges,      // merged vertex ranges looked up
    EvVxSmall,       // of which <= 16 KiB (the stream-copy path unless GPU-modified)
    EvStream,        // ObtainBuffer stream copies (read-only, <= 16 KiB, not GPU-modified)
    EvStreamBytes,
    EvStream256,     // of which <= 256 bytes
    EvStream2K,      // of which 257..2048 bytes
    EvStreamClean,   // of which the tracker has the range clean (not CPU-modified since its last upload)
    EvUpCopies,      // small arena uploads (UploadCopies, < 1 MiB), per copy
    EvUpBytes,
    EvImgCopies,     // small image staging copies (ObtainBufferForImage)
    EvEops,          // end-of-pipe fences on the synchronous path
    EvEopRecWait,    // of which waited for the recorder's host copies
    // BB_STREAM_REUSE=1 (with BB_B_PHASES): stream copy bytes by content, keyed by address and size
    EvReDup,         //   same content already copied earlier in this frame
    EvReStatic,      //   same content as at its last copy in an earlier frame
    EvReChanged,     //   content differs from its last copy
    EvReNew,         //   address and size not copied before
    EvUpReDup, EvUpReStatic, EvUpReChanged, EvUpReNew, // the same for arena upload bytes, per 4 KiB piece
    EvTexMemo,       // BindTextures resolve: T# bindings served by the per-T# image memo
    EvTexFind,       //   and those that ran FindImage
    EvTexDescMiss,   //   CachedImageDescEntry built a new entry
    EvTcSwap, EvTcReg, EvTcUnreg, // texture cache: depth form swaps, image registrations, unregistrations (stage B)
    EvRingReuse, EvRingCopy, EvRingBytes,             // stage A: ring bindings reused, copied, bytes copied
    EvSpecRecentHit, EvSpecMiss,                      // stage A: BB_SPEC_RECENT hits, and misses after it
    EvCount
};
inline constexpr const char* kEventNames[EvCount] = {
    "vx draws", "vx ranges", "vx small ranges", "stream copies", "stream bytes", "stream <=256",
    "stream 257-2K", "stream clean", "upload copies", "upload bytes", "image copies", "eops", "eop recorder waits",
    "reuse dup-in-frame B", "reuse static B", "reuse changed B", "reuse new B",
    "upload dup-in-frame B", "upload static B", "upload changed B", "upload new B", "tex memo", "tex find", "tex desc new", "depth swaps", "registers", "unregisters",
    "ring reuses", "ring copies", "ring copy bytes",
    "spec recent hits", "spec misses"};
/// Frames seen by stage B (flips), for the reuse classification.
inline std::uint64_t frame = 0;
/// One set of counters per stage thread: stage B (the draw recording thread) and stage A (the GPU command thread).
struct Counters {
    char tag;
    std::uint64_t cycles[Count]{}, calls[Count]{}, events[EvCount]{};
    std::chrono::steady_clock::time_point t_start{};
    std::uint64_t tsc_start = 0;
    std::uint32_t tick = 0;
};
inline Counters stage_a{'A'}, stage_b{'B'}, stage_r{'R'};
inline thread_local Counters* mine = nullptr;
inline void Note(Event e, std::uint64_t n = 1) {
    if (counting) {
        mine->events[e] += n;
    }
}

/// Task packets by function (stage B): cycles and calls per task function, printed per second as
/// "B tasks" with each function's offset from the image base (map with llvm-nm).
struct TaskStat {
    const void* fn;
    std::uint64_t cycles, calls;
};
inline TaskStat task_stats[32]{};
/// VkRecorder (stage 'R'): time per recorded command type, keyed by its thunk (one per lambda type).
inline TaskStat cmd_stats[512]{};
inline void NoteCmd(const void* fn, std::uint64_t c) {
    std::size_t i = (reinterpret_cast<std::uintptr_t>(fn) >> 4) & 511;
    for (std::size_t n = 0; n < 512; ++n, i = (i + 1) & 511) {
        auto& t = cmd_stats[i];
        if (t.fn == fn || !t.fn) {
            t.fn = fn;
            t.cycles += c;
            ++t.calls;
            return;
        }
    }
}
inline void NoteTask(const void* fn, std::uint64_t c) {
    for (auto& t : task_stats) {
        if (t.fn == fn || !t.fn) {
            t.fn = fn;
            t.cycles += c;
            ++t.calls;
            return;
        }
    }
}

inline Id Route(Id i) {
    if (!dispatching) {
        return i;
    }
    switch (i) {
    case BindTotal: return CsBindTotal;
    case BindBuffers: return CsBindBuffers;
    case BindTextures: return CsBindTextures;
    case TexSetCheck: return CsTexSetCheck;
    case TexResolve: return CsTexResolve;
    case TrFind: return CsTrFind;
    case TrView: return CsTrView;
    case TrTransit: return CsTrTransit;
    case Samplers: return CsSamplers;
    case ObCe: return CsObCe;
    case ObArena: return CsObArena;
    case ObSync: return CsObSync;
    case ObWritten: return CsObWritten;
    default: return i;
    }
}

/// Marks the recording of one dispatch (both direct and indirect), for Route().
struct DispatchMark {
    bool prev;
    DispatchMark() : prev{dispatching} {
        dispatching = counting;
    }
    ~DispatchMark() {
        dispatching = prev;
    }
};

/// Called by a stage thread when it starts: 'B' the draw recording thread, 'A' the GPU command thread.
inline void MarkThread(char stage = 'B') {
    mine = Enabled() ? (stage == 'A' ? &stage_a : stage == 'R' ? &stage_r : &stage_b) : nullptr;
    counting = mine != nullptr;
}

struct Scope {
    std::uint32_t id;
    std::uint64_t t0 = 0;
    bool on;
    explicit Scope(Id i) : id{Route(i)}, on{counting} {
        if (on) {
            t0 = __rdtsc();
        }
    }
    void Stop() {
        if (on) {
            mine->cycles[id] += __rdtsc() - t0;
            ++mine->calls[id];
            on = false;
        }
    }
    ~Scope() {
        Stop();
    }
};

/// Consecutive steps of one function: Next() ends the previous step and starts the next.
struct Seq {
    std::uint32_t id = Count;
    std::uint64_t t0 = 0;
    void Next(Id next) {
        if (!counting) {
            return;
        }
        const std::uint64_t now = __rdtsc();
        if (id != Count) {
            mine->cycles[id] += now - t0;
            ++mine->calls[id];
        }
        id = Route(next);
        t0 = now;
    }
    void End() {
        if (counting && id != Count) {
            mine->cycles[id] += __rdtsc() - t0;
            ++mine->calls[id];
            id = Count;
        }
    }
    ~Seq() {
        End();
    }
};

/// Prints once a second (each stage thread, after each packet).
inline void MaybeReport() {
    if (!counting) {
        return;
    }
    auto& c = *mine;
    if (c.tsc_start == 0) {
        c.t_start = std::chrono::steady_clock::now();
        c.tsc_start = __rdtsc();
    }
    if ((++c.tick & 255) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(now - c.t_start).count();
    if (secs < 1.0) {
        return;
    }
    const double hz = double(__rdtsc() - c.tsc_start) / secs;
    std::printf("%c phases (%.1f s, %llu draws/s): ", c.tag, secs,
                (unsigned long long)(c.calls[c.tag == 'A' ? ADraw : c.tag == 'R' ? RExecute : DrawTotal] / secs));
    for (std::uint32_t i = 0; i < Count; ++i) {
        const double share = c.cycles[i] / hz / secs * 100.0;
        const double us = c.calls[i] ? c.cycles[i] / hz / c.calls[i] * 1e6 : 0.0;
        std::printf("%s%s %.1f%% %.2fus", i ? " | " : "", kNames[i], share, us);
        c.cycles[i] = c.calls[i] = 0;
    }
    std::printf("\n");
    std::printf("%c counts (%.1f s):", c.tag, secs);
    for (std::uint32_t i = 0; i < EvCount; ++i) {
        std::printf(" %s %llu/s%s", kEventNames[i], (unsigned long long)(c.events[i] / secs), i + 1 < EvCount ? " |" : "");
        c.events[i] = 0;
    }
    std::printf("\n");
    if (c.tag == 'B') {
        std::printf("B tasks (%.1f s):", secs);
        for (auto& t : task_stats) {
            if (t.fn && t.calls) {
                std::printf(" %llx %.0fus/s %llu/s %.2fus |",
                            (unsigned long long)(reinterpret_cast<std::uintptr_t>(t.fn) -
                                                 reinterpret_cast<std::uintptr_t>(&__ImageBase)),
                            t.cycles / hz / secs * 1e6, (unsigned long long)(t.calls / secs), t.cycles / hz / t.calls * 1e6);
            }
            t.cycles = t.calls = 0;
        }
        std::printf("\n");
    }
    if (c.tag == 'R') {
        std::printf("R cmds (%.1f s):", secs);
        for (auto& t : cmd_stats) {
            if (t.fn && t.calls) {
                std::printf(" %llx %.0fus/s %llu/s %.3fus |",
                            (unsigned long long)(reinterpret_cast<std::uintptr_t>(t.fn) -
                                                 reinterpret_cast<std::uintptr_t>(&__ImageBase)),
                            t.cycles / hz / secs * 1e6, (unsigned long long)(t.calls / secs), t.cycles / hz / t.calls * 1e6);
            }
            t.cycles = t.calls = 0;
        }
        std::printf("\n");
    }
    std::fflush(stdout);
    c.t_start = now;
    c.tsc_start = __rdtsc();
}

#else

inline void MarkThread(char = 'B') {}
struct DispatchMark {
    DispatchMark() {}
};
struct Scope {
    explicit constexpr Scope(Id) {}
    void Stop() {}
};
struct Seq {
    void Next(Id) {}
    void End() {}
};
inline void MaybeReport() {}
enum Event : unsigned { EvVxDraws, EvVxRanges, EvVxSmall, EvStream, EvStreamBytes, EvStream256, EvStream2K, EvStreamClean,
                        EvUpCopies, EvUpBytes, EvImgCopies, EvEops, EvEopRecWait,
                        EvReDup, EvReStatic, EvReChanged, EvReNew, EvUpReDup, EvUpReStatic, EvUpReChanged,
                        EvUpReNew, EvTexMemo, EvTexFind, EvTexDescMiss, EvTcSwap, EvTcReg, EvTcUnreg,
                        EvRingReuse, EvRingCopy, EvRingBytes,
                        EvSpecRecentHit, EvSpecMiss,
                        EvCount };
inline void Note(Event, unsigned long long = 1) {}

#endif

} // namespace BbPhase
