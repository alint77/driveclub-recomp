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
#endif

namespace BbPhase {

enum Id : std::uint32_t {
    PacketTotal,   // RunDrawPacket, whole
    Unpack,        // packet registers and stage snapshots applied
    Task,          // ordered task packets (fences, WriteData, DMA)
    Special,       // FilterDraw packets
    Dispatch,      // DispatchRecord
    DrawTotal,     // DrawRecord, whole
    DrawPre,       // DrawRecord before the render state (queued stores, pending ops, display/frame logic)
    RenderState,   // PrepareRenderState
    BindTotal,     // Rasterizer::BindResources, whole
    BindBuffers,   //   of which BindBuffers
    BindTextures,  //   of which BindTextures
    TexSetCheck,   //     of which the texture set memo (BindTexturesFromSet)
    TexResolve,    //     of which resolving each texture on a memo miss
    BeginRendering,
    VertexIndex,   // vertex/index buffers resolved and emitted, barriers flushed
    Motion,        // object motion (vehicle motion vectors)
    PipelineBind,  // Pipeline::BindResources (descriptor push)
    DynState,      // UpdateDynamicState
    PassBegin,     // MarkPass, Scheduler::BeginRendering
    DrawEmit,      // the draw command and its bookkeeping
    Kick,          // Scheduler::KickRecording
    Flush,         // FlushLongBatch (submissions)
    PacketPost,    // after the draw: snapshot reset, ring stamp
    Count
};

#if BB_NVTX

inline constexpr const char* kNames[Count] = {
    "packet (whole)", "  unpack", "  task packets", "  special", "  dispatch", "  draw (whole)",
    "    pre", "    render state", "    bind resources", "      bind buffers", "      bind textures", "        set memo", "        resolve on miss",
    "    begin rendering", "    vertex/index", "    motion", "    pipeline bind", "    dynamic state",
    "    pass begin", "    draw emit", "    kick recording", "    flush batch", "  post"};
static_assert(kNames[Count - 1] != nullptr);

inline bool Enabled() {
    static const bool on = std::getenv("BB_B_PHASES") != nullptr;
    return on;
}
inline thread_local bool counting = false; ///< set on the draw recording thread (MarkThread)
inline std::uint64_t cycles[Count]{}, calls[Count]{};

/// Called by the draw recording thread when it starts.
inline void MarkThread() {
    counting = Enabled();
}

struct Scope {
    std::uint32_t id;
    std::uint64_t t0 = 0;
    bool on;
    explicit Scope(Id i) : id{i}, on{counting} {
        if (on) {
            t0 = __rdtsc();
        }
    }
    void Stop() {
        if (on) {
            cycles[id] += __rdtsc() - t0;
            ++calls[id];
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
            cycles[id] += now - t0;
            ++calls[id];
        }
        id = next;
        t0 = now;
    }
    void End() {
        if (counting && id != Count) {
            cycles[id] += __rdtsc() - t0;
            ++calls[id];
            id = Count;
        }
    }
    ~Seq() {
        End();
    }
};

/// Prints once a second (stage B, after each packet).
inline void MaybeReport() {
    if (!counting) {
        return;
    }
    static auto t_start = std::chrono::steady_clock::now();
    static std::uint64_t tsc_start = __rdtsc();
    static std::uint32_t tick = 0;
    if ((++tick & 255) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(now - t_start).count();
    if (secs < 1.0) {
        return;
    }
    const double hz = double(__rdtsc() - tsc_start) / secs;
    std::printf("B phases (%.1f s, %llu draws/s): ", secs, (unsigned long long)(calls[DrawTotal] / secs));
    for (std::uint32_t i = 0; i < Count; ++i) {
        const double share = cycles[i] / hz / secs * 100.0;
        const double us = calls[i] ? cycles[i] / hz / calls[i] * 1e6 : 0.0;
        std::printf("%s%s %.1f%% %.2fus", i ? " | " : "", kNames[i], share, us);
        cycles[i] = calls[i] = 0;
    }
    std::printf("\n");
    std::fflush(stdout);
    t_start = now;
    tsc_start = __rdtsc();
}

#else

inline void MarkThread() {}
struct Scope {
    explicit constexpr Scope(Id) {}
    void Stop() {}
};
struct Seq {
    void Next(Id) {}
    void End() {}
};
inline void MaybeReport() {}

#endif

} // namespace BbPhase
