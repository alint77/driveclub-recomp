// bbport: NVTX ranges for Nsight Systems timelines of the CPU frame path.
//
// Built only with -DBB_NVTX=ON (a profiling build); elsewhere every call compiles away. At run time the
// ranges are recorded only when a profiler injected itself (nsys sets NVTX_INJECTION64_PATH), at the
// level BB_NVTX selects:
//   1 (default) waits, submissions, recorder chunks, busy runs of the draw recording thread: tens to
//     hundreds of ranges per frame, cheap enough for timing.
//   2 also one range per draw on the GPU command thread and the draw recording thread, and the texture
//     helper: ~6k ranges per frame, attribution runs (it costs some draw-thread time).
//   3 also the phases of each recorded draw (render state, bind, begin rendering, emit, record).
// BB_NVTX=0 records nothing. Ranges live in the "bb" domain; payloads carry a reason or a count.
//
// The NVTX headers themselves are included only by bbport_nvtx.cpp: they use the Win32 MemoryBarrier
// macro, which renderer files undefine for vk::MemoryBarrier. LTO inlines the calls across.
#pragma once

#include <cstdint>

#ifndef BB_NVTX
#define BB_NVTX 0
#endif

namespace BbNvtx {

enum Range : std::uint32_t {
    // Level 1: guest threads (HLE calls into the GPU driver).
    GuestSubmit,
    GuestSubmitFlip,
    GuestWaitGpuIdle,
    GuestSubmitDone,
    // Level 1: GPU command thread (stage A).
    AWaitGuest,
    ASubmission,
    ADrain,
    AWaitWrite,
    AWaitRegMem, // instant event (the wait yields the coroutine; a range would interleave)
    AWaitVoLabel,
    ASubmitDone,
    // Level 1: draw recording thread (stage B), one range per run of packets without a pause.
    BBusy,
    // Level 1: scheduler (whichever thread submits) and the Vulkan recording thread.
    Submit,
    SubmitSyncRecording,
    SubmitHostCopies,
    QueueSubmit,
    WaitTick,
    WaitSignals,
    RecExecute,
    SubmitQueued, // FlushAsync on the recording caller: the submission handed to the Vulkan recording thread
    RecSubmit,    // that submission, run by the Vulkan recording thread
    HostCopiesRecorder, // in WaitHostCopies: until the recording thread ran the copies queued to it
    HostCopiesPool,     // in WaitHostCopies: until the copy threads finished (only when they had work)
    // Level 1: helpers.
    CopyJob,
    CopyAsync,
    PrepScan,
    PrepDraws,
    Present,
    Flip, // instant event: a guest flip reached the presenter (payload: flip count)
    // Level 2: per draw.
    ADraw,
    ADispatch,
    BDraw,
    BDispatch,
    BTask,
    BSpecial,
    TexBindTask,
    TexBindJoin,
    // Level 3: phases of a recorded draw.
    BRenderState,
    BBindResources,
    BBeginRendering,
    BEmit,
    BRecord,
    Count
};

#if BB_NVTX

struct RangeInfo {
    const char* name;
    std::uint32_t color; // ARGB
    int level;
};

inline constexpr RangeInfo kRanges[Count] = {
    {"guest: submit", 0xFF4E79A7, 1},
    {"guest: submit+flip", 0xFF2F5D8A, 1},
    {"guest: wait GPU idle", 0xFF9C9C9C, 1},
    {"guest: submit done", 0xFF76B7B2, 1},
    {"A: wait for guest", 0xFFBDBDBD, 1},
    {"A: submission", 0xFF59A14F, 1},
    {"A: drain stage B", 0xFFE15759, 1},
    {"A: wait queued write", 0xFFFF9DA7, 1},
    {"A: WAIT_REG_MEM", 0xFFB07AA1, 1},
    {"A: wait VO label", 0xFF8E6C8A, 1},
    {"A: submit done", 0xFF8CD17D, 1},
    {"B: busy", 0xFFF28E2B, 1},
    {"submit", 0xFFEDC948, 1},
    {"submit: wait recorder", 0xFFE15759, 1},
    {"submit: wait host copies", 0xFFFF9DA7, 1},
    {"vkQueueSubmit", 0xFFB6992D, 1},
    {"wait GPU tick", 0xFF9C9C9C, 1},
    {"wait deferred signals", 0xFFD37295, 1},
    {"rec: execute chunk", 0xFF499894, 1},
    {"submit (queued)", 0xFFEDC948, 1},
    {"rec: submit", 0xFFB6992D, 1},
    {"wait copies: recorder", 0xFFE15759, 1},
    {"wait copies: copy threads", 0xFFFF9DA7, 1},
    {"copy: job", 0xFF86BCB6, 1},
    {"copy: async", 0xFF86BCB6, 1},
    {"prep: scan", 0xFFA0CBE8, 1},
    {"prep: draws", 0xFF4E79A7, 1},
    {"present", 0xFF79706E, 1},
    {"flip", 0xFFFF0000, 1},
    {"A: draw", 0xFF8CD17D, 2},
    {"A: dispatch", 0xFF59A14F, 2},
    {"B: draw", 0xFFFFBE7D, 2},
    {"B: dispatch", 0xFFF1CE63, 2},
    {"B: task", 0xFFD4A6C8, 2},
    {"B: special", 0xFFFABFD2, 2},
    {"texbind: task", 0xFF9D7660, 2},
    {"texbind: join wait", 0xFFE15759, 2},
    {"B: render state", 0xFFA0CBE8, 3},
    {"B: bind resources", 0xFF4E79A7, 3},
    {"B: begin rendering", 0xFF59A14F, 3},
    {"B: emit", 0xFFEDC948, 3},
    {"B: record", 0xFFB07AA1, 3},
};
static_assert(kRanges[Count - 1].name != nullptr, "kRanges must have one entry per Range, in order");

/// Recording level, 0 until Init() finds a profiler (bbport_nvtx.cpp).
inline int level = 0;

/// Call once on a host thread before any range (bbgpu_init): loads the injection library there, not on
/// a guest thread.
void Init();
void Push(Range r, std::uint64_t payload = 0) noexcept;
void Pop() noexcept;
void MarkEvent(Range r, std::uint64_t payload) noexcept;
/// The capture window: a process-wide "capture" range (start/end, not the thread stack), which
/// `nsys profile --capture-range=nvtx --nvtx-capture=capture@bb` records between. The benchmark opens it
/// when its measurement starts (bbgpu_nvtx_capture).
void CaptureBegin() noexcept;
void CaptureEnd() noexcept;
/// Names an OS thread in the trace (in addition to SetThreadDescription).
void NameThread(std::uint32_t tid, const char* name) noexcept;

/// Count is a valid argument everywhere: "no range" (a conditional scope).
[[nodiscard]] inline bool On(Range r) noexcept {
    return r < Count && level >= kRanges[r].level;
}

/// An instant event (a flip), with a payload such as the frame number.
inline void Mark(Range r, std::uint64_t payload = 0) noexcept {
    if (On(r)) {
        MarkEvent(r, payload);
    }
}

struct Scope {
    bool on;
    explicit Scope(Range r, std::uint64_t payload = 0) noexcept : on(On(r)) {
        if (on) {
            Push(r, payload);
        }
    }
    ~Scope() {
        if (on) {
            Pop();
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

/// Consecutive phases of one function: Next() closes the previous phase and opens the next.
struct Phases {
    bool open = false;
    void Next(Range r) noexcept {
        if (open) {
            Pop();
            open = false;
        }
        if (On(r)) {
            Push(r);
            open = true;
        }
    }
    void End() noexcept {
        if (open) {
            Pop();
            open = false;
        }
    }
    ~Phases() {
        End();
    }
};

#else // !BB_NVTX

inline void Init() {}
[[nodiscard]] constexpr bool On(Range) noexcept {
    return false;
}
inline void Push(Range, std::uint64_t = 0) noexcept {}
inline void Pop() noexcept {}
inline void Mark(Range, std::uint64_t = 0) noexcept {}
inline void CaptureBegin() noexcept {}
inline void CaptureEnd() noexcept {}
inline void NameThread(std::uint32_t, const char*) noexcept {}
struct Scope {
    explicit constexpr Scope(Range, std::uint64_t = 0) noexcept {}
};
struct Phases {
    void Next(Range) noexcept {}
    void End() noexcept {}
};

#endif

} // namespace BbNvtx

#define BB_NVTX_CAT2(a, b) a##b
#define BB_NVTX_CAT(a, b) BB_NVTX_CAT2(a, b)
/// A range for the rest of the enclosing block.
#define BB_NVTX_SCOPE(...) const ::BbNvtx::Scope BB_NVTX_CAT(bb_nvtx_scope_, __LINE__){__VA_ARGS__}
