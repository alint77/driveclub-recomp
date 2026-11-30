# CPU performance work: eight-car heavy rain on a 4-core Ivy Bridge

This branch (`perf/cpu-pass21`) is the code behind the build measured as **pass 25**, on top of `ivy-all`. It
is `perf/cpu-pass20` plus two more commits; see [Pass 21 and later](#pass-21-and-later). To continue the work
on another machine, start with [the handoff note](cpu-perf-handoff.md). In the eight-car
heavy-rain race pass 20 ran **+11% FPS** with an **11% lower p99 frame time** compared with the previous best
local build (pass 8), and pass 21 adds **another +3.5–4%**. The draw-recording thread is the bottleneck on this machine. Most of
the gain comes from giving that thread less work, not from moving work to other threads.

- **Test machine:** Intel Core i7-3770 (Ivy Bridge, 4 cores / 8 threads), NVIDIA RTX 2080 Ti, Windows 10.
- **Benchmark:** Canada Road Circuit, Ferrari 458, eight-car AI race, 18:00, overcast with heavy rain.
- **Rendering:** 1920×1080 internal, upscaled to 3840×2160 with DLSS Performance. Immediate present, frame
  generation and Reflex off.

| Build | FPS | p99 frame | 1% low FPS |
|---|---:|---:|---:|
| Pass 8 (previous local best: `ivy-all` + passes 1–8) | 53.5 | 22.5 ms | 41.9 |
| Pass 19 (this branch's code, old PGO profile) | 57.9 | 20.8 ms | 46.3 |
| **Pass 20 (this branch's code, fresh PGO profile)** | **59.4** | **20.0 ms** | **46.4** |

These are means of three rounds of 10 s measured windows. The order of the three executables rotated each
round, and no frame went over 33 ms in any build.

From pass 21 on, runs measure the first 6 s of the race (see [Measurement method](#measurement-method)), so
those numbers are not comparable with the table above:

| Build (6 s window from the race start) | FPS |
|---|---:|
| Pass 20 | 61.6 |
| **Pass 21** (stream copies through the page-tracked arena) | **63.7** |
| **Pass 25** (passes 23–25: remembered shader keys, direct camera reads, ATRAC9 tables once) | **62.7** (pass 23: 62.4 in the same 5-pair A/B, a different day) |

Day-to-day drift is about ±1 FPS, so only builds raced in the same A/B are compared.

## Contents

1. [What is on this branch](#what-is-on-this-branch)
2. [How a frame flows through the CPU](#how-a-frame-flows-through-the-cpu)
3. [Measurement method](#measurement-method)
4. [Profiling tools added](#profiling-tools-added)
5. [What the profiles showed](#what-the-profiles-showed)
6. [Changes, pass by pass](#changes-pass-by-pass)
7. [Pass 21 and later](#pass-21-and-later)
8. [The game's own threads](#the-games-own-threads)
9. [Modern draw-call techniques (research)](#modern-draw-call-techniques-research)
10. [Experiments that were rejected](#experiments-that-were-rejected)
11. [Switches](#switches)
12. [Rebuilding the PGO profile](#rebuilding-the-pgo-profile)
13. [What is left](#what-is-left)

## What is on this branch

The branch has four commits on top of `ivy-all`:

1. **A merge of `perf/gpu-optimizations`** (`a53db8d`, `c38d035`). These are the dead TAA dispatch skip, the
   DriveAA pipeline work, and the SPIR-V FFMA / hardware interpolation / LegacyMul fast path. They were in the
   local build but not yet in `ivy-all`.
2. **The local CPU work.** This covers:
   - passes 1–9 (earlier local work that was never committed),
   - a DLSS model selector in the launcher,
   - passes 10–20, described below.
3. **Pass 21 and the stage A profiling** (see [Pass 21 and later](#pass-21-and-later)):
   - small read-only buffers go through the page-tracked arena instead of being copied every use,
   - per-stage counters for stage A as well as stage B,
   - an opt-in texture-descriptor revalidation,
   - launcher: the frame-generation rows are shown, and the DLSS DLL matching the chosen model is selected.
4. **Passes 23–25 and the later profiling** (see [Pass 21 and later](#pass-21-and-later) and
   [The game's own threads](#the-games-own-threads)):
   - stage A remembers the last 8 shader-specialization keys per program,
   - the camera patch reads game memory directly instead of through `ReadProcessMemory`,
   - no global counter in the guest `memcpy`/`memset`/`memmove`/`memcmp`,
   - LibAtrac9 builds its constant tables once instead of at every decoder reset,
   - recorder counters, a deeper draw census, an ATRAC9 repeat census, and the benchmark and profiling
     scripts in `tools/cpu-perf`.

The PGO profile used for the pass 20 numbers (`pgo-ivy/default.profdata`) is **not** committed. Clang
profiles embed the absolute source paths of the machine that recorded them. See
[Rebuilding the PGO profile](#rebuilding-the-pgo-profile) for how to make one; it takes about 10 minutes of
training.

## How a frame flows through the CPU

The game's own PS4 code runs natively. It builds GPU command buffers (PM4 packets) and submits them. The
port turns those into Vulkan work in a pipeline of host threads:

```
game threads ──PM4──► Stage A: GPU command processor ──draw packets──► Stage B: DrawRec ──closures──► VkRecorder ──► GPU
                      (liverpool.cpp: parse PM4,                       (vk_rasterizer.cpp:                (vk_scheduler.cpp:
                       pick pipelines, copy constants                   bind textures/buffers,             record command
                       into the constant ring, PostDraw)                barriers, descriptors, draw)       buffers, submit)
```

**Stage B (`bb:DrawRec`) is the bottleneck.** It is busy about 88–90% of the frame. Each frame has about
2,700 draws, and each costs about 4.6 µs on this CPU. An AI-performance analogy: it is a single-stream
kernel-launch loop where the per-launch host overhead, not the GPU, sets the frame time.

On a 4-core/8-thread CPU, moving work to "another thread" usually means moving it to the *other hyperthread
of the same core*. That slows the thread it shares the core with. Removing work pays; moving work rarely does.
Async submit is the exception: it moves a blocking call off the critical path rather than just moving CPU work.

In a pass 21 race the threads add up to about 5.5 busy logical CPUs on 4 physical cores:

| Thread | Busy |
|---|---:|
| Stage B (`bb:DrawRec`) | 91% |
| Stage A (`shadPS4:GpuCommandProcessor`) | 85% |
| VkRecorder | 82% |
| Game main thread | 76% |
| Four game worker threads | ~40% each |

Windows usually puts stage A and stage B on the two hyperthreads of one core. That is less harmful than it
sounds: the two mostly take turns (A prepares a draw, B records it), like a producer and consumer sharing one
GPU. Giving one of them a core of its own pushes everything else onto three cores (see
[the core reservation re-test](#core-reservation-re-test-pass-21)). The useful lever is less total work, on
either stage.

## Measurement method

- **Same-binary A/B.** Each change sits behind an environment switch. One executable is raced with the
  switch off and on, alternating the order per pair (off/on, on/off, …) so slow drift favours neither.
  Every run's settings, log and result are kept.
- **Short windows.** The AI field changes from race to race. Passes 10–20 used 10 s windows and 2–4 pairs;
  earlier passes used 30–45 s. Pass 21 found the 10 s window was bimodal: after about 6 s the cars' routes
  diverge between runs, giving two clusters of results. From pass 21 runs measure **the first 6 s from the
  race start** (no warm-up), with 2 alternating pairs (3 or more for small effects).
- **Nothing else running.** Compiling during a run skews it, so builds and races never overlap.
- **What is reported:** average FPS, p99 frame time, worst frame, 1% low, and process CPU-ms per frame
  (from `GetThreadTimes` sampling). The benchmark result line now also counts frames over 25 / 33 / 50 ms
  (`slow25`, `slow33`, `slow50`). A single "worst frame" from a 10 s window is one sample and too noisy to
  judge hitches by itself.
- **Exactness checks.** Each reuse (memo) optimization has a verification mode that does the full work
  anyway and compares. All of them were run to zero mismatches before being made the default.

## Profiling tools added

All of these are compiled only into profiling builds (`-DBB_NVTX=ON`). In a release build every range and
counter compiles away.

| Tool | How | What it gives |
|---|---|---|
| **NVTX ranges** for Nsight Systems | `gpu/shim/bbport_nvtx.{h,cpp}`. Active only when Nsight injects (`NVTX_INJECTION64_PATH`). | Named ranges on every pipeline thread: Stage A waits and submissions, Stage B draw/dispatch/bind phases, recorder execute/submit, host-copy waits, present/flip. Thread names via `SetThreadDescription`. `BB_NVTX_CAPTURE_S` (default 10) marks a "capture" range from the start of the measured window. |
| **Stage A and B cycle counters** | `gpu/shim/bbport_phase.h`, `BB_B_PHASES=1` | TSC cycles per step, kept separately for each stage thread (`MarkThread('A')` / `MarkThread('B')`). Stage B: each recorded draw (unpack, render state, bind buffers, bind textures, texture-set check, resolve on miss, vertex/index, pipeline bind, dynamic state, pass begin, draw emit, flush…), the texture-resolve and `ObtainBuffer` sub-steps, EOP and host-copy waits. Stage A (pass 21): registers, draw filters, pipeline lookup (key, stages, runtime info, program and flat buffer, specialization memo), `PostDraw` (prep, ring copies, pack, after). Prints `A phases` / `B phases` lines (share of the stage, µs per call) once a second. Cheaper and less distorting than sampling. |
| **Event counts** | same, `A counts` / `B counts` lines | Per-second counts without timing: stream copies and their sizes, arena uploads, EOPs, texture memo hits and lookups, texture-cache registrations and depth/colour swaps. `B tasks` lists the time of each recorder task function (offsets from the image base). |
| **Copy content classification** | `BB_STREAM_REUSE=1` with `BB_B_PHASES=1` | CRC32-C of the source of each stream copy and arena upload, compared with the last copy of the same address and size: how many bytes were duplicates in the same frame, unchanged, changed or new. This is what showed the stream copies were redundant. Costs about 0.3 ms a frame while on. |
| **Draw census** | `BB_DRAW_CENSUS=1` | Draws per frame by render pass (target size and format), pipeline and texture set. Also counts runs of consecutive draws that share pass, pipeline and textures (fusion candidates), and from pass 23 also buffer bindings, push constants and vertex/index buffers. |
| **Recorder counters** | `BB_B_PHASES=1` (`R phases`, `R cmds` lines); `tools/cpu-perf/rec-cmds.py` | The VkRecorder's idle and execute time, and the time of each recorded command type. `rec-cmds.py` names the command types from the PDB. |
| **Game-thread sampler** | `tools/cpu-perf/game-sampler.py` next to `bench.py`; `game-profile.py` | Out-of-process sampler for the game's own threads: instruction pointer plus frame-pointer call chain about 600 times a second, waits separated from running samples, time scaled by each thread's cycle count. Reports game functions (`guest+offset`) exclusive and inclusive, the port functions they call and system calls. Needs the `Runtime: guest image at` log line (all builds print it). |
| **ATRAC9 census** | `BB_AJM_CENSUS=1` (any build) | How often a decoded audio frame repeats exactly (same configuration, same frames since the last reset, same bytes): the hit rate a decode cache would get. |
| **Camera read check** | `BB_CAMERA_READ_VERIFY=1` (any build) | Reads every camera-patch range both directly and with `ReadProcessMemory` and counts differences. |
| **Constant ring stats** | `BB_RING_STATS=1` | Reuse hit rate, and why lookups missed (epoch change, constant-engine dump overlap, ring wrap, host-copy mismatch). |
| **Texture churn** | `BB_TEX_CHURN=1` | Image registrations and unregistrations per second, by size, format and caller. |
| `BB_PDB=ON` | CMake option | CodeView debug info plus a `.pdb`, so Nsight Systems and WPA can symbolize (DWARF is invisible to them). |

Nsight Systems on Windows forces context-switch tracing whenever CPU sampling is on, which inflates
syscall-heavy threads. NVTX-only captures (`--trace=nvtx,wddm`, no sampling) were used for timings, and
sampled captures only for "which function".

## What the profiles showed

**Stage B time split** (TSC counters, eight-car race):

| Step | Share of Stage B |
|---|---:|
| Draw recording, total | ~66% (≈4.6 µs/draw) |
| …bind resources (buffers + textures) | ~20% |
| …vertex/index setup | ~9.5% |
| …pipeline bind | ~5% |
| Batch flush and submit (before async submit) | ~14% |
| Compute dispatches | ~10% |

**Draw census:**
- About 2,700 draws per frame. The biggest passes are:
  - the 1920×1080 main scene, about 750 draws,
  - a 768×512 scene, about 540 draws. It is the mirror view, and it also feeds the car-body reflections.
  - the 2048×4096 shadow atlas, about 490 draws.
- Runs of fusible draws (same pass, pipeline and textures) average only 2.6 draws. That makes draw-count
  reduction by merging a harder, later project.

**Texture sets were being invalidated globally.** The texture-set memo stores the resolved images for a
draw's texture descriptors. It was reset entirely whenever any image was registered or unregistered. The
churn counter showed about 13 such events per second: pooled 256×256 render targets being reused by
`ExpandImage` and `ResolveOverlap`. Each event threw away all ~240 memoized sets, causing about 120 full
re-resolves per frame at about 4.4 µs each.

**Constant copies were repeated.** Stage A copies each draw's small constant buffers into the constant ring.
Most draws in a burst bind *the same* guest bytes as an earlier draw, with nothing able to change them in
between.

**Stage A time split** (pass 21 code, profiling build, eight-car race). Profiling builds run slower, so the
per-call times are somewhat inflated:

| Step | µs per call | Calls per frame | Notes |
|---|---:|---:|---|
| Register writes | 0.02 | ~65,000 | 1.3 ms a frame in total |
| Draw, whole (`Rasterizer::Draw`) | 3.47 | ~3,300 | about 11 ms a frame: most of stage A's work |
| …draw filters | 0.26 | ~3,300 | |
| …pipeline lookup | 1.72 | ~3,250 | |
| ……specialization memo check | 0.42 | ~7,000 (per shader stage) | about 2.9 ms a frame |
| ……program lookup and flat buffer | 0.12 | ~7,000 | |
| ……runtime info | 0.09 | ~6,700 | |
| …post draw | 1.42 | ~3,700 | |
| ……constant ring copies | 0.87 | ~3,700 | about 3.2 ms a frame |
| ……pack the draw packet | 0.30 | ~3,700 | |

The packet-level scopes (`a dcb packet`, `a acb packet`) span coroutine suspensions, so their totals include
time the thread spent elsewhere. Only the steps inside a draw are reliable.

The two large items are both "redo the same work every draw":
- **The specialization memo check** re-reads every resource descriptor of each shader stage to confirm that
  the shader variant has not changed, even when its inputs are the same registers and table as the last draw.
- **Constant ring copies** are the same kind of redundant copy as pass 21 removed on stage B. Ring reuse
  (pass 13) only reuses copies within one ordering interval.

## Changes, pass by pass

### Earlier local passes (1–9), included on this branch

These were done in earlier sessions and kept only in the local tree. They are summarized here because this
branch is their first commit.

| Pass | Change | Default |
|---|---|---|
| 1 | Removed per-packet timing from the release DrawRec path. Skip image setup for stages with no images. `FindImage` validates cached keys, slots and image UID before reuse. Borrow parsed fetch-shader data instead of copying it. One typed execute-and-destroy recorder thunk. | on |
| 2 | Flush every 192 draws (was 96) on hosts with ≤ 8 logical CPUs (`BB_FLUSH_DRAWS`). Texture-memo and GNM-submit audit counters. | on |
| 3 | Scoped texture memo using page epochs (`BB_TEXTURE_MEMO_SCOPE`, `texture_page_epochs.h`). Its gain stayed within run-to-run variation. | off |
| 4 | Guest plane-classifier loop rewrite (`src/runtime_plane_loop.h`, `BB_PLANE_CULL_LOOP`). It is signature-guarded, has the same arithmetic order, and was checked bit-exact over 800k inputs. | on |
| 5 | Fused colour-target scan plus a decoded attachment-format memo in `RefreshGraphicsKey` (`BB_PIPELINE_COLOR=2`). | on |
| 6 | Specialization keys compared directly against live inputs instead of rebuilding the byte key (`BB_SPEC_MEMO=3`). | on |
| 7–8 | Passes 4–6 tested together: +2.2% FPS, −2.9% CPU-ms/frame over five pairs. Made the defaults. | — |
| 9 | Push-descriptor write reuse (`BB_PUSH_DESC_REUSE`, `vk_graphics_push_memo.h`). Measured −2.5% FPS. | off |

Also included is a **DLSS model selector** in the launcher ("DLSS model": Auto / CNN preset E /
Transformer K, L, M), passed as `BB_DLSS_MODEL`.

### Pass 10 and later

| Pass | What | Result (same-binary A/B) | Status |
|---|---|---|---|
| 10 | **Async submit**, first version | +1.6% FPS, +7.3% CPU (3 × 45 s) | re-tested in 15 and 18 |
| 10b | Reserve cores for the pipeline threads (`BB_CORE_OWNERS=2`) | −3.8% FPS | rejected |
| 11 | **Constant ring reuse**, first version | +2.2% FPS, −3.8% CPU | superseded by 13 |
| 12 | Ring reuse with fewer ordering points (hit rate 57%) | +4.2% FPS, −5.5% CPU | superseded by 13 |
| 13 | Ring reuse with per-range constant-engine invalidation (hit rate 70%, 0 mismatches in verify mode) | +3.0% FPS, −4.3% CPU, worst frame −25% | **default on** |
| 14 | Spin 200 µs before the DrawPipe sleeps (`BB_PIPE_SPIN_US=200`) | +0.9% FPS, p99 −3.4% (2 pairs, mixed) | inconclusive, off |
| 15 | Async submit re-tested on pass 13 | +4.9% FPS, p99 −6.9%; worst frame higher in both pairs | needed a spike check |
| 16 | Mirror/reflection scene at half rate (`BB_MIRROR_RATE=2`) | +2.5% FPS, but visibly wrong car reflections | rejected, rate stays 1 |
| 17 | **Texture-set revalidation** | Full resolves −43%, texture binding 18.0% → 16.0% of Stage B; FPS within noise | **default on** |
| 18 | Async submit spike check (4 × 10 s, slow-frame counts) | +6.8% FPS (4/4 pairs), p99 −5%, no frame over 33 ms either way | **default on** |
| 19 | All three on by default, release build | smoke race 54.7 FPS, clean | — |
| 20 | **Fresh PGO profile** for the new code | +2.6% over pass 19 (2 of 3 rounds; near noise) | shipped locally |

#### Constant ring reuse (passes 11–13, `BB_RING_DEDUP`)

`Rasterizer::CollectRingBindings` (Stage A) used to copy every constant buffer a draw binds into the
constant ring, even when an earlier draw had just copied the same bytes. It now keeps a small two-way
set-associative memo keyed by guest address and size (`RingMemo`). A draw reuses the earlier copy only when
all of these hold:

- **No ordering point since the copy (`ring_epoch`).** The epoch advances at every point after which guest
  memory may differ:
  - `WAIT_REG_MEM` waits (start and end),
  - the start of each graphics and compute submission,
  - each command batch,
  - in-order memory writes that touch guest memory (`RingSyncPoint`).
- **No constant-engine dump overlapping the range since the copy.** CE dumps (`DumpConstRam`) are tracked
  per range in a 64-entry log (`RingDumpWrite`, `RingDumpedSince`). This replaced a global invalidation and
  raised the hit rate from 57% to 70%.
- **The ring still holds the copy** (`ConstantRing::Holds`). `ConstantRing::Pin` keeps a monotonic deque of
  regions that reused draws still reference, so `Allocate` will not overwrite them before their submission
  completes.
- The copy's host-cached mirror matches what this draw needs (motion-blur and host-read paths).

`BB_RING_DEDUP=2` re-reads guest memory on every reuse and compares a hash. It ran with zero mismatches.

#### Texture-set revalidation (pass 17, `BB_TEXSET_REVALIDATE`)

`TextureCache` used to bump one global `membership_generation` on every image registration or removal,
which invalidated every memoized texture set. Now:

- `RegisterImage` / `UnregisterImage` record the changed address range in a 64-entry, seqlock-style change log
  (`NoteMembershipChange`).
- Each `TextureSetEntry` remembers the guest range it covers: the union of the descriptor range and the
  resolved image range.
- On a generation mismatch, `BindTexturesFromSet` asks `MembershipChangedIn(since, begin, end)` whether any
  logged change overlaps the set. If none does, the set is kept after the normal per-image checks.
- The check falls back to "changed" if more than 48 changes have happened since the set was made, or if the
  log was overwritten while it was being read.

The effect in the eight-car race:
- Misses fell from about 144 to about 21 per frame.
- About 135 sets per frame are kept that would have been thrown away.
- `BB_TEXSET_VERIFY=1` (profiling builds) re-resolved 931,833 images of kept sets and found **0 differences**.

The FPS effect is about 2% of Stage B time, below what 10 s FPS runs can resolve. The TSC counters show it
directly. The same draw rate was measured with the switch off and on:

| | Off | On |
|---|---:|---:|
| Full texture resolves per second | 18,255 | 10,410 |
| "Resolve on miss" share of Stage B | 7.8% | 5.5% |
| All texture binding, share of Stage B | 18.0% | 16.0% |
| Whole draw | 4.62 µs | 4.53 µs |

#### Async submit (passes 10, 15, 18, `BB_ASYNC_SUBMIT`)

Before, `FlushLongBatch` (every 192 draws) made DrawRec end the command buffer, wait for host copies, and
call `vkQueueSubmit` itself. That blocked the bottleneck thread for the whole submit.

`Scheduler::FlushAsync` now:
1. ends rendering and flushes the batch,
2. records the submit itself as one more closure. The VkRecorder thread runs it after the commands it
   recorded: wait for async copies, `QueueSubmission`, refresh, then begin the next command buffer.
3. lets DrawRec carry on recording into the next chunk immediately.

To make this safe:
- `Scheduler::SubmitExecution` was split into `BeginRecordingState`, `BeginCommandBuffer` and
  `QueueSubmission`.
- `RecordChunk::Execute` takes the command buffer by reference.
- `submit_mutex` now covers only the queue calls. `BufferCache`'s `vkQueueBindSparse` takes it as well,
  since it shares the queue.

It costs about 4–5% more total CPU, because the recorder does work DrawRec used to do. That CPU time is off
the critical path, so FPS goes up. Pass 15 showed a higher worst frame. Pass 18 counted slow frames instead
and found no difference: zero frames over 33 ms either way.

#### Fresh PGO (pass 20)

The profile was retrained with three instrumented races:
- the eight-car rain race, 60 s,
- the same race at native 4K DLAA, 40 s,
- a solo time trial in clear weather, 40 s.

The instrumented build now uses the release optimization level (`-O3`, the same as the release
`RelWithDebInfo` cache), so the recorded control-flow hashes match the code the profile is applied to.

**Build fix:** Ninja does not treat `default.profdata` as an input, so replacing the profile left every
object file as it was. The first "PGO rebuild" was byte-identical to the old build. `gpu/CMakeLists.txt` now
folds the profile's MD5 into the compile definitions and re-configures when the file changes, so a new
profile rebuilds everything.

## Pass 21 and later

| Pass | What | Result (same-binary A/B, 6 s windows) | Status |
|---|---|---|---|
| 21 | **Stream copies through the arena** (`BB_STREAM_THRESHOLD=0`) | 61.4 → 63.9 FPS (+4%); 1% low and p99 no worse | **default on** |
| 21b | Threshold 256 bytes instead of 0 | +3.6%, the same as 0 | 0 kept (simpler) |
| 21c | Defer recorder fences (`RecorderFences` toggle, `bbport_toggles.h`) | −4.6% | rejected |
| 21d | Pool small copies for the copy threads (`PoolSmallCopies` toggle) | −11% (−8% together with 21c) | rejected |
| 21e | Run stream copies inline on stage B | −2.9% | rejected |
| 21f | Stream buffer and constant ring in cached host memory | tie | rejected |
| 21g | Smaller fault window (`BB_FAULT_WINDOW=4`) | 64.33 vs 63.90 (+0.7%), worse 1% lows | not adopted |
| 22 | **Texture-descriptor revalidation** (`BB_TEX_REVALIDATE=1`) | 97% fewer `FindImage` calls, stage B −0.22 ms a frame; FPS 62.9 vs 63.5 over 5 rounds (two runs had a hitch) | opt-in |
| — | Core reservation re-test | see below | default unchanged |
| 23 | **Remembered specialization keys** (`BB_SPEC_RECENT=8`) | memo hits 85.3% → 96.7%, exact; 63.11 vs 62.85 FPS over 3 pairs (noise) | **default on** |
| 23b | Flat fast path for the specialization check | exact, but only 24% hits and 13% slower | dropped |
| 23c | Memo in front of `ObtainBuffer` (exact keys, then span keys) | 79–91% hits, stage B unchanged (exact) or +4% (span) | removed |
| 23d | Constant ring reuse across ordering intervals | only ~7% more copies would be saved | not built |
| 24 | **Direct camera reads, no memory-op counter** | 1,048,576 reads verified identical; 62.27 → 62.49 FPS over 3 pairs (noise) | **default on** |
| 25 | **Pass 24 + ATRAC9 tables once** | 62.41 → 62.73 FPS (+0.32 ± 0.33, 5 pairs) | **default on, deployed** |

#### Stream copies through the arena (pass 21, `BB_STREAM_THRESHOLD`)

shadPS4's buffer cache copies every read-only range up to 16 KB into a stream buffer **on every use**
(`BufferCache::ObtainBuffer`). Larger ranges go to the "arena": the guest pages are tracked, and a range is
uploaded only when the guest has written to it since the last upload.

In the race that was about **4,000 stream copies (~10 MB) a frame**. `BB_STREAM_REUSE` classified their
bytes by content:
- **99.8%** were unchanged since their previous copy,
- **67%** had already been copied earlier in the same frame.

The copies also cost stage B indirectly. Each fence ran the pending copy batch inline on stage B
(`BbCopy::WaitAsync`). That was 1.0 ms a frame, and it fell to 0.3 ms.

An AI analogy: it is like re-uploading the model weights to the GPU before every kernel launch because the
loader cannot tell they have not changed. The fix is the usual one, keeping a resident copy and re-uploading
only what was written.

`BB_STREAM_THRESHOLD` (default **0**) is now the largest range copied every use. With 0, every read-only
range goes through the arena. The arena uses more VRAM (one persistent copy per range instead of a recycled
stream buffer), which this machine has plenty of. `16384` restores shadPS4's behaviour.

What is still redundant on this path: the page tracking marks a whole 256 KB fault window dirty when the
guest writes any of it (`BB_FAULT_WINDOW`). As a result, 82% of the ~2.3 MB of arena uploads a frame are
unchanged at 4 KB granularity. A smaller window uploaded less but faulted more (21g).

#### Texture-descriptor revalidation (pass 22, `BB_TEX_REVALIDATE`, opt-in)

Each texture descriptor (T#) remembers the image it resolved to, keyed on `TextureCache::RegistryGeneration`.
DriveClub switches about 7 images a frame between their depth and colour forms (`SwapDepthForm`). Each
switch bumped the generation and reset every remembered binding, causing about 270 full `FindImage` calls a
frame, half of all lookups.

The fix mirrors pass 17's change log. Registry changes go to a 256-entry range log (`NoteRegistryChange`,
`RegistryChangedIn`). A remembered binding is kept if no change since then touched the memory of the T# or
of the image it found.

- **Verification:** `BB_TEX_REVALIDATE_VERIFY=1` (profiling builds) ran the lookup anyway, and 0 of 389,000
  revalidations resolved differently.
- **Cost saved:** stage B 0.22 ms a frame.
- **Why it is still off:** the FPS result was inconclusive over five rounds (62.9 vs 63.5, with two runs
  hitching), so it stays off until a longer test.

#### Core reservation re-test (pass 21)

The question was: stage A and stage B usually share one physical core, so would giving the bottleneck
(stage B) a core of its own help? The test used the pass 21 release with two rounds per variant.
`BB_CORE_RESERVE=1` overrides the "4 or fewer physical cores" guard:

| Variant | FPS | 1% low | p99 |
|---|---:|---:|---:|
| Default (nothing reserved) | 63.65 / 63.95 | 51.0 / 52.0 | 18.9 / 18.3 ms |
| Stage B owns a core (`BB_CORE_OWNERS=2`) | 62.18 / 64.16 | 47.0 / 46.4 | 20.4 / 20.0 ms |
| Stage A owns a core (`BB_CORE_OWNERS=1`) | 65.26 / 65.47 | 47.2 / 48.3 | 20.4 / 19.8 ms |
| Both own a core (`BB_CORE_OWNERS=3`) | 59.55 / 60.42 | 43.8 / 41.1 | 22.2 / 23.1 ms |

- **Stage B on its own core:** the average is unchanged and the 1% lows are worse. A and B mostly take turns,
  so sharing costs little. Fencing a core off leaves stage A, the recorder, the game's main thread and its
  workers on three cores, and stage B then waits on a slower stage A.
- **Stage A on its own core:** +2.5% average, but 1% lows about 8% lower and p99 about 1.5 ms higher. The
  game's own threads, crowded onto six hardware threads, hitch now and then.

The default stays unreserved on 4-core CPUs. On a fixed-refresh display, even frame pacing is worth more
than +1.6 FPS. Anyone who prefers the higher average can set `BB_CORE_RESERVE=1` and `BB_CORE_OWNERS=1`.

#### Launcher

- **Frame-generation rows shown.** The upstream release builds the "Frame generation" and "Frame generation
  pacing" rows but hides them. This local build shows them, so FSR 3.1 frame generation can be chosen from
  the menu.
- **DLSS DLL per model.** NGX only loads `runtime\nvngx_dlss.dll`, and no single version is fast for every
  model:
  - 310.3 still runs the CNN model (preset E, the fast one on RTX 20/30) but replaces the Transformer models
    L and M with its default.
  - 310.9 has L and M.

  With both kept as `nvngx_dlss.<version>.dll`, `SelectDlssDll` copies the one the chosen model needs over
  `nvngx_dlss.dll` before each start: 310.3 for Auto and E, 310.9 for K, L and M. If the files are missing,
  nothing is touched.
- **Model results.** On the RTX 2080 Ti (Turing), preset E measured faster than K.

#### Remembered specialization keys (pass 23, `BB_SPEC_RECENT`)

Stage A checks each draw's shader specialization against the last key that program used (`GetProgram`,
about 0.42 µs per stage, twice a draw). Programs often alternate between a few variants, so the single
remembered key missed 15% of the time. Each program now also keeps its last 8 keys and swaps a matching one
to the front. Equal keys give equal specializations by construction, so this is exact. Hits rose from 85.3%
to 96.7%, about 0.1 ms a frame. `BB_SPEC_RECENT=0` turns it off; `BB_SPEC_RECENT_VERIFY=1` checks each hit.

A "flat" fast path (compare only the fetch-shader part first) was exact but slower: it hit 24% of the time
and cost 13% more on average.

#### Direct camera reads, no memory-op counter, ATRAC9 tables once (passes 24–25)

All three came from the [game-thread profile](#the-games-own-threads). They remove port overhead that runs on
the game's own threads:

- **Camera reads.** The camera patch (`src/camera_response`) read game memory with `ReadProcessMemory`: one
  kernel call per read, about 1,400 a frame, about 8% of a CPU (mostly the game's main thread). It now copies
  directly under the fault-recovery point that the GPU's speculative reads already use (`runtime_fault_recover`,
  `bb_setjmp`): a bad pointer still returns "unreadable" instead of crashing. `BB_CAMERA_READ_VERIFY=1`
  compared 1,048,576 reads both ways: no differences.
- **Memory-op counter.** Every guest `memcpy`, `memset`, `memmove` and `memcmp` incremented one shared
  atomic counter, only printed at exit. About 30% of the samples in `guest_memcpy` sat on that `lock inc`.
  It is gone.
- **ATRAC9 tables.** LibAtrac9's `InitDecoder` regenerated its global tables (about 1,000 `sin`/`cos`, the
  shuffle tables, every Huffman codebook) at every decoder reset, about 330 times a second in a race. They are
  now generated once per frame size.

Together they free about 0.1 of a logical CPU. FPS rose only +0.5% (within noise): stage B paces the frame,
and the game's threads only matter through the cores they share with it.

#### Where the VkRecorder's time goes

Profiling build, about 48 FPS, `BB_B_PHASES=1`: the recorder executes 52% of the time and idles 48%. Its
command work is about 10.5 ms a frame, almost all inside the NVIDIA driver:

| Command | ms/frame | Count/frame | Each |
|---|---:|---:|---:|
| Draw (bind pipeline + draw) | 2.50 | 3,159 | 0.79 µs |
| `vkCmdPushDescriptorSetKHR` | 2.04 | 3,392 | 0.60 µs |
| Submit | 1.40 | 16 | 88 µs |
| `vkCmdPipelineBarrier2` | 1.09 | 390 | 2.8 µs |
| `vkCmdBeginRendering` | 1.02 | 244 | 4.2 µs |
| `vkCmdBindVertexBuffers2` | 0.59 | 3,039 | 0.19 µs |
| Compute bind + dispatch | 0.49 | 276 | 1.8 µs |
| `vkCmdPushConstants` | 0.36 | 3,526 | 0.10 µs |
| `vkCmdEndRendering` | 0.20 | 245 | 0.8 µs |

The recorder is not the bottleneck; cutting its work is worth an estimated 1–3% through shared cores.

#### Draw census: can consecutive draws be merged?

Cumulative levels: each row also requires everything above it. About 3,150 draws a frame:

| Consecutive draws also share… | Mean run | Draws in runs of 2+ |
|---|---:|---:|
| render pass | 25 | 97% |
| + pipeline | 3.2 | 83% |
| + textures | 2.9 | 81% |
| + buffer bindings | 1.0 | 0% |
| + push constants | 1.0 | 0% |
| + vertex/index buffers | 1.0 | 0% |
| textures + push constants (buffers ignored) | 2.9 | 80% |

Consecutive draws share everything **except their buffer bindings**: each draw's constants are a fresh copy
in the constant ring. No pair can be merged as it stands. Merging needs each draw to find its own constants
on the GPU (see [the research](#modern-draw-call-techniques-research)). The census also shows that about 69%
of pipeline binds repeat the previous one.

Largest passes per frame: 2048×4096 shadow atlas (~870 depth-only + ~190 more draws), 1920×1080 main scene
(~690 + ~245 + smaller passes), 768×512 mirror (~490 + ~150), 960×540 (~140).

## The game's own threads

`tools/cpu-perf/game-sampler.py` profiled the game's threads in the race. The figures are % of one logical
CPU (10% = 100 ms of CPU a second). The game's threads (main, FMOD mixer, four job workers, Havok) use about
2.3 logical CPUs:

| | CPU | Notes |
|---|---:|---|
| **Game code** | **~172%** | |
| Culling job: `guest+0x71ada0` (tree walk) → `guest+0x564230` (sphere against up to 17 planes) | ~30% | the only hot spot; `0x564230` is the pass-4 loop. Testing 4 planes at a time would be bit-exact on Ivy Bridge (no FMA) |
| FMOD's mixing (game code) | ~15% | |
| Everything else | ~127% | flat: the next function is 4.5%, then a long tail of 1–2% |
| **Port code under the game** | **~62%** | |
| ATRAC9 decoding (LibAtrac9, after PR 416's work) | ~15% | an exact decode cache would hit 15% → 53% of frames over the 6 s race (`BB_AJM_CENSUS`) |
| Guest `memcpy`/`memset` path | ~12% | incl. the counter removed in pass 24 |
| Camera-patch reads | ~8% | removed in pass 24 |
| Thread-sync emulation (semaphores, events) | ~5% | kernel semaphores created and closed at a high rate |
| Heap, GPU page protection, misc. | rest | |

**Conclusion:** reverse-engineering the game's code is not worth it for FPS. The game's threads are not the
bottleneck, and freeing about 0.1 CPU on them gave +0.5%. The same ceiling applies to the remaining items
(ATRAC9 cache, culling SIMD, semaphores): each is likely under 1% FPS.

## Modern draw-call techniques (research)

Most draw-call work since 2014 is engine-side (GPU-driven rendering, mesh shaders, visibility buffers,
bindless materials). It cuts draw count by restructuring the renderer, which the port cannot do: the game
decides its draws. What applies is what other translation layers did about per-draw CPU cost. The RTX 2080 Ti
on driver 591.74 exposes all of these except descriptor heaps:

| Technique | Who uses it | Our cost it attacks | Estimate |
|---|---|---|---|
| Descriptor buffers (`VK_EXT_descriptor_buffer`) | DXVK 2.7 ("significantly reduces CPU overhead"), vkd3d-proton 2.8 | `vkCmdPushDescriptorSetKHR`, 2 ms/frame on the recorder | modest FPS (the recorder is not the pacer) |
| Descriptor heaps (`VK_EXT_descriptor_heap`, 2026) | DXVK 3.0 default; descriptor buffers deprecated | the same, and bindless at little cost | needs NVIDIA driver 610+; Turing listed as experimental |
| Buffer addresses in push data | vkd3d-proton (root descriptors) | the buffer bindings, the only per-draw difference (census) | descriptor pushes drop about 3×; unlocks merging. The recompiler already has a buffer-address path (`bda_pagetable`) |
| Merging draws that differ only in constants | RPCS3 PR 15483 (constant-based instancing); Unreal auto-instancing | per-draw stage B and recorder work | the largest lever: +5–10% FPS, months of work |
| Device-generated commands (`VK_EXT_device_generated_commands`) | NVIDIA, cross-vendor since 1.3.296 | one call per run of draws; per-draw push data inside a merged run | the mechanism for merging |
| Unified image layouts + less synchronization | DXVK 3.0 | 390 barriers and 244 pass starts a frame | ~1–2 ms recorder, plus GPU |
| Copy only the constants a shader reads | RPCS3 PR 11691 ("up to ~10%" when RSX-bound) | stage A ring copies, 0.87 µs a draw | small to medium |
| Skip redundant binds | standard practice | 69% of pipeline binds repeat | ~0.5–1 ms recorder |

Lessons from the other projects:

- RPCS3's merge updated constants inside render passes, and each update split the pass: "6500 renderpasses
  per frame instead of a few dozen", a 60% loss on NVIDIA. Our per-draw constants are already in the constant
  ring before submission, so no barrier inside a pass would be needed.
- Merging saves CPU, not GPU: GPUs do not pack vertices from different draws into one wave.
- DXVK went from descriptor sets to descriptor buffers (2.7) to descriptor heaps (3.0) in about a year. A
  descriptor rework should leave room for heaps.

Sources: [RPCS3 PR 15483](https://github.com/RPCS3/rpcs3/pull/15483),
[RPCS3 PR 11691](https://github.com/RPCS3/rpcs3/pull/11691),
[DXVK 2.7](https://github.com/doitsujin/dxvk/releases/tag/v2.7),
[DXVK 3.0](https://github.com/doitsujin/dxvk/releases/tag/v3.0),
[NVIDIA: descriptor heaps](https://developer.nvidia.com/blog/streamlining-resource-binding-with-end-to-end-support-for-vulkan-descriptor-heaps/),
[Vulkan Guide: descriptor heap](https://docs.vulkan.org/guide/latest/descriptor_heap.html),
[VK_EXT_device_generated_commands](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_device_generated_commands.html),
[Khronos forum: multi-draw and waves](https://community.khronos.org/t/gpu-vertex-dispatch-for-multidrawindirect-and-or-instanced-draw-calls/77308/4).

## Experiments that were rejected

- **Reserving cores** (`BB_CORE_OWNERS=2`): −3.8% FPS, +10% CPU in pass 10b. Re-tested in pass 21 with
  stage A, stage B and both as owners (see [above](#core-reservation-re-test-pass-21)). Only stage A as owner
  raised the average, and it cost 1% lows. On 4C/8T, pinning leaves the remaining threads fighting over fewer
  cores.
- **Pass 21 copy-path variants:** deferred recorder fences (−4.6%), pooled small copies (−11%), inline
  stream copies on stage B (−2.9%), cached-memory stream buffer (tie), and a 4 KB fault window (+0.7%, worse
  lows). See the [pass 21 table](#pass-21-and-later).
- **Mirror at half rate** (`BB_MIRROR_RATE=2`): +2.5% FPS. The 768×512 pass is also the car-body reflection
  source, and reflections looked wrong in a rate-2 race. Rate 0 screenshots showed broken reflections too.
- **Scoped texture memo** (pass 3, page epochs): superseded by the range-overlap revalidation, which is
  simpler and catches the case that mattered.
- **Push-descriptor write reuse** (pass 9): −2.5% FPS. Scanning and compacting every write cost more than
  the writes it saved.
- **Longer DrawPipe spin** (`BB_PIPE_SPIN_US=200`): mixed over 2 pairs, not adopted.
- **Flat specialization fast path** (pass 23b): exact, 13% slower.
- **`ObtainBuffer` memo** (pass 23c): a clean `ObtainBuffer` call costs about 80 ns, the memo check about
  40 ns, and its ~100 KB table evicted other data from L2. Exact keys: stage B unchanged; span keys: +4%.
- **Constant ring reuse across ordering intervals** (pass 23d): 73% of copies already repeat within an
  interval and are reused; only about 7% more have the same content across intervals.
- **ATRAC9 decode cache**: not built. It would hit about half the frames by the end of the 6 s race, worth
  about 0.05 CPU on the FMOD thread, under 1% FPS (see [the game's own threads](#the-games-own-threads)).

## Switches

New and changed environment switches. Defaults are what this branch does with nothing set.

| Switch | Default | Meaning |
|---|---|---|
| `BB_RING_DEDUP` | `1` | Constant ring reuse. `0` off, `2` on with a hash check of guest memory on every reuse. |
| `BB_TEXSET_REVALIDATE` | `1` | Keep texture sets across unrelated image changes. `0` = old global invalidation. |
| `BB_ASYNC_SUBMIT` | `1` | Long-batch submits run on the VkRecorder thread. `0` = submit on DrawRec. |
| `BB_STREAM_THRESHOLD` | `0` | Pass 21: largest read-only range (bytes) copied into the stream buffer every use; larger ones go through the page-tracked arena. `16384` = shadPS4's behaviour. |
| `BB_TEX_REVALIDATE` | `0` | Pass 22: keep a T#'s resolved image across registry changes that do not touch it. Opt-in. |
| `BB_TEX_REVALIDATE_VERIFY` | unset | Profiling builds: look the image up anyway and count disagreements. |
| `BB_STREAM_REUSE` | unset | Profiling builds, with `BB_B_PHASES`: classify stream copy and arena upload bytes by content. |
| `BB_CORE_RESERVE`, `BB_CORE_OWNERS` | unset, `1` | Core reservation. Off on 4 or fewer physical cores unless `BB_CORE_RESERVE=1`. `BB_CORE_OWNERS` is a mask: 1 stage A, 2 stage B. |
| `BB_TEXSET_VERIFY` | unset | Profiling builds: re-resolve kept sets and count differences. |
| `BB_B_PHASES`, `BB_DRAW_CENSUS`, `BB_RING_STATS`, `BB_TEX_CHURN` | unset | Profiling builds: the counters above, printed once a second. `BB_B_PHASES` covers stage A as well. |
| `BB_NVTX_CAPTURE_S` | `10` | Profiling builds: length of the "capture" NVTX range from the start of measurement. |
| `BB_DLSS_MODEL` | auto | `e`/`cnn`, `k`, `l`, `m`. The launcher's "DLSS model" row sets it. |
| `BB_SPEC_RECENT` | `8` | Pass 23: keys remembered per program besides the last one (0–16). `BB_SPEC_RECENT_VERIFY=1` checks every hit. |
| `BB_CAMERA_READ_VERIFY` | unset | Pass 24: also read each camera-patch range with `ReadProcessMemory` and count differences. |
| `BB_AJM_CENSUS` | unset | ATRAC9 repeat census (any build), printed every 16,384 frames. |
| `BB_PLANE_CULL_LOOP`, `BB_PIPELINE_COLOR`, `BB_SPEC_MEMO`, `BB_FLUSH_DRAWS` | `1`, `2`, `3`, `192`/`96` | Passes 1–8 (see above). |
| `BB_TEXTURE_MEMO_SCOPE`, `BB_PUSH_DESC_REUSE` | `0` | Rejected experiments, kept for reference. |

Build options: `-DBB_NVTX=ON` (profiling ranges and counters) and `-DBB_PDB=ON` (CodeView plus PDB).

## Rebuilding the PGO profile

1. Configure an instrumented build with the release flags. For example:
   `cmake -S gpu -B out/gpu-pgo-gen -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBB_PGO=generate -DBB_PGO_DIR=<dir> -DBB_LTO=OFF "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG" "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"`
   Add `-march=`/`-mtune=` to match your release build.
2. Run the benchmark races you care about. The profile is written every 30 s. Set `LLVM_PROFILE_FILE` to
   name the files per run.
3. Merge the profiles: `llvm-profdata merge -output=<dir>/default.profdata <dir>/*.profraw`.
4. Rebuild the release (`BB_PGO=use`). Thanks to the CMake change, this recompiles everything. Check that
   the executable's hash changed.

## What is left

In order of expected value for this machine (4 cores, stage B paces the frame). The
[handoff note](cpu-perf-handoff.md) has the details and the commands.

1. **Measure before merging** (read-only, one race): extend the draw census to the shadow-atlas pass alone
   (about a third of all draws, depth-only, few or no textures, so the simplest to merge), and split the 390
   barriers a frame into pure layout transitions and real hazards.
2. **Skip redundant binds** on the recorder: about 69% of pipeline binds repeat the previous one.
3. **Unified image layouts** (`VK_KHR_unified_image_layouts`) and fewer barriers and pass breaks, as in
   DXVK 3.0.
4. **Merge draws**, starting with the shadow pass: constant buffers through buffer addresses in push data, then
   device-generated commands for each run of draws. The largest lever (+5–10% FPS) and the largest change
   (shader recompiler, stage B, recorder).
5. **Descriptor heaps**, once NVIDIA driver 610+ is solid on the GPU in use.
6. **Stage B on two threads** (resolve on one, record on the other): a structural attack on the pacing thread.
7. **Game-thread items** (ATRAC9 decode cache, culling SIMD, semaphore churn): each under 1% FPS here.

On a CPU with more cores the picture changes: re-profile first (`BB_B_PHASES=1`, the game-thread sampler),
because core sharing is what made stage A and the game's threads matter on this machine.
