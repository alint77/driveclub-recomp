# CPU performance work: eight-car heavy rain on a 4-core Ivy Bridge

This branch (`perf/cpu-pass20`) is the code behind the build measured as **pass 20**, on top of `ivy-all`.
In the eight-car heavy-rain race it runs **+11% FPS** and has an **11% lower p99 frame time** compared with
the previous best local build (pass 8). The draw-recording thread is the bottleneck on this machine. Most of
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

## Contents

1. [What is on this branch](#what-is-on-this-branch)
2. [How a frame flows through the CPU](#how-a-frame-flows-through-the-cpu)
3. [Measurement method](#measurement-method)
4. [Profiling tools added](#profiling-tools-added)
5. [What the profiles showed](#what-the-profiles-showed)
6. [Changes, pass by pass](#changes-pass-by-pass)
7. [Experiments that were rejected](#experiments-that-were-rejected)
8. [Switches](#switches)
9. [Rebuilding the PGO profile](#rebuilding-the-pgo-profile)
10. [What is left](#what-is-left)

## What is on this branch

The branch has two commits on top of `ivy-all`:

1. **A merge of `perf/gpu-optimizations`** (`a53db8d`, `c38d035`). These are the dead TAA dispatch skip, the
   DriveAA pipeline work, and the SPIR-V FFMA / hardware interpolation / LegacyMul fast path. They were in the
   local build but not yet in `ivy-all`.
2. **The local CPU work.** This covers:
   - passes 1–9 (earlier local work that was never committed),
   - a DLSS model selector in the launcher,
   - passes 10–20 (this round), described below.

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
of the same core*. That slows the thread it shares the core with. Reserving cores for the hot threads made
things worse (−3.8%, below). Removing work pays; moving work rarely does. Async submit is the exception: it
moves a blocking call off the critical path rather than just moving CPU work.

## Measurement method

- **Same-binary A/B.** Each change sits behind an environment switch. One executable is raced with the
  switch off and on, alternating the order per pair (off/on, on/off, …) so slow drift favours neither.
  Every run's settings, log and result are kept.
- **Short windows.** The AI field changes from race to race, and the first 10 s of the race varied least
  between runs. Later passes use 10 s windows and 2–4 pairs. Earlier passes used 30–45 s.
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
| **Stage B cycle counters** | `gpu/shim/bbport_phase.h`, `BB_B_PHASES=1` | TSC cycles per step of each recorded draw (unpack, render state, bind buffers, bind textures, texture-set check, resolve on miss, vertex/index, pipeline bind, dynamic state, pass begin, draw emit, flush…). Prints each step's share of Stage B and µs per call once a second. Cheaper and less distorting than sampling. |
| **Draw census** | `BB_DRAW_CENSUS=1` | Draws per frame by render pass (target size and format), pipeline and texture set. Also counts runs of consecutive draws that share pass, pipeline and textures (fusion candidates). |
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

## Experiments that were rejected

- **Reserving cores** (`BB_CORE_OWNERS=2`): −3.8% FPS, +10% CPU. On 4C/8T, pinning leaves the remaining
  threads fighting over fewer cores.
- **Mirror at half rate** (`BB_MIRROR_RATE=2`): +2.5% FPS. The 768×512 pass is also the car-body reflection
  source, and reflections looked wrong in a rate-2 race. Rate 0 screenshots showed broken reflections too.
- **Scoped texture memo** (pass 3, page epochs): superseded by the range-overlap revalidation, which is
  simpler and catches the case that mattered.
- **Push-descriptor write reuse** (pass 9): −2.5% FPS. Scanning and compacting every write cost more than
  the writes it saved.
- **Longer DrawPipe spin** (`BB_PIPE_SPIN_US=200`): mixed over 2 pairs, not adopted.

## Switches

New and changed environment switches. Defaults are what this branch does with nothing set.

| Switch | Default | Meaning |
|---|---|---|
| `BB_RING_DEDUP` | `1` | Constant ring reuse. `0` off, `2` on with a hash check of guest memory on every reuse. |
| `BB_TEXSET_REVALIDATE` | `1` | Keep texture sets across unrelated image changes. `0` = old global invalidation. |
| `BB_ASYNC_SUBMIT` | `1` | Long-batch submits run on the VkRecorder thread. `0` = submit on DrawRec. |
| `BB_TEXSET_VERIFY` | unset | Profiling builds: re-resolve kept sets and count differences. |
| `BB_B_PHASES`, `BB_DRAW_CENSUS`, `BB_RING_STATS`, `BB_TEX_CHURN` | unset | Profiling builds: the counters above, printed once a second. |
| `BB_NVTX_CAPTURE_S` | `10` | Profiling builds: length of the "capture" NVTX range from the start of measurement. |
| `BB_DLSS_MODEL` | auto | `e`/`cnn`, `k`, `l`, `m`. The launcher's "DLSS model" row sets it. |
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

Roughly in order of size, all inside Stage B:

- **Compute dispatches**: about 10% of Stage B, about 5 µs each.
- **Vertex/index setup**: about 9.5%.
- **Texture binding hit path**: about 7%. Every draw re-hashes its descriptors to find its set.
- **About 210 full texture resolves per frame** that the set memo cannot take, mostly image-writing compute.
  These are about 5.5%.
- **Draw count**: fusing consecutive compatible draws, like fusing kernels. Runs average only 2.6 draws, so
  this needs the per-draw costs gone first.
