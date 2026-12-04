# CPU profile on Linux: Ryzen 5 5600 + RTX 5060 Ti (2026-12-04)

Follow-up to [cpu-perf-handoff.md](cpu-perf-handoff.md) on new hardware: a VM with 11 vCPUs of a Ryzen 5 5600
(exclusive), RTX 5060 Ti, NVIDIA 580.95.05, Ubuntu 22.04. Build: this branch, `build-linux.sh` with clang-19,
`BB_EXTRA_FLAGS="-march=native -ftls-model=initial-exec"`, LTO, PGO.

Benchmark: the eight-car heavy-rain race, 6 s from the start, 1080p output, DLSS preset K Quality
(1280x720 -> 1920x1080), uncapped (`BB_FPS_LIMIT=1000`, Immediate present).

> **Correction (same day):** every run below had a Moonlight stream connected (Sunshine capturing and encoding the
> game). With the stream disconnected the same benchmark runs at ~97 FPS instead of ~70 (old-profile PGO build,
> 2 runs each), so the absolute FPS and the per-thread loads below are those of a streamed session; the A/B
> differences (each pair raced under the same condition) stand. PGO on vs off, no stream: 97.7 vs 89.4 FPS (+9%).
> Benchmark with the stream disconnected. The cost came from Sunshine's x11 capture (frames copied through system
> memory); with `capture = nvfbc` a connected stream costs ~4% (~94 FPS).

## Where the time goes (release build, no instrumentation)

68.9 FPS (14.5 ms/frame); the process uses 4.66 CPUs of 11; GPU about 64% busy.

| Thread | CPU % | Note |
|---|---:|---|
| bb:DrawRec (stage B) | 82 | about a quarter of it is the idle spin in `DrawPipe::Run` |
| shadPS4:GpuComm (stage A) | 70 | plus blocking waits on stage B: busy or waiting ~97% of wall time |
| driveclub-probe (game main) | 56 | stage A never waits for the guest ("wait for guest" 0.9%) |
| bb:VkRecorder | 56 | ~70% of its samples are inside the NVIDIA driver |
| TBB Worker x4 | 37 each | game jobs |

Stage A sets the frame rate, but A, B and the recorder each need about 9-10 ms of a 14.5 ms frame: a balanced
three-stage chain with about six idle vCPUs. Both stages handle about 3,200 draws per frame.

## Stage A waits on stage B (nsys, NVTX profiling build)

`WaitQueuedMemoryWrites` -> `DrawPipe::WaitFor`: 92 waits/frame, 3.44 ms/frame (20% of stage A, profiling build).
Median 2.8 us; the waits over 200 us (3.8/frame) carry 61% of the time, and stage B is busy 91% during them
(stage A ran ahead and has to let B catch up). By the queued write (NVTX payload of the wait, profiling builds):

| Task | waits/frame | ms/frame | of which > 200 us |
|---|---:|---:|---:|
| WriteData | 13.8 | 1.61 | 1.15 |
| DmaData (graphics) | 10.0 | 1.05 | 0.59 |
| compute ReleaseMem | 68.0 | 0.58 | 0.20 |

Ceiling test (a throwaway build that skipped the wait; not exact, not committed): +3.65 +- 0.39 FPS (+5.3%,
3 pairs). With stage A unblocked, stage B becomes the limit.

## Work per stage (BB_B_PHASES, race window, share of the stage's wall time)

- **Stage A:** draw 54% (pipeline lookup 21%, post draw 28%, of which ring copies 18%, filters 7%), pipeline stages
  18% (spec memo 12%), registers 5.5%. perf: `Rasterizer::Draw`, `PipelineCache::GetProgram` (23% of A's self
  time), libc memcpy.
- **Stage B:** draw 46% (bind resources 18%: textures 12.5%, buffers 4.6%; vertex/index 11%; ob sync 4.6%;
  pipeline bind 3.5%), dispatch 12% (compute bind resources 10%), task packets 5%.

## Experiments

| Change | Result |
|---|---|
| Stage B spin off (`BB_PIPE_SPIN_US=0`) vs default 200 us | 68.9 vs 68.7 FPS: no difference |
| Skip stage A's memory-write wait (ceiling, not exact) | +5.3% |
| PGO retrained on this CPU (45 s race, DLSS K) vs the old profile | -0.50 +- 0.98 FPS (5 pairs): no difference |

## What is left, on this machine

1. **Parallelism:** split stage B over two threads, or move pipeline selection off stage A. Every stage is near the
   frame time and six vCPUs are idle.
2. **Range-aware memory waits:** stage A waits only if a queued WriteData/DmaData range overlaps what the selection
   reads. Worth at most +5% alone, more together with (1).
3. **Per-draw cost:** skip redundant pipeline binds on the recorder (driver time), stage A ring copies and lookups,
   stage B texture binds.
4. **Draw merging** (shadow pass first): the long-term lever.

## Profiling on Linux

- Profiling build: configure a second build folder with `-DBB_NVTX=ON` and run the game with
  `LD_LIBRARY_PATH` pointing at it. `bbport_phase.h` now takes the module base from `__ehdr_start` on ELF
  (`__ImageBase` exists only on PE: the profiling library did not load).
- Nsight Systems 2026.5: `-t nvtx` works; `-t vulkan` crashes the game at device creation. Context switches need
  `kernel.perf_event_paranoid` <= 1 and were still unavailable in this VM (no usable timestamp counter).
- PGO training: the benchmark ends through `_exit`, which skips the profile write at exit. Set `BB_PGO_WRITE_S=2`
  (generate builds only; default 30) so the end of a timed race is in the profile.
- Counters (`BB_B_PHASES`) cost about 15% FPS and perf sampling at 3 kHz about 15%: use them for shares only.
