# CPU performance work: handoff

How to pick up the CPU performance work on another machine. What was done and why is in
[cpu-performance.md](cpu-performance.md); this note covers where everything is, how to rebuild and measure,
and what to do next. State as of 2026-11-30.

## Where things are

- **Code:** branch `perf/cpu-pass21` of this fork. It sits on `ivy-all`, with `perf/gpu-optimizations` merged
  in, and includes the work of upstream PR 416 (`perf/cpu-optimizations`, the LibAtrac9 and rasterizer
  optimizations). Commits after `ivy-all`:
  - merge of `perf/gpu-optimizations`;
  - `a75150f`: passes 10–20 (constant ring reuse, texture-set revalidation, async submit, profiling tools);
  - `2d9c972`: pass 21 (stream copies through the arena), stage A counters, launcher DLSS DLL selection;
  - the commit adding this note: passes 23–25, recorder counters, the deeper draw census, the ATRAC9 census
    and `tools/cpu-perf`.
- **Tools:** [`tools/cpu-perf`](../tools/cpu-perf/README.md), the scripts used for every measurement.
- **Not in git** (kept in the owner's private backup): the local PGO profile (`pgo-ivy/`), the deployed
  executable, all benchmark result files, and the working notes of the assistant sessions.

## Workspace layout

The scripts locate everything from their own folder:

```
<workspace>/
  driveclub-recomp/   this repository (or a build tree): out/gpu = release, out/gpu-profile = profiling
  cpu-perf/           tools/cpu-perf copied here; runs/<label>/ holds each benchmark run
  play-ivy/           the launcher's install: runtime/ (DriveClubGame.exe and DLLs), data/prep, data/user
```

- **Game dumps:** `bench.py` reads the 1.28 update and the base game from `GAME = C:\Games\DRIVECLUB`
  (`update/` and `game/`). Edit the constant if they live elsewhere. The dumps are only read.
- **play-ivy:** install the release zip there and let the launcher prepare the game once (`data/prep`). Then
  replace `runtime/DriveClubGame.exe` with your own build.
- Until now the build tree was a separate folder, not a git checkout, and changed files were copied into the
  checkout before committing. On a new machine, building straight from the checkout is simpler.

## Toolchain and builds

The toolchain is MSYS2 clang64, Ninja and CMake, as in [BUILDING.md](../BUILDING.md). The two build folders
were configured like this (from `CMakeCache.txt`, run from the repository root):

```
cmake -S gpu -B out/gpu -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBB_LTO=ON ^
  -DBB_PGO=use -DBB_PGO_DIR=<workspace>/driveclub-recomp/pgo-ivy ^
  "-DCMAKE_C_FLAGS=-ffile-prefix-map=<workspace>/driveclub-recomp=. -march=ivybridge -mtune=ivybridge" ^
  "-DCMAKE_CXX_FLAGS=-ffile-prefix-map=<workspace>/driveclub-recomp=. -march=ivybridge -mtune=ivybridge" ^
  "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG" "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"
cmake --build out/gpu --target DriveClubGame --parallel 6
```

The profiling build (`out/gpu-profile`) uses the same command plus `-DBB_NVTX=ON -DBB_PDB=ON`.

- **New CPU:** replace `-march=ivybridge -mtune=ivybridge` with the new CPU (for example `-march=native`, or
  `x86-64-v3` for a build others can run).
- **PGO:** `pgo-ivy/default.profdata` is in the private backup. It may not match a build for another CPU or
  path layout: Clang then warns about profile hash mismatches for many functions. In that case make a new
  profile (`tools/cpu-perf/pgo-refresh.ps1`, or [Rebuilding the PGO profile](cpu-performance.md#rebuilding-the-pgo-profile)).
  The repository's `pgo/default.profdata` is upstream's profile, not this one.
- **Deploying:** copy `out/gpu/DriveClubGame.exe` into `play-ivy/runtime`, keeping the old one as
  `DriveClubGame.pre-passNN-<hash>.exe`, and run one `bench.py` race with the deployed copy as a smoke test.

## Measuring

- **One run:** `python bench.py <label> [--exe path] [--set BB_X=1]`, from `<workspace>/cpu-perf`. It races
  the eight-car heavy-rain race and measures the first 6 s from the race start (warm-up 0). Later the cars'
  routes diverge between runs and the results split into two clusters.
- **A/B:** alternate the variants (a1 b1 a2 b2 …): 2 pairs for large effects, 3 for about 2%, 5 or more for
  about 1%. Run-to-run noise is about ±1.5 FPS and day-to-day drift about ±1 FPS, so compare only builds raced
  in the same A/B, as paired differences with a standard error.
- **Nothing else running:** never compile during a race.
- **Exactness:** every reuse or shortcut gets a switch and a verify mode that does the full work and
  compares. It must reach zero mismatches before it becomes the default.
- **New machine, new baseline:** all numbers in the docs are from an i7-3770 (4 cores / 8 threads),
  DDR3-1600 CL9 and an RTX 2080 Ti on driver 591.74. Re-measure the deployed build first. Memory timings alone
  moved results by 10% on that machine.

## Profiling

- **Phase counters:** profiling build with `BB_B_PHASES=1` prints `A phases` / `B phases` / `R phases` and
  count lines once a second. Compare runs with `phase-compare.py` (`--stage A` for stage A), and name recorder
  commands with `rec-cmds.py`.
- **Censuses:** `BB_DRAW_CENSUS=1` (draw runs and merge candidates), `BB_RING_STATS=1`, `BB_TEX_CHURN=1`,
  `BB_AJM_CENSUS=1` (ATRAC9 repeats).
- **Game threads:** start `game-sampler.py <label>` next to `bench.py <label>` (it waits for the race to
  start), then `game-profile.py <label>`; add `--who <function>` for call chains.
- **Nsight Systems:** NVTX-only captures give honest timings. CPU-sampling captures on Windows also trace
  every context switch, cost about 13% FPS and inflate syscall-heavy threads; use them only to ask "which
  function". Sampling needs administrator rights: install the scheduled task once with
  `tools/cpu-perf/nsys-task/install.ps1` (elevated) and capture with `nsys-capture.ps1`.
- **Sampler pitfalls found the hard way:**
  - run it at high priority, or it misses the job bursts that fill every CPU;
  - read the game's code and module list before the race ends, since the game exits right after;
  - count samples sitting on a wait as idle instead of weighting them by cycles.

## Results on the old machine

| Build | What | FPS (6 s window) |
|---|---|---:|
| Pass 20 | constant ring reuse, texture-set revalidation, async submit, fresh PGO | 61.6 |
| Pass 21 | stream copies through the page-tracked arena | 63.7 |
| Pass 23 | + remembered specialization keys | 62.4–63.1 |
| **Pass 25 (deployed)** | + direct camera reads, no memory-op counter, ATRAC9 tables once | 62.7–63.0 |

Passes 23–25 are exact and remove about 0.1 of a CPU, but within noise in FPS. On that machine stage B (the
`bb:DrawRec` thread) set the frame rate. It was about 90% busy, with stage A and the recorder close behind,
all on 4 cores shared with the game's own threads (about 2.3 CPUs).

## What to do next

In order of expected value on a 4-core CPU (details in
[What is left](cpu-performance.md#what-is-left) and [the research](cpu-performance.md#modern-draw-call-techniques-research)):

1. **Measure before merging** (one profiling race, nothing changed):
   - extend `DrawCensus` in `vk_rasterizer.cpp` to report its levels per render pass, to see whether the
     2048×4096 shadow-atlas draws (about a third of all draws, depth-only) differ only in constant buffers;
   - count the recorder's barriers by kind (pure layout transition vs real hazard).
2. **Skip redundant binds** on the recorder: about 69% of pipeline binds repeat the previous one.
3. **Unified image layouts and fewer barriers and pass breaks**, as DXVK 3.0 does.
4. **Merge draws, starting with the shadow pass:** constant buffers through buffer addresses in push data
   (the recompiler already has a buffer-address path, `bda_pagetable`), then `VK_EXT_device_generated_commands`
   for each run of draws. Estimated +5–10% FPS, months of work.
5. **Descriptor heaps** once NVIDIA driver 610+ is solid on the GPU in use.
6. **Stage B split over two threads.**

**On a CPU with more cores, re-profile first.** The bottleneck may move, and core sharing is what made
stage A and the game's threads matter here.

## Working rules that paid off

- Treat earlier measurements and claims, including the docs, as things to re-verify. Several "measured
  slower" claims and one design pitch did not hold up.
- Prefer exact memory-for-time trades: caches keyed so that equal keys provably give equal results, each
  with a verify mode.
- A change that saves CPU on a thread that is not the bottleneck pays off only through shared cores. Check
  which thread paces the frame before estimating a gain.
