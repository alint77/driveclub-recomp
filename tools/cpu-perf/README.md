# CPU performance tools

The benchmark and profiling scripts behind [docs/cpu-performance.md](../../docs/cpu-performance.md). They
expect to live in `<workspace>/cpu-perf`, next to the build tree and the launcher's install; see
[the handoff note](../../docs/cpu-perf-handoff.md) for the layout, the toolchain and the method.

Python scripts run with any Python 3 (the MSYS2 clang64 one was used). PowerShell scripts are Windows
PowerShell 5.1. Results go to `<workspace>/cpu-perf/runs/<label>/` (`result.txt`, `settings.txt`, `game.log`).

## Benchmark

| Script | What it does |
|---|---|
| `bench.py <label> [--exe path] [--set NAME=VALUE]` | One benchmark race (eight-car heavy rain, Canada Road Circuit, Ferrari 458, 18:00), first 6 s from the race start, with a separate user directory. Game dumps are read from `GAME` (edit the constant). |
| `ab-pairs.ps1`, `ab-summary.py` | Same-binary A/B: N alternating pairs with one `BB_` switch off/on, and their summary. |
| `ab-exes.ps1`, `ab-exes-summary.py` | Several executables, order rotated each round, and their summary. |
| `release-ab.ps1`, `build-and-run.ps1`, `build-both.ps1` | Build the release and/or profiling build, stage it, run benchmarks. |
| `ship-check.ps1` | Release rebuild with the current PGO profile, smoke race, then a comparison. |
| `pgo-refresh.ps1` | Fresh PGO profile: instrumented build, three training races, merge. |
| `visual-capture.ps1` | Windowed race with screenshots, for visual checks. |
| `ring-chain.ps1`, `pass12-chain.ps1` | Examples of a full pass chain: build, verify mode to zero mismatches, then A/B. |

## Profiling

| Script | What it does |
|---|---|
| `phase-compare.py [--stage A]` | Compares the `BB_B_PHASES` stage B (or stage A) phase lines between groups of runs. |
| `rec-cmds.py <run>` | VkRecorder time per command type, named from the profiling build's PDB. |
| `task-names.py` | Names the `B tasks` offsets of a `BB_B_PHASES` run. |
| `game-sampler.py <label>` + `game-profile.py <label> [--who text]` | Sampler for the game's own threads (run next to `bench.py <label>`), and its report: game functions exclusive and inclusive, port functions, system calls, call chains. |
| `thread-cpu.py`, `placement.py`, `placement-race.py`, `measure-app-cpu.ps1` | Per-thread CPU use and the processors the scheduler prefers. |
| `ideal.py` | Experiment: ideal processors for the hot threads. |
| `asm-lines.py` | Instructions per source line from `llvm-objdump -d -l`. |
| `nsys-capture.ps1`, `nsys-task/` | Nsight Systems captures through an elevated scheduled task (install once with `nsys-task/install.ps1`, elevated). |
| `nsys-analysis/*.py` | Reports from an `nsys export --type sqlite`: NVTX totals, sample attribution, hot lines, per-thread occupancy, hyperthread sibling load, Gantt data. |
