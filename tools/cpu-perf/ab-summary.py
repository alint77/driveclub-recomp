"""Summarize an ab-pairs.ps1 A/B: per pair FPS, p99, max, 1% low and estimated process CPU-ms/frame.

CPU-ms/frame: thread-cpu.py's per-interval kernel+user time of all threads, summed over the last
`seconds` of complete intervals (the measurement ends the process), per second, divided by the run's FPS.
Usage: python ab-summary.py <prefix> [pairs]
"""
import csv, pathlib, re, statistics, sys

RUNS = pathlib.Path(__file__).resolve().parent / 'runs'
prefix = sys.argv[1]
pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def result(run):
    text = (run / 'result.txt').read_text(encoding='utf-8')
    vals = dict(re.findall(r'(\w+)=([\d.]+)', text.splitlines()[0]))
    r = {k: float(vals[k]) for k in ('avg_fps', 'p99_ms', 'max_ms', 'low1_fps', 'seconds')}
    for k in ('slow25', 'slow33', 'slow50'):  # frames over 25/33/50 ms (newer runs only)
        r[k] = float(vals[k]) if k in vals else float('nan')
    return r


def cpu_ms_per_frame(run, seconds, fps):
    rows = list(csv.DictReader(open(run / 'thread_cpu.csv', encoding='utf-8')))
    by_t = {}
    for r in rows:
        t = float(r['elapsed_s'])
        a = by_t.setdefault(t, [float(r['interval_s']), 0.0])
        a[1] += float(r['kernel_ms']) + float(r['user_ms'])
    times = sorted(by_t)
    end = times[-1]
    win = [by_t[t] for t in times if t > end - seconds]
    cpu_ms = sum(c for _, c in win)
    span = sum(i for i, _ in win)
    return cpu_ms / span / fps, cpu_ms / span / 1000  # ms per frame, logical CPUs


rows = []
for p in range(1, pairs + 1):
    pair = {}
    for side in ('off', 'on'):
        run = RUNS / f'{prefix}-{side}-{p:02d}'
        r = result(run)
        r['cpu_ms'], r['cpus'] = cpu_ms_per_frame(run, r['seconds'], r['avg_fps'])
        log = (run / 'game.log').read_text(encoding='utf-8', errors='replace')
        r['clean'] = 'Benchmark: done, exiting' in log
        pair[side] = r
    rows.append(pair)

print(f'{"pair":>4} | {"FPS off":>8} {"FPS on":>8} {"d%":>6} | {"p99 off":>8} {"p99 on":>8} | {"max off":>8} {"max on":>8} | '
      f'{"1%lo off":>8} {"1%lo on":>8} | {"CPUms off":>9} {"CPUms on":>9} | clean')
for i, pr in enumerate(rows, 1):
    a, b = pr['off'], pr['on']
    print(f'{i:>4} | {a["avg_fps"]:8.2f} {b["avg_fps"]:8.2f} {(b["avg_fps"] / a["avg_fps"] - 1) * 100:+6.2f} | '
          f'{a["p99_ms"]:8.2f} {b["p99_ms"]:8.2f} | {a["max_ms"]:8.2f} {b["max_ms"]:8.2f} | '
          f'{a["low1_fps"]:8.2f} {b["low1_fps"]:8.2f} | {a["cpu_ms"]:9.2f} {b["cpu_ms"]:9.2f} | {a["clean"] and b["clean"]}')
print(f'{"pair":>4} | slow frames off (>25/>33/>50 ms) | on')
for i, pr in enumerate(rows, 1):
    a, b = pr['off'], pr['on']
    print(f'{i:>4} | {a["slow25"]:5.0f} {a["slow33"]:4.0f} {a["slow50"]:4.0f}               | '
          f'{b["slow25"]:5.0f} {b["slow33"]:4.0f} {b["slow50"]:4.0f}')
for key, name in (('avg_fps', 'FPS'), ('p99_ms', 'p99 ms'), ('max_ms', 'max ms'), ('low1_fps', '1% low FPS'),
                  ('slow25', 'frames >25 ms'), ('slow33', 'frames >33 ms'), ('slow50', 'frames >50 ms'),
                  ('cpu_ms', 'CPU-ms/frame'), ('cpus', 'logical CPUs')):
    off = [pr['off'][key] for pr in rows]
    on = [pr['on'][key] for pr in rows]
    if any(v != v for v in off + on):  # nan: field missing in these runs
        continue
    wins = sum((b > a) if key in ('avg_fps', 'low1_fps') else (b < a) for a, b in zip(off, on))
    print(f'{name:>14}: mean {statistics.mean(off):7.2f} -> {statistics.mean(on):7.2f} '
          f'({(statistics.mean(on) / statistics.mean(off) - 1) * 100 if statistics.mean(off) else 0:+.2f}%), median {statistics.median(off):7.2f} -> '
          f'{statistics.median(on):7.2f}, better in {wins}/{len(rows)} pairs')
