"""Stage B phase counters (BB_B_PHASES) compared between groups of runs.
  python phase-compare.py "<name>=run1,run2" "<name>=run3,run4" [--windows 9] [--stage A]
Uses the last N one-second reports of each run (the race), averages per run, then over the runs of a group.
For each phase: microseconds per call, calls per second, and microseconds of stage B time per frame."""
import re, statistics, sys, pathlib

RUNS = pathlib.Path(__file__).resolve().parent / 'runs'
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith('--') and sys.argv[i - 1] not in ('--windows', '--stage')]
stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in sys.argv else 'B'
nwin = int(sys.argv[sys.argv.index('--windows') + 1]) if '--windows' in sys.argv else 9
PAT = re.compile(r'(?:: | \| )(\s*)([a-z/ ()]+?) ([\d.]+)% ([\d.]+)us')


def parse(run):
    lines = [l for l in (RUNS / run / 'game.log').read_text(encoding='utf-8', errors='replace').splitlines() if (stage + ' phases (') in l]
    lines = lines[-nwin - 1:-1]  # drop the last (partial) window
    fps = float(re.search(r'avg_fps=([\d.]+)', (RUNS / run / 'result.txt').read_text()).group(1))
    per = {}
    order = []
    for l in lines:
        for indent, name, share, us in PAT.findall(l):
            name = name.strip()
            if name not in per:
                per[name] = []
                order.append((name, len(indent)))
            share, us = float(share) / 100, float(us)
            per[name].append((share, us, share / (us * 1e-6) if us else 0))
    out = {n: tuple(statistics.mean(x[i] for x in v) for i in range(3)) for n, v in per.items()}
    return out, order, fps


groups = []
for a in args:
    name, runs = a.split('=', 1)
    parsed = [parse(r) for r in runs.split(',')]
    order = parsed[0][1]
    fps = statistics.mean(p[2] for p in parsed)
    merged = {n: tuple(statistics.mean(p[0][n][i] for p in parsed if n in p[0]) for i in range(3)) for n, _ in order}
    groups.append((name, merged, order, fps))

base = groups[0]
print('groups: ' + ' | '.join(f'{g[0]} ({g[3]:.1f} FPS)' for g in groups))
hdr = f'{"phase":30s}' + ''.join(f'{"us/call":>9s}{"calls/fr":>9s}{"us/frame":>9s}' for _ in groups) + '   us/call change'
print(hdr)
for name, indent in base[2]:
    row = f'{" " * (indent // 2)}{name:{30 - indent // 2}s}'
    vals = []
    for g in groups:
        share, us, cps = g[1].get(name, (0, 0, 0))
        calls_per_frame = cps / g[3]
        vals.append((us, calls_per_frame, us * calls_per_frame))
        row += f'{us:9.2f}{calls_per_frame:9.0f}{us * calls_per_frame:9.0f}'
    changes = '  '.join(f'{(v[0] / vals[0][0] - 1) * 100:+6.1f}%' if vals[0][0] else '   n/a' for v in vals[1:])
    print(row + '   ' + changes)
