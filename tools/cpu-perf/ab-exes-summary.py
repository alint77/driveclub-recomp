"""Summary of an ab-exes.ps1 comparison: per variant, each round and the means.
Usage: python ab-exes-summary.py <prefix> <name;name;...> <rounds>"""
import importlib.util, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('abs', HERE / 'ab-summary.py')
# Reuse the result/CPU parsing of ab-summary.py without running its report.
src = (HERE / 'ab-summary.py').read_text(encoding='utf-8').split('\nrows = []')[0]
ns = {'__file__': str(HERE / 'ab-summary.py'), '__name__': 'abs'}
sys_argv = sys.argv
sys.argv = [sys.argv[0], 'x', '1']
exec(compile(src, 'ab-summary.py', 'exec'), ns)
sys.argv = sys_argv
result, cpu_ms_per_frame, RUNS = ns['result'], ns['cpu_ms_per_frame'], ns['RUNS']

prefix, names, rounds = sys.argv[1], sys.argv[2].split(';'), int(sys.argv[3])
data = {n: [] for n in names}
for n in names:
    for r in range(1, rounds + 1):
        run = RUNS / f'{prefix}-{n}-{r:02d}'
        try:
            v = result(run)
        except FileNotFoundError:
            continue
        v['cpu_ms'], v['cpus'] = cpu_ms_per_frame(run, v['seconds'], v['avg_fps'])
        v['clean'] = 'Benchmark: done, exiting' in (run / 'game.log').read_text(encoding='utf-8', errors='replace')
        data[n].append(v)
keys = (('avg_fps', 'FPS'), ('p99_ms', 'p99 ms'), ('max_ms', 'max ms'), ('low1_fps', '1% low'), ('slow25', '>25ms'),
        ('slow33', '>33ms'), ('cpu_ms', 'CPU ms/f'))
print(f'{"variant":>10} {"round":>5} ' + ' '.join(f'{label:>9}' for _, label in keys) + '  clean')
for n in names:
    for r, v in enumerate(data[n], 1):
        print(f'{n:>10} {r:>5} ' + ' '.join(f'{v[k]:9.2f}' for k, _ in keys) + f'  {v["clean"]}')
print()
base = names[0]
for n in names:
    rows = data[n]
    if not rows:
        continue
    means = {k: statistics.mean(v[k] for v in rows) for k, _ in keys}
    b = statistics.mean(v['avg_fps'] for v in data[base]) if data[base] else float('nan')
    print(f'{n:>10} mean ' + ' '.join(f'{means[k]:9.2f}' for k, _ in keys) +
          f'   FPS vs {base}: {(means["avg_fps"] / b - 1) * 100:+.1f}%')
