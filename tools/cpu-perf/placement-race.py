"""Per-thread CPU use inside the measured race: waits for the benchmark's racing marker in runs/<label>/game.log,
then samples every thread of DriveClubGame.exe for --window seconds (default 5). Read-only (thread query rights).
  python placement-race.py <label> [--window 5] [--delay 0.5]
Run it next to `bench.py <label> ...` (same label). Writes runs/<label>.threads.txt."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent
label = sys.argv[1]
window = float(sys.argv[sys.argv.index('--window') + 1]) if '--window' in sys.argv else 5.0
delay = float(sys.argv[sys.argv.index('--delay') + 1]) if '--delay' in sys.argv else 0.5
log = ROOT / 'runs' / label / 'game.log'
deadline = time.time() + 300
while time.time() < deadline:
    if log.exists() and 'Benchmark: racing at' in log.read_text(encoding='utf-8', errors='replace'):
        break
    time.sleep(0.25)
else:
    sys.exit('no race start')
pid = pl.find_pid()
if not pid:
    sys.exit('no game process')
time.sleep(delay)
a = pl.sample(pid)
t0 = time.time()
time.sleep(window)
b = pl.sample(pid)
secs = time.time() - t0
rows = []
for tid, (cpu, ideal, name) in b.items():
    if tid in a:
        busy = (cpu - a[tid][0]) / 1e7 / secs
        if busy >= 0.03:
            rows.append((busy, tid, ideal, name))
rows.sort(reverse=True)
total = sum(r[0] for r in rows)
lines = [f'{busy * 100:6.1f}% tid {tid:6d} ideal cpu {ideal} (core {ideal // 2}) {name}' for busy, tid, ideal, name in rows]
lines.append(f'total of threads >= 3%: {total * 100:.0f}% ({total:.2f} logical CPUs) over {secs:.1f} s')
(ROOT / 'runs' / f'{label}.threads.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
