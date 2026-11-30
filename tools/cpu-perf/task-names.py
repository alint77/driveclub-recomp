"""Names for the "B tasks" offsets of a BB_B_PHASES run: averages the in-race seconds per task function
and maps each offset (from the image base) to the enclosing symbol of the executable.
  python task-names.py <run> [exe] [--windows 5]"""
import bisect
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
run = sys.argv[1]
exe = next((a for a in sys.argv[2:] if a.lower().endswith('.exe')),
           str(Path(__file__).resolve().parents[1] / 'driveclub-recomp/out/gpu-profile/DriveClubGame.exe'))
nwin = int(sys.argv[sys.argv.index('--windows') + 1]) if '--windows' in sys.argv else 5
lines = [l for l in (ROOT / 'runs' / run / 'game.log').read_text(encoding='utf-8', errors='replace').splitlines()
         if l.startswith('B tasks')]
lines = lines[-nwin - 1:-1]
acc = {}
for l in lines:
    for off, us_s, calls_s, us in re.findall(r' ([0-9a-f]+) ([\d.]+)us/s (\d+)/s ([\d.]+)us', l):
        a = acc.setdefault(int(off, 16), [0.0, 0.0])
        a[0] += float(us_s) / len(lines)
        a[1] += float(calls_s) / len(lines)
nm = subprocess.run([r'C:\msys64\clang64\bin\llvm-nm.exe', '--numeric-sort', '--demangle', exe],
                    capture_output=True, text=True).stdout
syms = []
for l in nm.splitlines():
    p = l.split(' ', 2)
    if len(p) == 3 and p[1] in 'tT':
        syms.append((int(p[0], 16), p[2]))
addrs = [s[0] for s in syms]
fps = re.search(r'avg_fps=([\d.]+)', (ROOT / 'runs' / run / 'result.txt').read_text()).group(1)
print(f'{run}: {fps} FPS, mean of {len(lines)} in-race seconds')
print(f'{"us/s":>8} {"calls/s":>8} {"us/call":>8}  function')
for off, (us_s, calls_s) in sorted(acc.items(), key=lambda kv: -kv[1][0]):
    i = bisect.bisect_right(addrs, 0x140000000 + off) - 1
    name = syms[i][1] if i >= 0 else '?'
    print(f'{us_s:8.0f} {calls_s:8.0f} {us_s / calls_s if calls_s else 0:8.2f}  {name[:150]}')
