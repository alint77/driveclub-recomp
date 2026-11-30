"""VkRecorder command breakdown (BB_B_PHASES, profiling build with PDB): averages the "R cmds" lines of a run and
names each command type (its thunk) with llvm-symbolizer.
  python rec-cmds.py <run> [--windows 5] [--top 30] [--exe path]"""
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
run = sys.argv[1]
nwin = int(sys.argv[sys.argv.index('--windows') + 1]) if '--windows' in sys.argv else 5
top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 30
exe = sys.argv[sys.argv.index('--exe') + 1] if '--exe' in sys.argv else str(
    ROOT.parent / 'driveclub-recomp' / 'out' / 'gpu-profile' / 'DriveClubGame.exe')
BASE = 0x140000000

log = (ROOT / 'runs' / run / 'game.log').read_text(encoding='utf-8', errors='replace').splitlines()
lines = [l for l in log if l.startswith('R cmds (')][-nwin - 1:-1]
fps = float(re.search(r'avg_fps=([\d.]+)', (ROOT / 'runs' / run / 'result.txt').read_text()).group(1))
us_per_s = defaultdict(float)
calls_per_s = defaultdict(float)
for l in lines:
    for off, us, calls in re.findall(r' ([0-9a-f]+) (\d+)us/s (\d+)/s', l):
        us_per_s[off] += float(us) / len(lines)
        calls_per_s[off] += float(calls) / len(lines)
rows = sorted(us_per_s, key=lambda k: -us_per_s[k])
total = sum(us_per_s.values())
addrs = '\n'.join(hex(BASE + int(o, 16)) for o in rows[:top])
out = subprocess.run(['llvm-symbolizer', '--obj=' + exe, '--functions=linkage', '--demangle', '--no-inlines'],
                     input=addrs, capture_output=True, text=True).stdout
blocks = [b.strip().splitlines() for b in out.strip().split('\n\n')]
print(f'{run}: {fps:.1f} FPS, {len(lines)} windows; all commands {total / 1000:.1f} ms/s = {total / fps:.0f} us/frame')
print(f'{"us/frame":>9} {"share":>6} {"calls/fr":>9} {"us/call":>8}  command')
for i, off in enumerate(rows[:top]):
    name = blocks[i][0] if i < len(blocks) and blocks[i] else '?'
    loc = blocks[i][1] if i < len(blocks) and len(blocks[i]) > 1 else ''
    m = re.search(r'([\w/\\.]+\.(?:cpp|h)):(\d+)', loc)
    where = f'{Path(m.group(1)).name}:{m.group(2)}' if m else ''
    name = re.sub(r'\(.*', '', name)[-90:]
    print(f'{us_per_s[off] / fps:9.0f} {us_per_s[off] / total * 100:5.1f}% {calls_per_s[off] / fps:9.0f} '
          f'{us_per_s[off] / max(calls_per_s[off], 1) :8.3f}  {where:28s} {name}')
