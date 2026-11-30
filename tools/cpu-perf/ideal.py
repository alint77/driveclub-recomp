"""Experiment: give the game's four hot threads ideal processors on four different physical cores (a scheduler
hint, not affinity). Waits for DriveClubGame.exe, samples thread CPU for 2 s at --at seconds, then sets:
  bb:DrawRec -> CPU 4 (core 2), shadPS4:GpuCommandProcessor -> CPU 6 (core 3),
  bb:VkRecorder -> CPU 2 (core 1), the busiest unnamed thread (the guest main thread) -> CPU 0 (core 0).
  python ideal.py <out.txt> [--at 22]"""
import ctypes as c
import sys
import time
from ctypes import wintypes as w

sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import placement as pl  # noqa: E402

k = pl.k
set_ideal = pl.api('SetThreadIdealProcessorEx', w.BOOL, w.HANDLE, c.POINTER(pl.ProcessorNumber),
                   c.POINTER(pl.ProcessorNumber))
SET_INFORMATION, QUERY_INFORMATION = 0x0020, 0x0040
TARGETS = {'bb:DrawRec': 4, 'shadPS4:GpuCommandProcessor': 6, 'bb:VkRecorder': 2}

out_path = sys.argv[1]
at = float(sys.argv[sys.argv.index('--at') + 1]) if '--at' in sys.argv else 22.0
deadline = time.time() + 120
pid = None
while not pid and time.time() < deadline:
    pid = pl.find_pid()
    time.sleep(0.2)
if not pid:
    sys.exit('game did not start')
time.sleep(at)
s0 = pl.sample(pid)
time.sleep(2)
s1 = pl.sample(pid)
busy = {tid: (s1[tid][0] - s0[tid][0], s1[tid][2]) for tid in s1 if tid in s0}
unnamed = sorted(((cpu, tid) for tid, (cpu, nm) in busy.items() if not nm), reverse=True)
plan = {tid: TARGETS[nm] for tid, (cpu, nm) in busy.items() if nm in TARGETS}
if unnamed:
    plan[unnamed[0][1]] = 0
lines = []
for tid, cpu_no in plan.items():
    h = pl.open_thread(SET_INFORMATION | QUERY_INFORMATION, False, tid)
    want, prev = pl.ProcessorNumber(0, cpu_no, 0), pl.ProcessorNumber()
    ok = bool(h) and bool(set_ideal(h, c.byref(want), c.byref(prev)))
    if h:
        pl.close(h)
    lines.append(f'tid {tid:6d} {busy[tid][1] or "(unnamed, busiest)":32s} ideal {prev.number} -> {cpu_no} {"ok" if ok else "FAILED"}')
open(out_path, 'w').write('\n'.join(lines) + '\n')
