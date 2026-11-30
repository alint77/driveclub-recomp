"""Per-thread and per-CPU occupancy from an nsys SQLite export (context switches + samples)."""
import sqlite3, sys, collections

db = sqlite3.connect(sys.argv[1])
S = dict(db.execute('select id, value from StringIds'))
# Event timestamps are relative to the session start; ANALYSIS_DETAILS holds absolute times.
span = db.execute('select duration from ANALYSIS_DETAILS').fetchone()[0]
t0, t1 = 0, span
# The game process: the one with NVTX events.
gpid_game = db.execute('select globalTid >> 24 from NVTX_EVENTS limit 1').fetchone()[0]
names = {}
for name_id, gtid in db.execute('select nameId, globalTid from ThreadNames'):
    names[gtid] = S.get(name_id, '?')
procs = {gp: n for gp, n in db.execute('select globalPid, name from PROCESSES')}

# Running intervals from context switches: sched-in .. next sched-out of the same thread.
run_ns = collections.Counter()
cpu_ns = collections.defaultdict(collections.Counter)  # cpu -> tid -> ns
open_in = {}
for start, cpu, is_in, gtid in db.execute(
        'select start, cpu, isSchedIn, globalTid from SCHED_EVENTS order by start'):
    if is_in:
        open_in[gtid] = (start, cpu)
    elif gtid in open_in:
        s, c = open_in.pop(gtid)
        run_ns[gtid] += start - s
        cpu_ns[c][gtid] += start - s
for gtid, (s, c) in open_in.items():
    run_ns[gtid] += t1 - s
    cpu_ns[c][gtid] += t1 - s

samples = collections.Counter(g for (g,) in db.execute('select globalTid from COMPOSITE_EVENTS'))

def label(g):
    pid = g >> 24
    proc = 'game' if pid == gpid_game else procs.get(pid << 24, procs.get(pid, f'pid{pid}'))
    return f"{names.get(g, '(unnamed)')} [{g & 0xFFFFFF}]" if pid == gpid_game else f'<{proc}> {names.get(g, "")}'

print(f'capture {span/1e9:.2f} s; logical CPUs seen: {sorted(cpu_ns)}')
print('\n== game threads by running time (share of wall time, from context switches)')
game = [(g, ns) for g, ns in run_ns.items() if g >> 24 == gpid_game]
total_game = sum(ns for _, ns in game)
print(f'game total: {total_game/span:.2f} logical CPUs on average')
for g, ns in sorted(game, key=lambda x: -x[1])[:40]:
    print(f'{ns/span*100:6.1f}%  samples {samples[g]:7d}  {label(g)}')

print('\n== other processes on the CPUs (running time share)')
other = collections.Counter()
for g, ns in run_ns.items():
    if g >> 24 != gpid_game:
        other[procs.get((g >> 24) << 24, procs.get(g >> 24, str(g >> 24)))] += ns
for p, ns in other.most_common(12):
    print(f'{ns/span*100:6.1f}%  {p}')

print('\n== per logical CPU: busy share and top threads')
for c in sorted(cpu_ns):
    busy = sum(cpu_ns[c].values())
    top = ', '.join(f'{label(g).split(" [")[0]} {ns/span*100:.0f}%' for g, ns in cpu_ns[c].most_common(4))
    print(f'cpu{c}: busy {busy/span*100:5.1f}% | {top}')
