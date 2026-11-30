"""For chosen threads: share of their running time during which the hyperthread sibling CPU (cpu ^ 1) was busy,
and with which threads. From an nsys export with context-switch data (SCHED_EVENTS)."""
import bisect, collections, sqlite3, sys

db = sqlite3.connect(sys.argv[1])
want = sys.argv[2:] or ['bb:DrawRec', 'shadPS4:GpuCommandProcessor', 'bb:VkRecorder']
S = dict(db.execute('select id, value from StringIds'))
names = {g: S.get(n, '?') for n, g in db.execute('select nameId, globalTid from ThreadNames')}
game_pid = db.execute('select globalTid >> 24 from NVTX_EVENTS limit 1').fetchone()[0]
span = db.execute('select duration from ANALYSIS_DETAILS').fetchone()[0]

# Per-CPU occupancy intervals (start, end, tid), from switch-in to the thread's next switch-out.
per_cpu = collections.defaultdict(list)
open_in = {}
for t, cpu, is_in, g in db.execute('select start, cpu, isSchedIn, globalTid from SCHED_EVENTS order by start'):
    if is_in:
        open_in[g] = (t, cpu)
    elif g in open_in:
        s, c = open_in.pop(g)
        if t > s:
            per_cpu[c].append((s, t, g))
for iv in per_cpu.values():
    iv.sort()
starts = {c: [a for a, _, _ in iv] for c, iv in per_cpu.items()}


def label(g):
    if g >> 24 != game_pid:
        return '(other process)'
    n = names.get(g, '(unnamed guest)')
    return 'TBB Worker' if n == 'TBB Worker' else ('Havok Worker' if n.startswith('Havok') else n)


for w in want:
    tids = [g for g, n in names.items() if n == w and g >> 24 == game_pid]
    run = 0
    shared = collections.Counter()
    for c, iv in per_cpu.items():
        sib = c ^ 1
        siv, sst = per_cpu.get(sib, []), starts.get(sib, [])
        for a, b, g in iv:
            if g not in tids:
                continue
            run += b - a
            j = max(0, bisect.bisect_left(sst, a) - 1)
            while j < len(siv) and siv[j][0] < b:
                x, y, h = siv[j]
                ov = min(b, y) - max(a, x)
                if ov > 0 and h != g:
                    shared[label(h)] += ov
                j += 1
    tot = sum(shared.values())
    print(f'{w}: running {run / span * 100:.0f}% of the time; sibling busy during {tot / run * 100:.0f}% of that')
    for n, ns in shared.most_common(8):
        print(f'    {ns / run * 100:5.1f}%  {n}')
