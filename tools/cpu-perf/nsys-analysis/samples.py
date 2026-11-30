"""Time-weighted CPU sample attribution for named threads, from an nsys SQLite export.

On Windows nsys records stacks both from the sampling timer and at context switches, so raw sample counts
over-represent threads that switch often. Here each sample stands for the thread's running time from that
sample to its next sample or its next switch-out (capped), which is unbiased whatever triggered the sample.
Reports self time (first user-mode frame, and separately kernel time) and inclusive time per function, in ms
per frame. Usage: samples.py trace.sqlite [thread name ...]
"""
import bisect, collections, sqlite3, sys

db = sqlite3.connect(sys.argv[1])
wanted = sys.argv[2:] or ['bb:DrawRec', 'shadPS4:GpuCommandProcessor', 'bb:VkRecorder']
TOP = 30
CAP_NS = 2_000_000
HZ = 1000  # nsys --sampling-frequency of the capture (bench.py default)
S = dict(db.execute('select id, value from StringIds'))
names = {g: S.get(n, '?') for n, g in db.execute('select nameId, globalTid from ThreadNames')}
flip_id = db.execute("select id from StringIds where value='flip'").fetchone()[0]
flips = [s for (s,) in db.execute('select start from NVTX_EVENTS where textId=? order by start', (flip_id,))]
f0, f1 = flips[0], flips[-1]
frames = len(flips) - 1


def short(s):
    out, depth = [], 0
    for ch in s:
        if ch in '(<':
            depth += 1
            if depth == 1:
                out.append('()' if ch == '(' else '<>')
            continue
        if ch in ')>' and depth:
            depth -= 1
            continue
        if not depth:
            out.append(ch)
    return ''.join(out)[:120]


def frame_name(sym, mod):
    s = S.get(sym, '?')
    m = S.get(mod, '?').replace('\\', '/').split('/')[-1]
    return f'[{m}] {s}' if s.startswith('0x') else short(s)


for want in wanted:
    tids = [g for g, n in names.items() if n == want]
    if not tids:
        print('no thread', want)
        continue
    for tid in tids:
        samp = db.execute('select id, start from COMPOSITE_EVENTS where globalTid=? and start>=? and start<? '
                          'order by start', (tid, f0, f1)).fetchall()
        # On-CPU intervals of this thread: sched-in .. the next sched-out (duplicates collapse).
        sched = db.execute('select start, isSchedIn from SCHED_EVENTS where globalTid=? order by start',
                           (tid,)).fetchall()
        run_iv, open_at = [], None
        for s, is_in in sched:
            if is_in:
                if open_at is None:
                    open_at = s
            elif open_at is not None:
                run_iv.append((open_at, s))
                open_at = None
        if open_at is not None:
            run_iv.append((open_at, f1))
        starts = [a for a, _ in run_iv]
        prefix = [0]
        for a, b in run_iv:
            prefix.append(prefix[-1] + (b - a))

        def running_before(t):
            """Running ns of this thread from the session start to t."""
            i = bisect.bisect_right(starts, t)
            if i == 0:
                return 0
            a, b = run_iv[i - 1]
            return prefix[i - 1] + (min(t, b) - a)

        edges = sorted(s for s, _ in sched)

        def at_switch(t, w=5000):
            i = bisect.bisect_left(edges, t - w)
            return i < len(edges) and edges[i] <= t + w

        # Samples at a context switch are dropped; each timer sample stands for the running time since the
        # previous timer sample (capped), the usual interval-before-sample attribution.
        weight, dropped = {}, 0
        if not sched:
            # No context-switch trace: every sample is a timer sample, worth one sampling period.
            period = int(1e9 / HZ)
            weight = {sid: period for sid, _ in samp}
        else:
            prev = running_before(f0)
            for sid, t in samp:
                if at_switch(t):
                    dropped += 1
                    continue
                now = running_before(t)
                weight[sid] = min(now - prev, CAP_NS)
                prev = now
        total = sum(weight.values())
        print(f'\n({want}: {dropped} of {len(samp)} samples at context switches dropped)')
        self_user, self_kernel, incl, mods = (collections.Counter() for _ in range(4))
        chains = collections.defaultdict(list)
        for sid, depth, sym, mod, kern in db.execute(
                'select c.id, c.stackDepth, c.symbol, c.module, c.kernelMode from SAMPLING_CALLCHAINS c '
                'join COMPOSITE_EVENTS e on e.id=c.id where e.globalTid=? and e.start>=? and e.start<? '
                'order by c.id, c.stackDepth', (tid, f0, f1)):
            chains[sid].append((sym, mod, kern))
        for sid, chain in chains.items():
            w = weight.get(sid, 0)
            if not w:
                continue
            if chain[0][2]:
                self_kernel['kernel (any)'] += w
            user = [c for c in chain if not c[2]]
            if user:
                self_user[frame_name(user[0][0], user[0][1])] += w
                mods[S.get(user[0][1], '?').replace('\\', '/').split('/')[-1]] += w
            seen = set()
            for sym, mod, kern in chain:
                n = frame_name(sym, mod)
                if n not in seen:
                    seen.add(n)
                    incl[n] += w
        per = lambda ns: ns / frames / 1e6
        print(f'\n######## {want} [{tid & 0xFFFFFF}]: {len(samp)} samples, {per(total):.2f} ms/frame running '
              f'(of {(f1 - f0) / frames / 1e6:.2f} ms/frame); in kernel at the sample {per(self_kernel["kernel (any)"]):.2f}')
        print('-- first user frame, by module:', ', '.join(f'{m} {per(c):.2f}' for m, c in mods.most_common(6)))
        print('-- self (first user-mode frame), ms/frame:')
        for n, c in self_user.most_common(TOP):
            print(f'  {per(c):6.3f}  {c / total * 100:5.1f}%  {n}')
        print('-- inclusive, ms/frame:')
        for n, c in incl.most_common(TOP + 15):
            print(f'  {per(c):6.3f}  {c / total * 100:5.1f}%  {n}')
