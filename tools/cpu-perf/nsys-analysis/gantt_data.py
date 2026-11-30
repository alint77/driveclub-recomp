"""Gantt data from an nsys SQLite export: NVTX ranges of the render threads for a window of frames, plus
per-thread averages over the whole capture. Writes JSON: python gantt_data.py trace.sqlite out.json [frames]"""
import collections, json, sqlite3, statistics, sys

db = sqlite3.connect(sys.argv[1])
out = sys.argv[2]
n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 5
S = dict(db.execute('select id, value from StringIds'))
tname = {g: S.get(n, '?') for n, g in db.execute('select nameId, globalTid from ThreadNames')}
fid = db.execute("select id from StringIds where value='flip'").fetchone()[0]
flips = [s for (s,) in db.execute('select start from NVTX_EVENTS where textId=? order by start', (fid,))]
iv = [b - a for a, b in zip(flips, flips[1:])]
med = statistics.median(iv)

# Window: the run of n_frames consecutive frames whose total is closest to n_frames * median, mid-capture.
best, best_i = None, None
for i in range(len(iv) // 4, len(iv) - n_frames):
    d = abs(sum(iv[i:i + n_frames]) - n_frames * med) + max(abs(x - med) for x in iv[i:i + n_frames])
    if best is None or d < best:
        best, best_i = d, i
w0, w1 = flips[best_i], flips[best_i + n_frames]

CATEGORY = {
    'A: submission': 'work', 'B: busy': 'work', 'rec: execute chunk': 'work', 'copy: async': 'work',
    'copy: job': 'work', 'present': 'work', 'guest: submit+flip': 'work', 'guest: submit done': 'work',
    'guest: submit': 'work', 'A: submit done': 'work', 'prep: scan': 'work', 'prep: draws': 'work',
    'A: wait queued write': 'wait', 'A: drain stage B': 'wait', 'A: wait for guest': 'wait',
    'A: wait VO label': 'wait', 'submit: wait recorder': 'wait', 'submit: wait host copies': 'wait',
    'wait GPU tick': 'wait', 'wait deferred signals': 'wait', 'guest: wait GPU idle': 'wait',
    'vkQueueSubmit': 'driver', 'submit': 'driver',
}
THREADS = [  # (thread name in the trace, label, role)
    (None, 'Guest game (main)', 'Game code: submits a frame of AMD command buffers, then flips'),
    ('shadPS4:GpuCommandProcessor', 'Stage A', 'Parses PM4, picks the pipeline, packs each draw'),
    ('bb:DrawRec', 'Stage B (DrawRec)', 'Turns each packet into Vulkan commands; submits every 192 draws'),
    ('bb:VkRecorder', 'VkRecorder', 'Records the Vulkan commands into command buffers'),
    ('bb:Copy0', 'Copy 0', 'Copies guest memory to GPU staging'),
    ('bb:Copy1', 'Copy 1', 'Copies guest memory to GPU staging'),
    ('bb:Present', 'Present', 'Waits for the GPU to finish a frame, then presents it'),
]
# The guest thread is the unnamed one with guest submit ranges.
guest_tid = db.execute("select globalTid from NVTX_EVENTS where textId=(select id from StringIds where "
                       "value='guest: submit+flip') limit 1").fetchone()[0]
tids = []
for name, label, role in THREADS:
    if name is None:
        tids.append(guest_tid)
    else:
        tids.append(next(g for g, n in tname.items() if n == name))

names, name_ix = [], {}


def nix(n):
    if n not in name_ix:
        name_ix[n] = len(names)
        names.append(n)
    return name_ix[n]


events = []
summary = []
f0, f1 = flips[0], flips[-1]
frames_all = len(flips) - 1
for ti, g in enumerate(tids):
    rows = db.execute('select start, end, textId, uint64Value from NVTX_EVENTS where globalTid=? and eventType=59 '
                      'and end is not null and end>? and start<? order by start, end desc', (g, f0, f1)).fetchall()
    # Nesting depth and exclusive time per category over the whole capture.
    stack, excl = [], collections.Counter()
    for s, e, t, p in rows:
        n = S.get(t, '?')
        while stack and stack[-1][0] <= s:
            stack.pop()
        depth = len(stack)
        if stack:
            excl[stack[-1][1]] -= min(e, stack[-1][0]) - s
        excl[n] += e - s
        stack.append((e, n))
        if e > w0 and s < w1:
            # Milliseconds (ns / 1e6), to 0.1 us.
            events.append([ti, depth, round((s - w0) / 1e6, 4), round((e - s) / 1e6, 4), nix(n), p or 0])
    cats = collections.Counter()
    for n, ns in excl.items():
        cats[CATEGORY.get(n, 'work')] += ns
    per = {k: round(v / frames_all / 1e6, 3) for k, v in cats.items()}
    per['frame'] = round((f1 - f0) / frames_all / 1e6, 3)
    summary.append(per)

data = {
    'source': sys.argv[1].replace('\\', '/').split('/')[-2],
    'window_ms': round((w1 - w0) / 1e6, 3),
    'frames': n_frames,
    'flips_ms': [round((f - w0) / 1e6, 3) for f in flips[best_i:best_i + n_frames + 1]],
    'capture': {'frames': frames_all, 'seconds': round((f1 - f0) / 1e9, 2),
                'fps': round(frames_all / ((f1 - f0) / 1e9), 1), 'median_ms': round(med / 1e6, 2)},
    'threads': [{'label': l, 'role': r} for _, l, r in THREADS],
    'names': names,
    'category': {n: CATEGORY.get(n, 'work') for n in names},
    'events': events,  # [thread, depth, start_ms, dur_ms, name, payload]
    'summary': summary,  # per thread: ms per frame by category, whole capture
}
json.dump(data, open(out, 'w'), separators=(',', ':'))
print(f"window {data['window_ms']} ms, {len(events)} events, frames {data['flips_ms']}")
for (_, l, _), s in zip(THREADS, summary):
    print(f'{l:20s} {s}')
