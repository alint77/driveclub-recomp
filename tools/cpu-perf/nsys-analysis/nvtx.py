"""NVTX range totals per thread (inclusive and exclusive of nested ranges), per frame."""
import sqlite3, sys, collections

db = sqlite3.connect(sys.argv[1])
S = dict(db.execute('select id, value from StringIds'))
span = db.execute('select duration from ANALYSIS_DETAILS').fetchone()[0]
names = {g: S.get(n, '?') for n, g in db.execute('select nameId, globalTid from ThreadNames')}
flips = [s for (s,) in db.execute(
    "select start from NVTX_EVENTS where textId=(select id from StringIds where value='flip') order by start")]
frames = max(1, len(flips) - 1)
frame_span = flips[-1] - flips[0]

# Push/pop ranges (eventType 59) per thread, sorted by start: rebuild nesting to get exclusive time.
rows = db.execute('select globalTid, start, end, textId, uint64Value from NVTX_EVENTS '
                  'where eventType=59 and end is not null and start>=? and end<=? order by globalTid, start, end desc',
                  (flips[0], flips[-1])).fetchall()
incl = collections.defaultdict(collections.Counter)
excl = collections.defaultdict(collections.Counter)
count = collections.defaultdict(collections.Counter)
by_tid = collections.defaultdict(list)
for g, s, e, t, p in rows:
    by_tid[g].append((s, e, S.get(t, '?')))
for g, evs in by_tid.items():
    stack = []  # [end, name, child_ns]
    def close(item):
        e, n, child, s = item
        excl[g][n] += (e - s) - child
        if stack:
            stack[-1][2] += e - s
    for s, e, n in evs:
        while stack and stack[-1][0] <= s:
            close(stack.pop())
        incl[g][n] += e - s
        count[g][n] += 1
        stack.append([e, n, 0, s])
    while stack:
        close(stack.pop())

print(f'{frames} frames over {frame_span/1e9:.2f} s ({frames/(frame_span/1e9):.1f} fps), '
      f'{frame_span/frames/1e6:.2f} ms/frame\n')
print('per thread: range, count/frame, inclusive ms/frame, exclusive ms/frame, % of wall')
for g in sorted(incl, key=lambda g: -sum(excl[g].values())):
    print(f'== {names.get(g, "(unnamed)")} [{g & 0xFFFFFF}]')
    for n, ns in incl[g].most_common():
        print(f'   {n:28s} {count[g][n]/frames:8.1f}  {ns/frames/1e6:7.3f}  {excl[g][n]/frames/1e6:7.3f}  '
              f'{ns/frame_span*100:5.1f}%')

# Payload breakdowns.
print('\n== A: drain stage B by reason (payload: PM4 opcode, 256+ = Reason)')
reasons = {256: 'ConstRam', 257: 'Commands', 258: 'Compute', 259: 'SubmissionEnd', 260: 'Draw', 261: 'Rasterizer'}
for p, n, ns in db.execute("select uint64Value, count(*), sum(end-start) from NVTX_EVENTS where textId="
                           "(select id from StringIds where value='A: drain stage B') and start>=? and end<=? "
                           "group by uint64Value order by 3 desc", (flips[0], flips[-1])):
    print(f'   {reasons.get(p, f"opcode {p:#x}"):16s} {n/frames:7.2f}/frame  {ns/frames/1e6:7.3f} ms/frame')
print('\n== wait GPU tick by site (0 other, 1 buffer watch, 2 fault buffer, 3 present pacing, 4 Finish, 5 WaitSubmitted)')
for p, n, ns in db.execute("select uint64Value, count(*), sum(end-start) from NVTX_EVENTS where textId="
                           "(select id from StringIds where value='wait GPU tick') and start>=? and end<=? "
                           "group by uint64Value order by 3 desc", (flips[0], flips[-1])):
    print(f'   site {p}: {n/frames:7.2f}/frame  {ns/frames/1e6:7.3f} ms/frame')
