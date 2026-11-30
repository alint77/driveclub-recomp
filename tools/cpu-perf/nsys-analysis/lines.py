"""Line-level attribution inside one function for one thread: timer samples (switch samples dropped) whose stack
contains `func`, keyed by the source line of the `func` frame (the call site for samples in callees, e.g. memcpy),
with the inlined call chain. Usage: lines.py trace.sqlite thread func_symbol func_rva exe [top]"""
import bisect, collections, sqlite3, subprocess, sys

db_path, thread, func, func_rva, exe = sys.argv[1:6]
top = int(sys.argv[6]) if len(sys.argv) > 6 else 30
func_rva = int(func_rva, 16)
IMAGE_BASE = 0x140000000
db = sqlite3.connect(db_path)
S = dict(db.execute('select id, value from StringIds'))
tid = next(g for n, g in db.execute('select nameId, globalTid from ThreadNames') if S.get(n) == thread)
fid = db.execute("select id from StringIds where value='flip'").fetchone()[0]
fl = [s for (s,) in db.execute('select start from NVTX_EVENTS where textId=? order by start', (fid,))]
samp = db.execute('select id, start from COMPOSITE_EVENTS where globalTid=? and start>=? and start<? order by start',
                  (tid, fl[0], fl[-1])).fetchall()
edges = sorted(s for (s,) in db.execute('select start from SCHED_EVENTS where globalTid=?', (tid,)))


def at_switch(t, w=5000):
    i = bisect.bisect_left(edges, t - w)
    return i < len(edges) and edges[i] <= t + w


keep = {sid for sid, t in samp if not at_switch(t)}
chains = collections.defaultdict(list)
for sid, depth, sym, ip, kern in db.execute(
        'select c.id, c.stackDepth, c.symbol, c.originalIP, c.kernelMode from SAMPLING_CALLCHAINS c join COMPOSITE_EVENTS e '
        'on e.id=c.id where e.globalTid=? and e.start>=? and e.start<? order by c.id, c.stackDepth', (tid, fl[0], fl[-1])):
    if sid in keep and not kern:
        chains[sid].append((S.get(sym, '?'), ip))
total = len(chains)
hits = []  # (ip of the func frame, adjusted: return addresses minus 1, leaf name)
for sid, ch in chains.items():
    for depth, (sym, ip) in enumerate(ch):
        if sym.split('(')[0].endswith(func):
            leaf = ch[0][0] if depth > 0 else '(self)'
            hits.append((ip - (1 if depth > 0 else 0), leaf))
            break
if not hits:
    raise SystemExit(f'no samples in {func}')
ips = [ip for ip, _ in hits]
base = ((min(ips) - func_rva) // 0x10000) * 0x10000
print(f'{thread}: {total} timer samples, {len(hits)} in {func} ({len(hits) / total * 100:.1f}%); load base {base:#x}')
uniq = sorted(set(ips))
import json
out = subprocess.run(['C:/msys64/clang64/bin/llvm-symbolizer.exe', f'--obj={exe}', '--inlining', '--output-style=JSON'],
                     input=chr(10).join(hex(IMAGE_BASE + ip - base) for ip in uniq), capture_output=True, text=True).stdout
frames_of = {}
for ip, line in zip(uniq, out.splitlines()):
    rec = json.loads(line)
    # innermost first: (function, file:line)
    frames_of[ip] = [(f.get('FunctionName', '?'), f"{f.get('FileName', '?')}:{f.get('Line', 0)}") for f in rec.get('Symbol', [])]


def short(path):
    return path.replace('\\', '/').split('/')[-1]


by_line = collections.Counter()
by_inner = collections.Counter()
leaf_by_line = collections.defaultdict(collections.Counter)
for ip, leaf in hits:
    fr = frames_of.get(ip, [])
    if not fr:
        continue
    outer = short(fr[-1][1])  # the line in func itself (outermost frame of the inline chain)
    inner = f'{fr[0][0][:60]} @ {short(fr[0][1])}'
    by_line[outer] += 1
    by_inner[inner] += 1
    leaf_by_line[outer][leaf if leaf == '(self)' else 'callee: ' + leaf.split('(')[0][-40:]] += 1
n = len(hits)
print(f'\n-- by line in {func} (callees and inlined code counted at the line that calls them):')
for line, c in by_line.most_common(top):
    lf = ', '.join(f'{k} {v / c * 100:.0f}%' for k, v in leaf_by_line[line].most_common(2))
    print(f'  {c / n * 100:5.1f}%  {line:40s} {lf}')
print(f'\n-- innermost source location:')
for loc, c in by_inner.most_common(top):
    print(f'  {c / n * 100:5.1f}%  {loc}')
