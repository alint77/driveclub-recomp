"""Whole-thread hot spots: each timer sample (switch samples dropped) goes to the innermost DriveClubGame.exe frame
on its stack, symbolized to function and source line (inlining resolved); samples whose leaf is elsewhere are also
counted by leaf module (driver, kernel, CRT). Usage:
  hotlines.py trace.sqlite thread exe anchor_symbol anchor_rva [top]
anchor: a function in the exe and its RVA from the PDB (llvm-pdbutil dump --publics), to find the load base."""
import bisect, collections, json, sqlite3, subprocess, sys

db_path, thread, exe, anchor, anchor_rva = sys.argv[1:6]
top = int(sys.argv[6]) if len(sys.argv) > 6 else 30
anchor_rva = int(anchor_rva, 16)
IMAGE_BASE = 0x140000000
BS = chr(92)
db = sqlite3.connect(db_path)
S = dict(db.execute('select id, value from StringIds'))
tid = next(g for n, g in db.execute('select nameId, globalTid from ThreadNames') if S.get(n) == thread)
fid = db.execute("select id from StringIds where value='flip'").fetchone()[0]
fl = [s for (s,) in db.execute('select start from NVTX_EVENTS where textId=? order by start', (fid,))]
frames = len(fl) - 1
samp = db.execute('select id, start from COMPOSITE_EVENTS where globalTid=? and start>=? and start<? order by start',
                  (tid, fl[0], fl[-1])).fetchall()
edges = sorted(s for (s,) in db.execute('select start from SCHED_EVENTS where globalTid=?', (tid,)))


def at_switch(t, w=5000):
    i = bisect.bisect_left(edges, t - w)
    return i < len(edges) and edges[i] <= t + w


keep = {sid for sid, t in samp if not at_switch(t)}
chains = collections.defaultdict(list)
for sid, depth, sym, mod, ip, kern in db.execute(
        'select c.id, c.stackDepth, c.symbol, c.module, c.originalIP, c.kernelMode from SAMPLING_CALLCHAINS c '
        'join COMPOSITE_EVENTS e on e.id=c.id where e.globalTid=? and e.start>=? and e.start<? '
        'order by c.id, c.stackDepth', (tid, fl[0], fl[-1])):
    if sid in keep:
        chains[sid].append((S.get(sym, '?'), S.get(mod, '?').replace(BS, '/').split('/')[-1], ip, kern))
n = len(chains)
# Load base from the anchor function's sampled addresses.
if anchor == 'base':
    base = anchor_rva  # the load base itself (from an earlier run on another thread of the same process)
else:
    anchor_ips = [ip for ch in chains.values() for sym, mod, ip, k in ch if sym.split('(')[0].endswith(anchor)]
    if not anchor_ips:
        raise SystemExit(f'anchor {anchor} not sampled')
    base = ((min(anchor_ips) - anchor_rva) // 0x10000) * 0x10000
print(f'load base {base:#x}')

leaf_mod = collections.Counter()
exe_hits = []  # (ip adjusted, is leaf)
for ch in chains.values():
    sym, mod, ip, kern = ch[0]
    leaf_mod['kernel' if kern else mod] += 1
    for depth, (sym, mod, ip, kern) in enumerate(ch):
        if mod.lower() == 'driveclubgame.exe' and not kern:
            exe_hits.append((ip - (1 if depth else 0), depth == 0, ch[0][1] if depth else ''))
            break
uniq = sorted({ip for ip, _, _ in exe_hits})
out = subprocess.run(['C:/msys64/clang64/bin/llvm-symbolizer.exe', f'--obj={exe}', '--inlining', '--output-style=JSON'],
                     input=chr(10).join(hex(IMAGE_BASE + ip - base) for ip in uniq), capture_output=True,
                     text=True).stdout
sym_of = {}
for ip, line in zip(uniq, out.splitlines()):
    rec = json.loads(line)
    fr = rec.get('Symbol', [])
    sym_of[ip] = [(f.get('FunctionName', '?'), f"{f.get('FileName', '?').replace(BS, '/').split('/')[-1]}:{f.get('Line', 0)}")
                  for f in fr]


def short(name):
    o, d = [], 0
    for c in name:
        if c in '(<':
            d += 1
            continue
        if c in ')>' and d:
            d -= 1
            continue
        if not d:
            o.append(c)
    return ''.join(o)[:58]


inner = collections.Counter()
outer_fn = collections.Counter()
callee_mod = collections.defaultdict(collections.Counter)
for ip, is_leaf, leafmod in exe_hits:
    fr = sym_of.get(ip, [])
    if not fr:
        continue
    key = f'{short(fr[0][0])} @ {fr[0][1]}'
    inner[key] += 1
    outer_fn[short(fr[-1][0])] += 1
    if not is_leaf:
        callee_mod[key][leafmod] += 1
ms = lambda c: c / n * (fl[-1] - fl[0]) / frames / 1e6 * (len(keep) and 1)
per_frame = (fl[-1] - fl[0]) / frames / 1e6
print(f'{thread}: {n} timer samples over {frames} frames; leaf modules: ' +
      ', '.join(f'{m} {c / n * 100:.1f}%' for m, c in leaf_mod.most_common(6)))
print(f'\n-- innermost exe line (share of the thread\'s on-CPU samples; callee module when the leaf is outside the exe):')
for k, c in inner.most_common(top):
    cm = ', '.join(f'{m} {v / c * 100:.0f}%' for m, v in callee_mod[k].most_common(2)) if k in callee_mod else ''
    print(f'  {c / n * 100:5.1f}%  {k}  {cm}')
print(f'\n-- outermost exe function of the innermost frame\'s inline chain (the real function):')
for k, c in outer_fn.most_common(top):
    print(f'  {c / n * 100:5.1f}%  {k}')
