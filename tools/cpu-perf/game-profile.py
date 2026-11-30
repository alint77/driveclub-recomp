"""Reads game-sampler.py (version 2) output: where the game's threads spend their CPU.
  python game-profile.py <label> [--top 30] [--exe path] [--tsc-ghz 3.4] [--active seconds]
Samples on a wait system call are a stopped thread; the other ("running") samples share out each thread's measured
CPU time (its cycle count), so every figure is in % of one logical CPU (10% = 100 ms of CPU per second).
Game functions are guest+offset: their starts are `call rel32` targets and aligned `push rbp; mov rbp, rsp`
prologues in the game's code. Exclusive = the function the thread was in; inclusive = anywhere on its call chain.
--active: the seconds the game ran inside the sampler window (default: the samples' own record, else the window)."""
import bisect
import ctypes as c
import json
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
label = sys.argv[1]


def opt(name, default, kind=str):
    return kind(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


top = opt('--top', 30, int)
exe_path = opt('--exe', str(ROOT.parent / 'driveclub-recomp' / 'out' / 'gpu-profile' / 'DriveClubGame.exe'))
ghz = opt('--tsc-ghz', 3.4, float)
d = json.loads((ROOT / 'runs' / f'{label}.samples.json').read_text())
if d.get('version') != 2:
    sys.exit('needs game-sampler.py version 2 output')
active = opt('--active', d.get('active', d['window']), float)
names = {int(t): n for t, n in d['threads'].items()}
cycles = {int(t): v for t, v in d['cycles'].items()}
modules = sorted((b, s, Path(n).name) for b, s, n in d['modules'])
mod_bases = [m[0] for m in modules]
g = d['guest']
gbase, gsize, code = g['base'], g['size'], g['code']
blob = (ROOT / 'runs' / f'{label}.guestcode.bin').read_bytes()
exe_base = next(b for b, s, n in modules if n.lower() == 'driveclubgame.exe')
seg_pos = []
pos = 0
for a, b in code:
    seg_pos.append(pos)
    pos += b - a


def gbyte(off, n=1):
    for (a, b), p in zip(code, seg_pos):
        if a <= off and off + n <= b:
            return blob[p + off - a:p + off - a + n]
    return b''


def module_of(ip):
    if gbase <= ip < gbase + gsize:
        return 'GAME'
    i = bisect.bisect_right(mod_bases, ip) - 1
    if i >= 0 and ip < modules[i][0] + modules[i][1]:
        return modules[i][2]
    return '?'


# Game function starts.
starts = set()
for (a, b), p in zip(code, seg_pos):
    seg = blob[p:p + (b - a)]
    i = seg.find(b'\xe8')
    while i != -1:
        if i + 5 <= len(seg):
            t = a + i + 5 + struct.unpack_from('<i', seg, i + 1)[0]
            if any(x <= t < y for x, y in code):
                starts.add(t)
        i = seg.find(b'\xe8', i + 1)
    i = seg.find(b'\x55\x48\x89\xe5')
    while i != -1:
        if (a + i) % 16 == 0:
            starts.add(a + i)
        i = seg.find(b'\x55\x48\x89\xe5', i + 1)
starts = sorted(starts)


def gfunc(off):
    i = bisect.bisect_right(starts, off) - 1
    return starts[i] if i >= 0 else 0


def is_return_site(off):
    """A game-code address right after a call instruction."""
    b = gbyte(off - 7, 7)
    if len(b) < 7:
        return False
    if b[2] == 0xE8:
        return True
    for k in (5, 4, 1, 0):  # FF /2 forms: 2, 3, 6 and 7 bytes long
        if b[k] == 0xFF and (b[k + 1] >> 3) & 7 == 2:
            return True
    return False


# System DLL functions, from this process's copy (system DLLs share their base across processes for a boot).
kernel32 = c.WinDLL('kernel32')
kernel32.GetModuleHandleW.restype = c.c_void_p
kernel32.LoadLibraryW.restype = c.c_void_p
SYSTEM = {'ntdll.dll', 'win32u.dll', 'kernelbase.dll', 'kernel32.dll', 'ucrtbase.dll', 'msvcrt.dll'}
exports = {}


def export_map(name):
    if name in exports:
        return exports[name]
    exports[name] = None
    base = next((b for b, s, n in modules if n.lower() == name.lower()), None)
    own = kernel32.GetModuleHandleW(name) or kernel32.LoadLibraryW(name)
    if not own or own != base:
        return None
    rd = lambda off, n: c.string_at(own + off, n)  # noqa: E731
    pe = struct.unpack('<I', rd(0x3C, 4))[0]
    exp_rva = struct.unpack('<I', rd(pe + 0x88, 4))[0]
    nfuncs, nnames, afuncs, anames, aords = struct.unpack('<IIIII', rd(exp_rva + 0x14, 20))
    funcs = struct.unpack(f'<{nfuncs}I', rd(afuncs, 4 * nfuncs))
    lst = []
    for i in range(nnames):
        nrva = struct.unpack('<I', rd(anames + 4 * i, 4))[0]
        ordinal = struct.unpack('<H', rd(aords + 2 * i, 2))[0]
        lst.append((own + funcs[ordinal], c.string_at(own + nrva).decode()))
    lst.sort()
    exports[name] = ([a for a, _ in lst], [n for _, n in lst])
    return exports[name]


def classify(ip):
    """(class, label): class is game, port, wait, kernel (a system call doing work), system or dll."""
    m = module_of(ip)
    if m == 'GAME':
        return 'game', None
    if m.lower() == 'driveclubgame.exe':
        return 'port', None
    if m.lower() in SYSTEM:
        em = export_map(m)
        fn = em[1][bisect.bisect_right(em[0], ip) - 1] if em else '?'
        if c.string_at(ip - 2, 2) == b'\x0f\x05':
            if any(k in fn for k in ('Wait', 'Delay', 'Yield', 'RemoveIoCompletion')):
                return 'wait', f'{m}!{fn}'
            return 'kernel', f'{m}!{fn}'
        return 'system', f'{m}!{fn}'
    return 'dll', m


# Pass 1: classify, collect the port addresses to name.
rows = []
exe_addrs = set()
for tid, ip, words, chain in d['samples']:
    cls, lab = classify(ip)
    callers = list(chain)
    if words:
        w0 = words[0]
        ok = (gbase <= w0 < gbase + gsize and is_return_site(w0 - gbase)) or module_of(w0).lower() == 'driveclubgame.exe'
        if ok and (not callers or callers[0] != w0):
            callers.insert(0, w0)
    rows.append((tid, ip, cls, lab, callers))
    if cls == 'port':
        exe_addrs.add(ip)
    for r in callers:
        if module_of(r).lower() == 'driveclubgame.exe':
            exe_addrs.add(r - 1)
exe_addrs = sorted(exe_addrs)
out = subprocess.run(['llvm-symbolizer', '--obj=' + exe_path, '--functions=short', '--demangle', '--no-inlines'],
                     input='\n'.join(hex(a - exe_base + 0x140000000) for a in exe_addrs), capture_output=True,
                     text=True).stdout
blocks = [b.strip().splitlines() for b in out.strip().split('\n\n')]
port_name = {a: (b[0] if b else '?')[:90] for a, b in zip(exe_addrs, blocks)}


def frame_key(addr, is_return):
    """The function an address belongs to, as a printable key."""
    m = module_of(addr)
    if m == 'GAME':
        return f'guest+{gfunc(addr - gbase - (1 if is_return else 0)):#09x}'
    if m.lower() == 'driveclubgame.exe':
        return 'port:' + port_name.get(addr - 1 if is_return else addr, '?')
    return m


# Pass 2: per thread totals, then each running sample's share of its thread's CPU.
by_thread = defaultdict(Counter)
for tid, ip, cls, lab, callers in rows:
    by_thread[tid][cls] += 1
running = {t: sum(v for k, v in cnt.items() if k != 'wait') for t, cnt in by_thread.items()}


def cpu_pct(tid):
    return cycles.get(tid, 0) / (active * ghz * 1e9) * 100


weight = {t: cpu_pct(t) / running[t] if running[t] else 0 for t in by_thread}


def tname(tid):
    return names.get(tid) or f'(unnamed {tid})'


print(f'{label}: {len(rows)} samples, {d["rounds"]} rounds; CPU over {active:.2f} s; {len(starts)} game function '
      f'starts; % = % of one logical CPU')
print(f'\n{"thread":30s} {"CPU%":>6} {"samples":>8} {"waiting":>8} | running: {"game":>5} {"port":>5} '
      f'{"system":>6} {"kernel":>6} {"dll":>5}')
for tid in sorted(cycles, key=lambda t: -cycles[t]):
    if cpu_pct(tid) < 1.5:
        continue
    cnt = by_thread.get(tid)
    if not cnt:
        print(f'{tname(tid)[:30]:30s} {cpu_pct(tid):6.1f}   (not sampled)')
        continue
    tot, run = sum(cnt.values()), running[tid] or 1
    print(f'{tname(tid)[:30]:30s} {cpu_pct(tid):6.1f} {tot:8d} {cnt["wait"] / tot * 100:7.0f}% |          ' +
          ' '.join(f'{cnt[k] / run * cpu_pct(tid):{6 if k in ("system", "kernel") else 5}.1f}'
                   for k in ('game', 'port', 'system', 'kernel', 'dll')))

total = sum(cpu_pct(t) for t in by_thread)
by_cls = Counter()
excl = defaultdict(float)
excl_threads = defaultdict(Counter)
excl_block = defaultdict(Counter)
incl = defaultdict(float)
sysfn = defaultdict(float)
sys_caller = defaultdict(Counter)
port_caller = defaultdict(Counter)
waits = defaultdict(Counter)
ran = []  # running samples: thread, exclusive key, caller keys, CPU weight
for tid, ip, cls, lab, callers in rows:
    if cls == 'wait':
        waits[tid][lab] += 1
        continue
    wgt = weight[tid]
    by_cls[cls] += wgt
    if cls == 'game':
        key = frame_key(ip, False)
        excl_block[key][(ip - gbase) & ~15] += wgt
    elif cls == 'port':
        key = 'port:' + port_name.get(ip, '?')
    elif cls in ('system', 'kernel'):
        key = lab
    else:
        key = lab
    excl[key] += wgt
    excl_threads[key][tname(tid)] += wgt
    frames = [frame_key(r, True) for r in callers]
    if cls in ('system', 'kernel', 'dll'):
        sysfn[key] += wgt
        sys_caller[key][frames[0] if frames else '?'] += wgt
    if cls == 'port':
        first_game = next((f for f in frames if f.startswith('guest+')), '?')
        port_caller[key][first_game] += wgt
    for f in {key, *frames}:
        incl[f] += wgt
    ran.append((tid, key, frames, wgt))

print(f'\nSampled threads: {total:.0f}% CPU ({total / 100:.2f} logical CPUs): ' +
      ', '.join(f'{k} {v:.1f}%' for k, v in sorted(by_cls.items(), key=lambda kv: -kv[1])))


def threads_of(key):
    tot = sum(excl_threads[key].values()) or 1
    return ', '.join(f'{n[:18]} {v / tot * 100:.0f}%' for n, v in excl_threads[key].most_common(2))


print(f'\nExclusive: game functions ({by_cls["game"]:.1f}% in game code)')
print(f'{"CPU%":>6} {"cum":>6}  {"function":16s} {"hot 16B":>8}  threads')
cum = 0
for key in [k for k in sorted(excl, key=lambda k: -excl[k]) if k.startswith('guest+')][:top]:
    cum += excl[key]
    blk = excl_block[key].most_common(1)[0]
    f = int(key[6:], 16)
    print(f'{excl[key]:6.2f} {cum:6.1f}  {key:16s} +{blk[0] - f:#06x} {blk[1] / excl[key] * 100:3.0f}%  {threads_of(key)}')

print(f'\nInclusive (anywhere on the call chain), top {top}: CPU% inclusive / exclusive')
for key in sorted(incl, key=lambda k: -incl[k])[:top]:
    print(f'{incl[key]:6.1f} {excl.get(key, 0):6.2f}  {key}')

print(f'\nPort code the game threads run ({by_cls["port"]:.1f}%): exclusive, and the nearest game caller')
for key in [k for k in sorted(excl, key=lambda k: -excl[k]) if k.startswith('port:')][:15]:
    pc = port_caller[key].most_common(1)
    print(f'{excl[key]:6.2f}  {key[5:][:70]:70s} <- {pc[0][0] if pc else "?"}')

print(f'\nSystem DLLs and other DLLs ({by_cls["system"] + by_cls["kernel"] + by_cls["dll"]:.1f}%): exclusive, and the '
      f'nearest port or game caller')
for key in sorted(sysfn, key=lambda k: -sysfn[k])[:15]:
    sc = sys_caller[key].most_common(2)
    print(f'{sysfn[key]:6.2f}  {key[:44]:44s} <- ' + ', '.join(f'{k[:60]} ({v / sysfn[key] * 100:.0f}%)' for k, v in sc))

print('\nWaiting threads: share of samples by wait call')
for tid in sorted(waits, key=lambda t: -cpu_pct(t)):
    tot = sum(by_thread[tid].values())
    if cpu_pct(tid) < 1.5:
        continue
    print(f'  {tname(tid)[:26]:26s} ' + ', '.join(f'{k.split("!")[1]} {v / tot * 100:.0f}%'
                                                  for k, v in waits[tid].most_common(3)))

# --who <text>: the running samples whose function (exclusive key) contains the text: threads and call chains.
who = opt('--who', None)
if who:
    hit = [r for r in ran if who in r[1]]
    tot = sum(r[3] for r in hit)
    print(f'\n--who {who}: {tot:.2f}% CPU in {len(hit)} samples')
    th = Counter()
    chains = Counter()
    for tid, key, frames, wgt in hit:
        th[tname(tid)] += wgt
        chains[' <- '.join([key[:40]] + [f[:40] for f in frames[:opt('--depth', 5, int)]])] += wgt
    print('  threads: ' + ', '.join(f'{n} {v:.2f}%' for n, v in th.most_common(5)))
    for ch, v in chains.most_common(opt('--chains', 12, int)):
        print(f'  {v:5.2f}%  {ch}')
