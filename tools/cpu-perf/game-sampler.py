"""Statistical CPU profile of DriveClubGame.exe's game threads inside the measured race. Every ~1 ms each selected
thread that used CPU since the previous round is suspended for a moment: its registers are read, then its call
chain along the frame pointers (the game's code and the port keep them) and the first words of its stack. A sample
whose instruction pointer sits on a wait system call is a thread that had stopped; the others are where the thread
was running, uniform in time. Read-only apart from the brief suspensions.
  python game-sampler.py <label> [--window 6] [--delay 0] [--all-threads]
Run next to `bench.py <label> ...` (same label). Writes runs/<label>.samples.json and runs/<label>.guestcode.bin (the
game's code bytes, from the "Runtime: guest image at" log line) for game-profile.py. Without --all-threads the port's
own threads (bb:*, shadPS4:*) are not sampled; their CPU use is still recorded."""
import ctypes as c
import json
import re
import struct
import sys
import time
from ctypes import wintypes as w
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent
label = sys.argv[1]
window = float(sys.argv[sys.argv.index('--window') + 1]) if '--window' in sys.argv else 6.0
delay = float(sys.argv[sys.argv.index('--delay') + 1]) if '--delay' in sys.argv else 0.0
all_threads = '--all-threads' in sys.argv
log = ROOT / 'runs' / label / 'game.log'

k = c.WinDLL('kernel32', use_last_error=True)
psapi = c.WinDLL('psapi', use_last_error=True)


def api(dll, name, res, *args):
    f = getattr(dll, name)
    f.restype, f.argtypes = res, args
    return f


open_thread = api(k, 'OpenThread', w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
open_process = api(k, 'OpenProcess', w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
close = api(k, 'CloseHandle', w.BOOL, w.HANDLE)
suspend = api(k, 'SuspendThread', w.DWORD, w.HANDLE)
resume = api(k, 'ResumeThread', w.DWORD, w.HANDLE)
get_context = api(k, 'GetThreadContext', w.BOOL, w.HANDLE, c.c_void_p)
cycle_time = api(k, 'QueryThreadCycleTime', w.BOOL, w.HANDLE, c.POINTER(c.c_ulonglong))
read_memory = api(k, 'ReadProcessMemory', w.BOOL, w.HANDLE, c.c_void_p, c.c_void_p, c.c_size_t,
                  c.POINTER(c.c_size_t))
enum_modules = api(psapi, 'EnumProcessModulesEx', w.BOOL, w.HANDLE, c.POINTER(w.HMODULE), w.DWORD,
                   c.POINTER(w.DWORD), w.DWORD)
module_name = api(psapi, 'GetModuleFileNameExW', w.DWORD, w.HANDLE, w.HMODULE, w.LPWSTR, w.DWORD)


class ModuleInfo(c.Structure):
    _fields_ = [('base', c.c_void_p), ('size', w.DWORD), ('entry', c.c_void_p)]


module_info = api(psapi, 'GetModuleInformation', w.BOOL, w.HANDLE, w.HMODULE, c.POINTER(ModuleInfo), w.DWORD)

THREAD_ACCESS = 0x0002 | 0x0008 | 0x0040  # suspend/resume, get context, query information
CONTEXT_SIZE, CONTEXT_FLAGS_OFF = 1232, 0x30
RSP_OFF, RBP_OFF, RIP_OFF = 0x98, 0xA0, 0xF8
CONTEXT_CONTROL_INTEGER = 0x100003
STACK_WORDS = 32  # words read at the stack pointer (callers of leaf code that keeps no frame)
MAX_FRAMES = 16

deadline = time.time() + 300
while time.time() < deadline:
    if log.exists() and 'Benchmark: racing at' in log.read_text(encoding='utf-8', errors='replace'):
        break
    time.sleep(0.1)
else:
    sys.exit('no race start')
pid = pl.find_pid()
if not pid:
    sys.exit('no game process')
time.sleep(delay)

proc = open_process(0x0400 | 0x0010, False, pid)  # query information, read memory
# High priority: at normal priority the sampler waits for a free CPU, which is rare exactly while the game's job
# bursts fill all of them, so those bursts were under-sampled (workers: 14% of samples running, 31% CPU).
prio_ok = (api(k, "SetPriorityClass", w.BOOL, w.HANDLE, w.DWORD)(api(k, "GetCurrentProcess", w.HANDLE)(), 0x80) and  # HIGH_PRIORITY_CLASS
           api(k, "SetThreadPriority", w.BOOL, w.HANDLE, c.c_int)(api(k, "GetCurrentThread", w.HANDLE)(), 2))  # HIGHEST


def list_modules():
    mods = (w.HMODULE * 1024)()
    need = w.DWORD()
    enum_modules(proc, mods, c.sizeof(mods), c.byref(need), 3)
    out = []
    for i in range(need.value // c.sizeof(w.HMODULE)):
        info = ModuleInfo()
        name = c.create_unicode_buffer(520)
        if module_info(proc, mods[i], c.byref(info), c.sizeof(info)) and module_name(proc, mods[i], name, 520):
            out.append([info.base, info.size, name.value])
    return out


text = log.read_text(encoding='utf-8', errors='replace')
m = re.search(r'Runtime: guest image at (?:0x)?([0-9a-fA-F]+), (\d+) bytes; code:(.*)', text)
if not m:
    sys.exit('no "Runtime: guest image at" line in the log')
gbase, gsize = int(m.group(1), 16), int(m.group(2))
gcode = [(int(a, 16), int(b, 16)) for a, b in re.findall(r'\+0x([0-9a-f]+)\.\.\+0x([0-9a-f]+)', m.group(3))]
modules = list_modules()
got = c.c_size_t()
# The code and the module list are read now: the game exits when the benchmark window ends.
with open(ROOT / 'runs' / f'{label}.guestcode.bin', 'wb') as out:
    for a, b in gcode:
        buf = c.create_string_buffer(b - a)
        read_memory(proc, gbase + a, buf, b - a, c.byref(got))
        out.write(buf.raw[:got.value].ljust(b - a, b'\0'))
exe = next(x for x in modules if x[2].lower().endswith('driveclubgame.exe'))
code_lo = [(gbase, gbase + gsize), (exe[0], exe[0] + exe[1])]


def is_code(v):
    return any(a <= v < b for a, b in code_lo)


raw = c.create_string_buffer(CONTEXT_SIZE + 16)
ctx = (c.addressof(raw) + 15) & ~15
c.c_uint32.from_address(ctx + CONTEXT_FLAGS_OFF).value = CONTEXT_CONTROL_INTEGER
rip = c.c_uint64.from_address(ctx + RIP_OFF)
rsp = c.c_uint64.from_address(ctx + RSP_OFF)
rbp = c.c_uint64.from_address(ctx + RBP_OFF)
stack = (c.c_uint64 * STACK_WORDS)()
frame = (c.c_uint64 * 2)()
got = c.c_size_t()

threads = {}  # tid -> [handle, last cycles, name, sampled, cycles at window start]
cyc = c.c_ulonglong()


def refresh_threads():
    """Opens new threads and selects the ones to sample: game threads that used over 1% of a CPU since the
    previous refresh."""
    for tid, (_, _, name) in pl.sample(pid).items():
        if tid not in threads:
            h = open_thread(THREAD_ACCESS, False, tid)
            if h:
                cycle_time(h, c.byref(cyc))
                threads[tid] = [h, cyc.value, name, False, cyc.value, cyc.value]
    now = time.perf_counter()
    for t in threads.values():
        cycle_time(t[0], c.byref(cyc))
        port = t[2].startswith(('bb:', 'shadPS4:'))
        t[3] = (all_threads or not port) and cyc.value - t[5] > 0.01 * 3.4e9 * (now - refresh_threads.last)
        t[5] = cyc.value
    refresh_threads.last = now


refresh_threads.last = time.perf_counter()
refresh_threads()
time.sleep(0.5)
refresh_threads()
for t in threads.values():
    t[4] = t[5]
samples = []  # [tid, rip, rsp words that point into code, frame-pointer chain]
t0 = time.perf_counter()
next_refresh = t0 + 2.0
rounds = 0
last_sample = t0
while (now := time.perf_counter()) - t0 < window:
    if now >= next_refresh:
        refresh_threads()
        next_refresh = now + 2.0
    for tid, t in threads.items():
        if not t[3]:
            continue
        h = t[0]
        if not cycle_time(h, c.byref(cyc)) or cyc.value == t[1]:
            continue  # did not run since the previous round
        t[1] = cyc.value
        if suspend(h) == 0xFFFFFFFF:
            continue
        if not get_context(h, ctx):
            resume(h)
            continue
        ip, sp, fp = rip.value, rsp.value, rbp.value
        words = []
        if read_memory(proc, sp, stack, c.sizeof(stack), c.byref(got)):
            words = [v for v in stack[:got.value // 8] if is_code(v)][:6]
        chain = []
        while len(chain) < MAX_FRAMES and fp > sp - 1 and not fp & 7 and fp - sp < (8 << 20):
            if not read_memory(proc, fp, frame, 16, c.byref(got)) or got.value != 16:
                break
            if not is_code(frame[1]):
                break
            chain.append(frame[1])
            if frame[0] <= fp:
                break
            fp = frame[0]
        resume(h)
        samples.append([tid, ip, words, chain])
        last_sample = time.perf_counter()
    rounds += 1
    time.sleep(0.0005)
elapsed = time.perf_counter() - t0
active = last_sample - t0  # the game exits when the benchmark window ends

cpu = {}
for tid, t in threads.items():
    cycle_time(t[0], c.byref(cyc))
    cpu[str(tid)] = cyc.value - t[4]
modules = list_modules() or modules  # empty once the game has exited
close(proc)
for t in threads.values():
    close(t[0])

(ROOT / 'runs' / f'{label}.samples.json').write_text(json.dumps({
    'version': 2, 'window': elapsed, 'active': active, 'rounds': rounds, 'threads': {str(t): v[2] for t, v in threads.items()},
    'cycles': cpu, 'modules': modules, 'guest': {'base': gbase, 'size': gsize, 'code': gcode},
    'samples': samples}))
print(f'{len(samples)} samples, {rounds} rounds over {elapsed:.1f} s ({rounds / elapsed:.0f}/s), '
      f'{sum(1 for t in threads.values() if t[3])} of {len(threads)} threads sampled at the end; game ran {active:.2f} s; '
      f'high priority {"on" if prio_ok else "FAILED"}')
