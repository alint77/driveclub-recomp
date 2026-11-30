"""Where the game's hot threads run: each thread's ideal processor (the logical CPU the Windows scheduler prefers
for it) and its CPU use over a window inside the measured race. Read-only (thread query rights only).
  python placement.py <out.txt> [--at 36] [--window 3]
Waits for DriveClubGame.exe to start, waits --at seconds, then samples for --window seconds."""
import ctypes as c
import sys
import time
from ctypes import wintypes as w

k = c.WinDLL('kernel32', use_last_error=True)


def api(name, res, *args):
    f = getattr(k, name)
    f.restype, f.argtypes = res, args
    return f


class ThreadEntry(c.Structure):
    _fields_ = [('size', w.DWORD), ('usage', w.DWORD), ('tid', w.DWORD), ('pid', w.DWORD),
                ('base_pri', w.LONG), ('delta_pri', w.LONG), ('flags', w.DWORD)]


class ProcEntry(c.Structure):
    _fields_ = [('size', w.DWORD), ('usage', w.DWORD), ('pid', w.DWORD), ('heap', c.c_void_p), ('module', w.DWORD),
                ('threads', w.DWORD), ('parent', w.DWORD), ('pri', w.LONG), ('flags', w.DWORD),
                ('exe', w.WCHAR * 260)]


class ProcessorNumber(c.Structure):
    _fields_ = [('group', w.WORD), ('number', w.BYTE), ('reserved', w.BYTE)]


snap = api('CreateToolhelp32Snapshot', w.HANDLE, w.DWORD, w.DWORD)
p_first = api('Process32FirstW', w.BOOL, w.HANDLE, c.POINTER(ProcEntry))
p_next = api('Process32NextW', w.BOOL, w.HANDLE, c.POINTER(ProcEntry))
t_first = api('Thread32First', w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
t_next = api('Thread32Next', w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
open_thread = api('OpenThread', w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
close = api('CloseHandle', w.BOOL, w.HANDLE)
times = api('GetThreadTimes', w.BOOL, w.HANDLE, *[c.POINTER(w.FILETIME)] * 4)
ideal = api('GetThreadIdealProcessorEx', w.BOOL, w.HANDLE, c.POINTER(ProcessorNumber))
desc = api('GetThreadDescription', w.LONG, w.HANDLE, c.POINTER(c.c_wchar_p))
free = api('LocalFree', c.c_void_p, c.c_void_p)
QUERY_INFORMATION = 0x0040


def find_pid():
    h = snap(2, 0)
    e = ProcEntry(size=c.sizeof(ProcEntry))
    ok = p_first(h, c.byref(e))
    pid = None
    while ok:
        if e.exe.lower() == 'driveclubgame.exe':
            pid = e.pid
        ok = p_next(h, c.byref(e))
    close(h)
    return pid


def sample(pid):
    h = snap(4, 0)
    e = ThreadEntry(size=c.sizeof(ThreadEntry))
    out = {}
    ok = t_first(h, c.byref(e))
    while ok:
        if e.pid == pid:
            t = open_thread(QUERY_INFORMATION, False, e.tid)
            if t:
                a, b, kt, ut = w.FILETIME(), w.FILETIME(), w.FILETIME(), w.FILETIME()
                pn = ProcessorNumber()
                name = c.c_wchar_p()
                times(t, c.byref(a), c.byref(b), c.byref(kt), c.byref(ut))
                ideal(t, c.byref(pn))
                nm = ''
                if desc(t, c.byref(name)) >= 0 and name.value:
                    nm = name.value
                    free(name)
                cpu = (kt.dwHighDateTime << 32 | kt.dwLowDateTime) + (ut.dwHighDateTime << 32 | ut.dwLowDateTime)
                out[e.tid] = (cpu, pn.number, nm)
                close(t)
        ok = t_next(h, c.byref(e))
    close(h)
    return out


if __name__ == '__main__':
    out_path = sys.argv[1]
    at = float(sys.argv[sys.argv.index('--at') + 1]) if '--at' in sys.argv else 36.0
    window = float(sys.argv[sys.argv.index('--window') + 1]) if '--window' in sys.argv else 3.0
    deadline = time.time() + 120
    pid = None
    while not pid and time.time() < deadline:
        pid = find_pid()
        time.sleep(0.2)
    if not pid:
        sys.exit('game did not start')
    time.sleep(at)
    s0, t0 = sample(pid), time.perf_counter()
    time.sleep(window)
    s1, t1 = sample(pid), time.perf_counter()
    rows = []
    for tid, (cpu, cpu_ideal, nm) in s1.items():
        if tid in s0:
            busy = (cpu - s0[tid][0]) / 1e7 / (t1 - t0) * 100
            rows.append((busy, tid, cpu_ideal, nm))
    rows.sort(reverse=True)
    with open(out_path, 'w') as f:
        for busy, tid, cpu_ideal, nm in rows[:10]:
            f.write(f'{busy:6.1f}% tid {tid:6d} ideal cpu {cpu_ideal} (core {cpu_ideal // 2}) {nm}\n')
