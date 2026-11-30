"""Read per-thread CPU time from the game without suspending its threads."""
import csv
import ctypes as c
from ctypes import wintypes as w
import sys
import time

kernel = c.WinDLL("kernel32", use_last_error=True)
INVALID_HANDLE = c.c_void_p(-1).value
SNAPTHREAD = 0x00000004
QUERY_LIMITED_INFORMATION = 0x0800


class ThreadEntry(c.Structure):
    _fields_ = [
        ("size", w.DWORD),
        ("usage", w.DWORD),
        ("thread_id", w.DWORD),
        ("owner_id", w.DWORD),
        ("base_priority", w.LONG),
        ("delta_priority", w.LONG),
        ("flags", w.DWORD),
    ]


def api(name, result, *args):
    fn = getattr(kernel, name)
    fn.restype = result
    fn.argtypes = args
    return fn


snapshot_threads = api("CreateToolhelp32Snapshot", w.HANDLE, w.DWORD, w.DWORD)
first_thread = api("Thread32First", w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
next_thread = api("Thread32Next", w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
open_thread = api("OpenThread", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
close = api("CloseHandle", w.BOOL, w.HANDLE)
thread_times = api("GetThreadTimes", w.BOOL, w.HANDLE, *[c.POINTER(w.FILETIME)] * 4)
description = api("GetThreadDescription", w.LONG, w.HANDLE, c.POINTER(c.c_void_p))
free = api("LocalFree", c.c_void_p, c.c_void_p)


def ticks(filetime):
    return filetime.dwHighDateTime << 32 | filetime.dwLowDateTime


def sample(pid, names):
    snapshot = snapshot_threads(SNAPTHREAD, 0)
    if snapshot == INVALID_HANDLE:
        raise c.WinError(c.get_last_error())
    entry = ThreadEntry(size=c.sizeof(ThreadEntry))
    times = {}
    try:
        more = first_thread(snapshot, c.byref(entry))
        while more:
            if entry.owner_id == pid:
                tid = entry.thread_id
                thread = open_thread(QUERY_LIMITED_INFORMATION, False, tid)
                if thread:
                    try:
                        started, exited, system, user = (w.FILETIME() for _ in range(4))
                        if thread_times(thread, *map(c.byref, (started, exited, system, user))):
                            key = tid, ticks(started)
                            if not names.get(key):
                                ptr = c.c_void_p()
                                if description(thread, c.byref(ptr)) == 0 and ptr.value:
                                    try:
                                        names[key] = c.wstring_at(ptr)
                                    finally:
                                        free(ptr)
                            times[key] = ticks(system), ticks(user)
                    finally:
                        close(thread)
            more = next_thread(snapshot, c.byref(entry))
    finally:
        close(snapshot)
    return times


def capture(pid, outfile):
    names = {}
    start = time.perf_counter()
    previous_time = start
    previous = sample(pid, names)
    with open(outfile, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "interval_s", "tid", "name", "kernel_ms", "user_ms"])
        while previous:
            time.sleep(1)
            now = time.perf_counter()
            current = sample(pid, names)
            for key, (system, user) in current.items():
                if key not in previous:
                    continue
                old_system, old_user = previous[key]
                writer.writerow([
                    f"{now - start:.4f}", f"{now - previous_time:.4f}", key[0],
                    names.get(key, ""), (system - old_system) / 10000,
                    (user - old_user) / 10000,
                ])
            stream.flush()
            previous, previous_time = current, now


if __name__ == "__main__":
    capture(int(sys.argv[1]), sys.argv[2])

