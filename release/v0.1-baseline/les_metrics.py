"""Honest process metrics straight from the macOS kernel (no subprocess).

proc_pid_rusage(RUSAGE_INFO_V4) gives the same phys_footprint that `footprint`/Activity Monitor report,
the lifetime peak footprint, and the bytes this process actually read from storage (page-cache hits
are not counted) — an independent cross-check of the engine's own byte counter.
"""
import ctypes, glob, mmap, os, subprocess, threading, time

_libc = ctypes.CDLL(None)
_libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_U64 = 8
_OFF = {"phys_footprint": 16 + 7 * _U64, "diskio_bytesread": 16 + 16 * _U64,
        "lifetime_max_phys_footprint": 16 + 28 * _U64, "interval_max_phys_footprint": 16 + 33 * _U64}


def rusage(pid=None):
    buf = ctypes.create_string_buffer(512)
    if _libc.proc_pid_rusage(pid or os.getpid(), 4, buf) != 0:
        return {}
    raw = buf.raw
    return {k: int.from_bytes(raw[o:o + 8], "little") for k, o in _OFF.items()}


def page_cache_resident(paths, pg=16384):
    """Bytes of the given files currently held in the macOS page cache (mincore)."""
    _libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    import numpy as np
    res = tot = 0
    for f in paths:
        sz = os.path.getsize(f)
        if sz == 0:
            continue
        fd = os.open(f, os.O_RDONLY)
        try:
            m = mmap.mmap(fd, sz, prot=mmap.PROT_READ)
            a = np.frombuffer(m, dtype=np.uint8)
            n = (sz + pg - 1) // pg
            vec = ctypes.create_string_buffer(n)
            _libc.mincore(ctypes.c_void_p(a.ctypes.data), sz, vec)
            res += int((np.frombuffer(vec.raw, dtype=np.uint8) & 1).sum()) * pg
            tot += sz
            del a; m.close()
        finally:
            os.close(fd)
    return res, tot


class IostatSampler:
    """System-wide disk0 read rate, one sample per second (MiB/s), with wall-clock stamps."""

    def __init__(self, disk="disk0"):
        self.disk, self.samples, self._stop = disk, [], False
        self.ok = True
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            try:
                out = subprocess.run(["iostat", "-d", "-c", "2", "-w", "1", self.disk],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                v = float(out[-1].split()[2])
                self.samples.append((time.time(), v))
            except Exception:
                self.ok = False
                time.sleep(1)

    def start(self):
        self.t.start(); return self

    def stop(self):
        self._stop = True

    def gb_between(self, t0, t1):
        sel = [v for t, v in self.samples if t0 <= t <= t1 + 1]
        return sum(sel) * 1.048576e6 / 1e9, len(sel)


class FootprintSampler:
    """Samples phys_footprint every `dt` seconds; peak also from the kernel's lifetime max."""

    def __init__(self, dt=0.25):
        self.dt, self.peak, self._stop = dt, 0, False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, rusage().get("phys_footprint", 0))
            time.sleep(self.dt)

    def start(self):
        self.t.start(); return self

    def stop(self):
        self._stop = True


def evict_page_cache(paths):
    """Drop these files' pages from the macOS page cache (msync MS_INVALIDATE on a read-only mapping).
    Used after model load (mlx reads non-expert weights through the cache) and after requests (embedding
    rows are small unaligned reads), so the process never leans on hidden, unaccounted RAM."""
    import numpy as np
    _libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for f in paths:
        sz = os.path.getsize(f)
        if sz == 0:
            continue
        fd = os.open(f, os.O_RDONLY)
        try:
            m = mmap.mmap(fd, sz, prot=mmap.PROT_READ)
            a = np.frombuffer(m, dtype=np.uint8)
            _libc.msync(ctypes.c_void_p(a.ctypes.data), sz, 2)  # MS_INVALIDATE
            del a; m.close()
        finally:
            os.close(fd)
