"""Read a single CALVIN episode without using the Windows system file cache."""

import ctypes as ct
from ctypes import wintypes as wt
import mmap


GENERIC_READ = 0x80000000
FILE_SHARE_READ = 1
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000


def read_uncached(path):
    """Open an existing file read-only and return exactly its bytes, without sector padding."""
    # Loaded only on a Windows CRC failure, never during normal training.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
    open_file.restype = wt.HANDLE
    read_file = kernel.ReadFile
    read_file.argtypes = (wt.HANDLE, wt.LPVOID, wt.DWORD, ct.POINTER(wt.DWORD), wt.LPVOID)
    read_file.restype = wt.BOOL
    close_handle = kernel.CloseHandle
    close_handle.argtypes = (wt.HANDLE,)
    close_handle.restype = wt.BOOL

    handle = open_file(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                       FILE_FLAG_NO_BUFFERING, None)
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        size = path.stat().st_size
        # Windows anonymous mappings are allocation-granularity aligned (64 KiB).
        # ReadFile also requires a sector-aligned request length, even across EOF.
        alignment = mmap.ALLOCATIONGRANULARITY
        length = (size + alignment - 1) // alignment * alignment
        if not size or length > 0xFFFFFFFF:
            raise OSError(f"Invalid frame length for unbuffered ReadFile: {size}")
        with mmap.mmap(-1, length) as buffer:
            address = ct.addressof(ct.c_char.from_buffer(buffer))
            received = wt.DWORD()
            if not read_file(handle, address, length, ct.byref(received), None):
                raise ct.WinError(ct.get_last_error())
            if received.value != size:
                raise OSError(f"Incomplete unbuffered read: {received.value}/{size} bytes")
            return buffer[:size]
    finally:
        close_handle(handle)
