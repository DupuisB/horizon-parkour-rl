"""Bounded M1 reads: reject reparse points, hard links, devices and races."""
import os
from pathlib import Path
import stat

MAX_COURSE_BYTES = 4 * 1024 * 1024

def open_shared_read(path, *, binary=False):
    """Allow Windows atomic publishers to replace a file while it is read."""
    if os.name != "nt":
        return open(path, "rb") if binary else open(path, encoding="utf-8")
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    return os.fdopen(fd, "rb") if binary else os.fdopen(fd, encoding="utf-8")

def read_course_file(path):
    path = Path(path).absolute()
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        import msvcrt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        handles = []
        try:
            # Pin each parent against rename/delete and reject every junction.
            for parent in reversed(path.parents):
                handle = create(str(parent), 0x80000000, 3, None, 3, 0x02200000, None)
                if handle == ctypes.c_void_p(-1).value:
                    raise ctypes.WinError(ctypes.get_last_error())
                handles.append(handle)
                if parent.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise OSError("reparse point in course path")
            handle = create(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            if os.fstat(fd).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                os.close(fd)
                raise OSError("reparse point course file")
            return _read(fd, path)
        finally:
            close = kernel.CloseHandle
            close.argtypes = [wintypes.HANDLE]
            for handle in reversed(handles):
                close(handle)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    return _read(fd, path)

def _read(fd, path):
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_COURSE_BYTES:
            raise ValueError(f"expected a regular M1 course file of at most 4 MiB: {path}")
        data = file.read(MAX_COURSE_BYTES + 1)
    if len(data) > MAX_COURSE_BYTES:
        raise ValueError(f"M1 course exceeds 4 MiB: {path}")
    return data
