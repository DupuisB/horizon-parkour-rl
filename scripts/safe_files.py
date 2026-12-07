"""Bounded course file reads: reject reparse points, hard links, devices and races."""
from contextlib import contextmanager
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

def windows_local_fd(path, *, strict_local):
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    drive_type = kernel.GetDriveTypeW
    drive_type.argtypes = [wintypes.LPCWSTR]
    drive_type.restype = wintypes.UINT
    if strict_local and (
        len(path.drive) != 2 or drive_type(path.anchor) not in (2, 3, 6)
        or any(":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
               for part in path.parts[1:])
    ):
        raise ValueError(f"expected a local filesystem path: {path}")

    def open_handle(path, share, flags):
        handle = create(str(path), 0x80000000, share, None, 3, flags, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    handles = []
    try:
        # Open each component itself, denying rename/delete while descending.
        for parent in reversed(path.parents):
            handles.append(open_handle(parent, 1 if strict_local else 3, 0x02200000))
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(f"unsafe directory (including reparse points): {parent}")
        handle = open_handle(path, 1, 0x00200000)
        try:
            info = path.lstat()
            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(f"reparse point in local file path: {path}")
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except (OSError, ValueError):
            close(handle)
            raise
    finally:
        for handle in reversed(handles):
            close(handle)


def posix_local_fd(path):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    directory = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


@contextmanager
def open_local_file(path):
    path = Path(path).absolute()
    if not path.name or ".." in path.parts:
        raise ValueError(f"invalid local file path: {path}")
    fd = windows_local_fd(path, strict_local=True) if os.name == "nt" else posix_local_fd(path)
    with ordinary_file(fd, path) as file:
        yield file


@contextmanager
def ordinary_file(fd, path):
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"expected an ordinary file without links: {path}")
        yield file


def read_course_file(path):
    path = Path(path).absolute()
    if os.name == "nt":
        fd = windows_local_fd(path, strict_local=False)
    else:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_COURSE_BYTES:
            raise ValueError(f"expected a regular course v1 file of at most 4 MiB: {path}")
        data = file.read(MAX_COURSE_BYTES + 1)
    if len(data) > MAX_COURSE_BYTES:
        raise ValueError(f"course v1 exceeds 4 MiB: {path}")
    return data
