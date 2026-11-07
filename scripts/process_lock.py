"""OS-owned lifetime locks; crashes release locks without trusting a PID."""
import errno
import os
import time

LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8
if os.name != "nt":
    from fcntl import flock, LOCK_EX, LOCK_NB, LOCK_UN
else:
    import msvcrt

    def flock(fd, operation):
        # Windows byte-range locks are process-owned. Each caller opens its own
        # writable handle, and locks byte zero even for an empty lock file.
        fd = fd if isinstance(fd, int) else fd.fileno()
        position = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK if operation & LOCK_UN else msvcrt.LK_NBLCK, 1)
                    return
                except OSError as error:
                    if operation & LOCK_UN or error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if operation & LOCK_NB:
                        raise BlockingIOError(errno.EAGAIN, "lock is owned by another process") from error
                    time.sleep(0.025)
        finally:
            os.lseek(fd, position, os.SEEK_SET)
