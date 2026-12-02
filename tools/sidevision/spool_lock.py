"""Coordinate archive readers with USB retirement without blocking inference."""
from contextlib import contextmanager
import os
from pathlib import Path


@contextmanager
def spool_lock(spool, exclusive=False):
    path=Path(spool)/'.archive.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise ValueError('Archive lock is a symlink')
    flags=os.O_CREAT | (os.O_RDWR if os.name=='nt' else os.O_RDONLY) | getattr(os,'O_NOFOLLOW',0)
    fd=os.open(path,flags,0o644);locked=False
    try:
        if os.name=='nt':
            import msvcrt
            if os.fstat(fd).st_size==0:os.write(fd,b'0')
            os.lseek(fd,0,os.SEEK_SET)
            try:msvcrt.locking(fd,msvcrt.LK_NBLCK,1);locked=True
            except OSError:pass
        else:
            import fcntl
            try:fcntl.flock(fd,(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB);locked=True
            except BlockingIOError:pass
        yield locked
    finally:
        if locked:
            if os.name=='nt':
                os.lseek(fd,0,os.SEEK_SET);msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
            else:fcntl.flock(fd,fcntl.LOCK_UN)
        os.close(fd)
