"""Events for the terminal UI (serve/tui.py): one short line per thing the engine does, written to a pipe the UI
gave this server (STRATA_TUI_FD).  Without that variable every call is a no-op.  Writes never block and never raise:
when the UI falls behind (a full pipe) or has gone, the event is dropped and the server carries on as before.

Lines: LOAD | LOG <engine log path> | READY <ctx> | LOADFAIL | DIED | REQ <prompt tokens> | RESUME <reused>
       | PP <read> <total> [ms] [tok/s] | T | DONE"""
import os
import stat

_fd = None          # None: not looked at yet; -1: off


def _open() -> int:
    v = os.environ.pop("STRATA_TUI_FD", "")      # popped: a child process (engine, encoder, replica) never sees it
    if not v.isdigit():
        return -1
    fd = int(v)
    try:                                         # only ever a pipe: never some other file that has this number
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return -1
        os.set_blocking(fd, False)
        os.set_inheritable(fd, False)
    except OSError:
        return -1
    return fd


def init() -> None:
    """Take the variable now (the server calls this first thing, before it starts any other process)."""
    global _fd
    if _fd is None:
        _fd = _open()


def enabled() -> bool:
    init()
    return _fd >= 0


def emit(line: str) -> None:
    global _fd
    if _fd is None:
        init()
    if _fd < 0:
        return
    try:
        os.write(_fd, (line + "\n").encode("utf-8", "replace"))
    except BlockingIOError:                      # the UI is behind: drop this one
        pass
    except OSError:                              # the UI has gone: stop trying
        _fd = -1
