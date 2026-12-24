"""Console output for the main selfplay process.

out() prints now. report() runs a periodic table's print function, or while
held (during retrains) queues it, once per function, to run on release.
"""
import threading

lock = threading.RLock()
held = False
pending = []
last = ""


def out(*args, **kwargs):
    global last
    kwargs.setdefault("flush", True)
    with lock:
        print(*args, **kwargs)
        last = str(args[-1]) if args else ""


def header(title, width):
    """Centered title in a === rule, or bare when a === rule is right above."""
    with lock:
        if last and not last.strip("="):
            out(title.center(len(last)).rstrip())
        else:
            out(f" {title} ".center(width, "="))


def report(fn):
    with lock:
        if held:
            if fn not in pending:
                pending.append(fn)
            return
    fn()


def hold():
    global held
    with lock:
        held = True


def release():
    """Each queued report once, with its latest window, in first-due order."""
    global held, pending
    with lock:
        held = False
        queued, pending = pending, []
    for fn in queued:
        fn()
