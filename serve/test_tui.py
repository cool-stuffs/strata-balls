"""The terminal UI (serve/tui.py) and its events from the server (serve/tui_events.py)."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from serve import tui_events
from serve.server import StrataEngine
from serve import tui

FAKE = r'''
import sys
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith(('GEN', 'BGEN')):
        n = line.rsplit(' ', 1)[1].count(',') + 1
        print('RESUME 0', flush=True)
        print(f'PP {n} {n} 5.0 400.0', flush=True)
        print('T 90\nT 91\nT 92', flush=True)
        print(f'DONE 3 {n} 5 3 length', flush=True)
'''


def read_events(fd, until, timeout=5.0):
    got, buf, end = [], b"", time.monotonic() + timeout
    os.set_blocking(fd, False)
    while time.monotonic() < end:
        try:
            buf += os.read(fd, 65536)
        except BlockingIOError:
            time.sleep(0.01)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            got.append(line.decode())
        if until(got):
            break
    return got


class Events(unittest.TestCase):
    def setUp(self):
        tui_events._fd = None
        self.addCleanup(setattr, tui_events, "_fd", None)
        os.environ.pop("STRATA_TUI_FD", None)

    def test_off_without_the_variable(self):
        tui_events.emit("T")                       # nothing to write to: no error
        self.assertFalse(tui_events.enabled())

    def test_lines_go_to_the_pipe_and_the_variable_is_taken(self):
        r, w = os.pipe()
        self.addCleanup(os.close, r)
        self.addCleanup(os.close, w)
        os.environ["STRATA_TUI_FD"] = str(w)
        tui_events.init()
        self.assertNotIn("STRATA_TUI_FD", os.environ)        # a child process never sees it
        tui_events.emit("REQ 12")
        tui_events.emit("T")
        self.assertEqual(read_events(r, lambda g: len(g) >= 2), ["REQ 12", "T"])

    def test_a_full_pipe_drops_instead_of_blocking(self):
        r, w = os.pipe()
        self.addCleanup(os.close, r)
        self.addCleanup(os.close, w)
        os.environ["STRATA_TUI_FD"] = str(w)
        t0 = time.monotonic()
        for _ in range(100000):                    # far more than a pipe holds
            tui_events.emit("T")
        self.assertLess(time.monotonic() - t0, 10.0)
        self.assertTrue(tui_events.enabled())

    def test_never_a_file_that_is_not_a_pipe(self):
        with tempfile.TemporaryFile() as f:
            os.environ["STRATA_TUI_FD"] = str(f.fileno())
            tui_events.emit("T")
            self.assertFalse(tui_events.enabled())
            f.seek(0)
            self.assertEqual(f.read(), b"")

    def test_closed_reader_turns_it_off(self):
        r, w = os.pipe()
        self.addCleanup(os.close, w)
        os.environ["STRATA_TUI_FD"] = str(w)
        tui_events.init()
        os.close(r)
        tui_events.emit("T")
        self.assertFalse(tui_events.enabled())


@unittest.skipIf(os.name == "nt", "a shebang fake engine")
class EngineEvents(unittest.TestCase):
    def test_a_request_says_load_ready_req_progress_tokens_done(self):
        tui_events._fd = None
        self.addCleanup(setattr, tui_events, "_fd", None)
        r, w = os.pipe()
        self.addCleanup(os.close, r)
        self.addCleanup(os.close, w)
        os.environ["STRATA_TUI_FD"] = str(w)
        with tempfile.TemporaryDirectory() as d:
            py = Path(d) / "native.py"
            py.write_text("#!" + sys.executable + "\n" + FAKE)
            py.chmod(0o700)
            log = Path(d) / "engine.log"
            e = StrataEngine(str(py), [], log=str(log))
            try:
                toks = [t for t in e.generate(list(range(5)), 8, {}, threading.Event()) if t is not None]
                self.assertEqual(toks, [90, 91, 92])
                got = read_events(r, lambda g: "DONE" in g)
            finally:
                e.close()
            got += read_events(r, lambda g: "DIED" in g, timeout=5)
        self.assertEqual(got[0], "LOAD")
        self.assertEqual(got[1], "LOG " + os.path.abspath(log))
        self.assertEqual(got[2:9], ["READY 4096", "REQ 5", "RESUME 0", "PP 5 5 5.0 400.0", "T", "T", "T"])
        self.assertIn("DONE", got)
        self.assertEqual(got[-1], "DIED")


class UiParts(unittest.TestCase):
    def test_state_follows_the_events(self):
        s = tui.State()
        for line in ("LOAD", "LOG /x/engine.log", "READY 160000"):
            s.event(line)
        self.assertEqual((s.phase, s.ctx, s.log_path), ("idle", 160000, "/x/engine.log"))
        s.event("REQ 20000")
        self.assertEqual((s.phase, s.pp_total, s.pp_read), ("prefill", 20000, 0))
        s.event("PP 8192 20000 9000.0 900.0")
        self.assertEqual((s.pp_read, s.pp_rate), (8192, 900.0))
        read, total = s.pp_estimate()
        self.assertTrue(8192 <= read <= 16384 and total == 20000)
        for _ in range(5):
            s.event("T")
        self.assertEqual((s.phase, s.pending, s.gen_count), ("gen", 5, 5))
        s.event("DONE")
        self.assertEqual(s.phase, "idle")
        self.assertIn("5 out", s.last)
        s.event("DIED")
        self.assertEqual(s.phase, "dead")
        s.event("PP nonsense")                     # a malformed line changes nothing
        s.event("")

    def test_scenes_draw_a_full_picture(self):
        bank = tui.Bank()
        W, H = 60, 30
        grid, cannon, wind = tui.GridScene(bank, 40), tui.CannonScene(bank, seed=1), tui.WindScene(bank, seed=1)
        for sc in (grid, cannon, wind):
            sc.setup(W, H)
        for key in ((wind.key, wind.frames(0)), (cannon.key, cannon.frames(1)), (grid.key, grid.frames(2))):
            end = time.monotonic() + 120
            while bank.progress(key[0]) < 1 and time.monotonic() < end:
                time.sleep(0.05)
        for _ in range(30):
            cannon.spawn()
            cannon.step(0.1)
            wind.step(0.1)
            grid.step(0.1, 1.0)
        for sc in (grid, cannon, wind):
            buf = sc.render()
            self.assertEqual((len(buf), len(buf[0])), (H, W))
            self.assertTrue(all(len(r) == W for r in buf))
        text = tui.Painter(False, False).picture(cannon.render(), 1, H // 2, W)
        self.assertEqual(text.count(";1H"), H // 2)
        blocks = tui.Painter(True, True).picture(wind.render(), 3, H // 2, W)
        self.assertEqual(blocks.count("\u2580"), W * H // 2)

    def test_grid_balls_keep_their_size_whatever_the_window(self):
        a, b = tui.GridScene(tui.Bank(), 284), tui.GridScene(tui.Bank(), 284)
        a.setup(40, 20)
        b.setup(300, 120)
        self.assertEqual(a.hpx, b.hpx)

    def test_cannon_settles_and_says_so(self):
        c = tui.CannonScene(tui.Bank(), seed=2)
        c.setup(60, 30)
        for _ in range(5):
            c.spawn()
        for _ in range(600):
            c.step(0.1)
        self.assertTrue(all(abs(b["p"][1] - c.R) < 1e-3 for b in c.balls if True) or not c.balls)
        c.flash = 0
        self.assertTrue(c.still())

    def test_logs_wrap_and_scroll(self):
        logs = tui.Logs()
        for i in range(50):
            logs.add("srv", f"line {i} " + "x" * (30 if i == 49 else 0))
        logs.add("eng", "\x1b[31mengine\x1b[0m line")
        self.assertEqual(logs.tail(1), [("eng", "engine line")])
        self.assertEqual(len(logs.tail(0, engine=False)), 50)


if __name__ == "__main__":
    unittest.main()
