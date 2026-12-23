from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, current_thread, main_thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import mw_archive as archive
    import pps_nrt as pps
finally:
    sys.path.pop(0)
import zhuifeng as launcher


def crop(i):
    return f"TCPRIMED_v01r01-final_WP222024_GMI_GPM_{i}_20241029120000.nc"


class TTY(StringIO):
    def isatty(self):
        return True


class Prefetch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "缓存"
        self.cache.mkdir()
        self.err = self.enterContext(redirect_stderr(TTY()))
        self.net = self.enterContext(patch.object(archive, "urlopen", side_effect=AssertionError))
        self.enterContext(patch.object(pps, "pps_open", side_effect=AssertionError))

    def test_parallel_hdf5_cache_order_failure_and_progress(self):
        names = [crop(i) for i in range(8)]
        with h5py.File(self.cache / names[2], "w") as f:
            f.create_dataset("fixture", data=bytearray(65536))
        body = (self.cache / names[2]).read_bytes()
        (self.cache / names[4]).write_bytes(b"invalid")
        part = self.cache / (names[1] + ".part")
        barrier = Barrier(4, timeout=5)
        lock = Lock()
        calls = []
        active = peak = 0

        def response(url, timeout):
            nonlocal active, peak
            name = url.rsplit("/", 1)[-1]
            with lock:
                active += 1
                peak = max(peak, active)
                calls.append(name)
                first = len(calls) <= 4
            if first:
                barrier.wait()
            with lock:
                active -= 1
            if name == names[1]:
                part.write_bytes(b"bad")
                raise OSError("offline failure")
            return BytesIO(body)

        self.net.side_effect = response
        with patch.object(pps, "_download_progress", side_effect=AssertionError):
            ready = archive.prefetch_crops(["bad", *names, *names], self.cache)
        self.assertEqual(peak, 4)
        self.assertCountEqual(calls, [n for n in names if n != names[2]])
        self.assertEqual(ready, [self.cache / n for n in names if n != names[1]])
        self.assertTrue(all(h5py.is_hdf5(p) for p in ready))
        self.assertFalse(part.exists())
        self.assertIn(f"预拉取跳过 {names[1]}：offline failure\n", self.err.getvalue())
        self.assertIn("\r  并发下载：已完成 6/7 个文件", self.err.getvalue())
        self.assertIn(f"累计 {6*len(body)/1048576:.1f} MB", self.err.getvalue())
        self.assertTrue(self.err.getvalue().endswith("KB/s\n"))

    def test_single_file_original_call_and_progress(self):
        cached = self.cache / crop(1)
        with h5py.File(cached, "w"):
            pass
        path = self.cache / crop(2)
        self.net.side_effect = [BytesIO(cached.read_bytes())]
        with (patch.object(archive, "ThreadPoolExecutor", side_effect=AssertionError),
              patch.object(archive, "crop_path", wraps=archive.crop_path) as fetch,
              patch.object(pps, "save_download", wraps=pps.save_download) as save):
            self.assertEqual(archive.prefetch_crops([cached.name, path.name], self.cache), [cached, path])
            self.assertEqual(archive.prefetch_crops([cached.name, path.name], self.cache), [cached, path])
        fetch.assert_called_once_with(archive.parse_crop(path.name), self.cache)
        self.assertNotIn("progress_cb", save.call_args.kwargs)
        self.assertIn(f"\r  正在下载 {path.name}", self.err.getvalue())
        self.assertNotIn("并发下载", self.err.getvalue())

    def test_single_failure_removes_partial(self):
        part = self.cache / (crop(1) + ".part")
        part.touch()

        def fail(item, cache):
            self.assertIs(current_thread(), main_thread())
            raise ValueError("bad crop")

        with patch.object(archive, "crop_path", fail):
            self.assertEqual(archive.prefetch_crops([crop(1), crop(1)], self.cache), [])
        self.assertFalse(part.exists())
        self.assertIn("bad crop", self.err.getvalue())

    def test_callback_includes_incomplete_read_and_resume(self):
        sizes = []
        first = BytesIO()
        first.read = unittest.mock.Mock(side_effect=[b"ab", IncompleteRead(b"cde")])
        last = BytesIO(b"f")
        last.status = 206
        last.headers = {"Content-Range": "bytes 5-5/6"}
        path = self.cache / crop(1)
        with patch.object(pps, "_download_progress", side_effect=AssertionError):
            pps.save_download(None, path, opener=lambda start: last if start else first,
                              progress_cb=sizes.append)
        self.assertEqual(sizes, [2, 3, 1])
        self.assertEqual(path.read_bytes(), b"abcdef")
        self.assertEqual(self.err.getvalue(), "")

    def test_menu_mixed_selection_before_serial_render(self):
        public = "NOAA TC PRIMED"
        sources = [public, "PPS", public, "PPS Research", public, public]
        utc = "2024-10-29T12:00:00Z"
        rows = [dict(name=crop(i), utc=utc, sensor="gmi", source=s) for i, s in enumerate(sources)]
        (self.cache / crop(2)).touch()
        data = dict(storm="Test", start=utc, end=utc, overpasses=rows)
        order = []

        def prefetch(names, cache, max_workers):
            self.assertEqual(names, [crop(0), crop(4)])
            self.assertEqual((cache, max_workers), (self.cache, 4))
            order.append("prefetch")

        def render(command, jobs, options, track):
            self.assertEqual([job[job.index("--overpass")+1] for job in jobs], [crop(i) for i in range(5)])
            order.append("render")
            return 0

        before = sys.path.copy()
        with (patch.object(launcher, "MICROWAVE", self.root),
              patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(data))),
              patch.object(launcher, "online_microwave_args", return_value=[]),
              patch.object(launcher, "render_jobs", render),
              patch.object(archive, "prefetch_crops", prefetch),
              patch("builtins.input", side_effect=["2420", "", "1-5"]),
              redirect_stdout(StringIO())):
            launcher.historical_session([], SimpleNamespace(sensor="auto"), False)
        self.assertEqual(order, ["prefetch", "render"])
        self.assertEqual(sys.path, before)

    def test_menu_less_than_two_uncached_public_files(self):
        sources = ["PPS NRT", "NOAA TC PRIMED", "NOAA TC PRIMED", "PPS Research"]
        rows = [dict(name=crop(i), utc="t", source=s) for i, s in enumerate(sources)]
        (self.cache / crop(2)).touch()
        with patch.object(archive, "prefetch_crops") as fetch:
            for choice in ("all", "1,3,4", "2"):
                selections = launcher.selected_overpasses(rows, choice)
                launcher.prefetch_tc_primed(rows, selections, self.cache)
            fetch.assert_not_called()
