from concurrent.futures import Future
from contextlib import redirect_stderr
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, current_thread, main_thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from 云图制图 import cloud_h5 as gk, cloud_inputs as ci

T = datetime(2024, 10, 30, 3, tzinfo=UTC)
CENTER = (37.2, 126.7)
BANDS = [3, 7, 8, 13, 15]


class TTY(StringIO):
    def isatty(self):
        return True


class Peak:
    """首批必须同时在途，后续只计数，不靠休眠猜测调度顺序。"""
    def __init__(self, count=4):
        self.barrier = Barrier(count, timeout=5)
        self.lock = Lock()
        self.active = self.peak = 0
        self.calls = []

    def visit(self, path):
        with self.lock:
            self.calls.append(path)
            self.active += 1
            self.peak = max(self.peak, self.active)
            first = len(self.calls) <= self.barrier.parties
        if first:
            self.barrier.wait()
        with self.lock:
            self.active -= 1
        return path


def missing(code=404):
    return HTTPError("https://example.invalid", code, "missing", {}, None)


class Downloads(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.net = self.enterContext(patch.object(ci, "urlopen", side_effect=AssertionError))
        self.err = self.enterContext(redirect_stderr(TTY()))

    def find_gk(self, mode):
        channels = set(gk.specs.channels("GK2A", BANDS).values())
        keys = {gk.filename(T, c, mode) for c in channels}
        with patch.object(gk, "list_hour", return_value=keys):
            return gk._find_gk(T, lambda t: (CENTER, BANDS, 100), self.cache, mode, False)

    def test_target_and_la_probe_before_pool(self):
        for mode in ("Target", "LA"):
            for covers in (False, True):
                peak = Peak()
                checked = Event()
                first = (ci.filename(T, 7, "R301") if mode == "Target"
                         else gk.filename(T, "IR105", mode))

                def fetch(url, dest, validator=None):
                    if dest.name == first:
                        self.assertIs(current_thread(), main_thread())
                        return dest
                    self.assertTrue(checked.is_set())
                    return peak.visit(dest)

                def coverage(header, center, width):
                    self.assertEqual(header.name, first)
                    checked.set()
                    return covers

                with (self.subTest(mode=mode, covers=covers),
                      patch.object(ci, "download", side_effect=fetch) as calls,
                      patch.object(ci, "read_hsd_header", side_effect=lambda p: p),
                      patch.object(gk, "validate_gk", side_effect=lambda p: p),
                      patch.object(ci, "target_covers", side_effect=coverage)):
                    if mode == "Target":
                        keys = {ci.filename(T, b, "R301") for b in BANDS}
                        scene = ci._target(T, keys, CENTER, BANDS, 100, self.cache)
                    else:
                        scene = self.find_gk(mode)
                    self.assertTrue(checked.is_set())
                    self.assertEqual(calls.call_count, 5 if covers else 1)
                    self.assertEqual(peak.peak, 4 if covers else 0)
                    self.assertEqual(bool(scene), covers)

    def test_target_and_gk_missing_channel(self):
        def fetch(url, dest, validator=None):
            if current_thread() is main_thread():
                return dest
            raise missing(403)

        with (patch.object(ci, "download", side_effect=fetch),
              patch.object(ci, "read_hsd_header"), patch.object(gk, "validate_gk"),
              patch.object(ci, "target_covers", return_value=True)):
            keys = {ci.filename(T, b, "R301") for b in BANDS}
            self.assertIsNone(ci._target(T, keys, CENTER, BANDS, 100, self.cache))
            self.assertIsNone(self.find_gk("LA"))
            self.assertIsNone(self.find_gk("FD"))

    def test_fldk_probe_and_cross_band_order(self):
        peak = Peak()
        probe = ci.filename(T, 8, "FLDK", 2)
        probed = Event()

        def fetch(t, mode, name, cache):
            if name == probe:
                self.assertIs(current_thread(), main_thread())
                probed.set()
                return cache / name
            self.assertTrue(probed.is_set())
            return peak.visit(cache / name)

        segs = {3: [4, 2, 4], 8: [5, 2], 13: [3, 1]}
        with patch.object(ci, "_fetch", side_effect=fetch) as calls:
            scene = ci.fetch_fldk(T, [13, 8, 3, 8], segs, self.cache)
        self.assertEqual(peak.peak, 4)
        self.assertEqual(calls.call_count, 6)
        self.assertEqual(scene.files, {b: [self.cache / ci.filename(T, b, "FLDK", s) for s in parts]
                                       for b, parts in segs.items()})

    def test_fldk_legacy_parallel_and_cached_full(self):
        cached = self.cache / ci.filename(T, 3, "FLDK")
        cached.touch()
        peak = Peak()

        def fetch(t, mode, name, cache):
            if name == cached.name:
                return cached
            if "_S0101" not in name:
                self.assertEqual(name, ci.filename(T, 7, "FLDK", 2))
                self.assertIs(current_thread(), main_thread())
                raise missing()
            return peak.visit(cache / name)

        with patch.object(ci, "_fetch", side_effect=fetch) as calls:
            scene = ci.fetch_fldk(T, BANDS, [3, 2], self.cache)
        self.assertEqual(peak.peak, 4)
        self.assertEqual(calls.call_count, 6)
        self.assertEqual(scene.files, {b: [self.cache / ci.filename(T, b, "FLDK")] for b in BANDS})

    def test_fldk_partial_missing_only_cancels_one_band(self):
        (self.cache / ci.filename(T, 15, "FLDK", 5)).touch()
        finished = Event()
        failed = Event()
        barrier = Barrier(4, timeout=5)
        seen = []

        def fetch(t, mode, name, cache):
            seen.append(name)
            if "_S0101" in name:
                self.assertTrue(finished.is_set())
            elif "_B13_" in name:
                finished.set()
            else:
                self.assertIsNot(current_thread(), main_thread())
                barrier.wait()
                if "_S0110" in name:
                    raise missing()
                self.assertTrue(failed.wait(5))
            return cache / name

        original = Future.cancel

        count = 0

        def cancel(future):
            nonlocal count
            result = original(future)
            if result:
                count += 1
                if count == 6:
                    failed.set()
            return result

        with patch.object(ci, "_fetch", side_effect=fetch), patch.object(Future, "cancel", cancel):
            scene = ci.fetch_fldk(T, [8, 13], {8: range(1, 11), 13: [2]}, self.cache)
        self.assertTrue(failed.is_set())
        self.assertNotIn(ci.filename(T, 8, "FLDK", 10), seen)
        self.assertEqual(scene.files, {8: [self.cache / ci.filename(T, 8, "FLDK")],
                                       13: [self.cache / ci.filename(T, 13, "FLDK", 2)]})

    def test_fldk_cached_segment_and_missing_full_propagates(self):
        cached = self.cache / ci.filename(T, 13, "FLDK", 3)
        cached.touch()
        error = missing(403)
        with (patch.object(ci, "_fetch", side_effect=[cached, missing(), error]) as fetch,
              patch.object(ci, "ThreadPoolExecutor", side_effect=AssertionError),
              self.assertRaises(HTTPError) as raised):
            ci.fetch_fldk(T, [13], [2, 3], self.cache)
        self.assertIs(raised.exception, error)
        self.assertEqual(fetch.call_args_list[0].args[2], cached.name)

    def test_required_failure_cancels_queue_and_joins_writers(self):
        barrier = Barrier(4, timeout=5)
        cancelled = Event()
        error = missing(500)
        original = Future.cancel
        writers = []
        queued = set()

        def cancel(future):
            if original(future):
                queued.add(future)
                if len(queued) == 8:
                    cancelled.set()
                return True
            return False

        def fetch(i):
            self.assertLess(i, 4)
            barrier.wait()
            if i == 2:
                raise error
            writers.append(current_thread())
            part = self.cache / f"{i}.part"
            with part.open("wb") as out:
                self.assertTrue(cancelled.wait(5))
                out.write(b"finished")
            part.unlink()
            return self.cache / str(i)

        tasks = [(self.cache / str(i), lambda i=i: fetch(i)) for i in range(12)]
        with patch.object(Future, "cancel", cancel), self.assertRaises(HTTPError) as raised:
            ci._download_many(tasks)
        self.assertIs(raised.exception, error)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(len(writers), 3)
        self.assertFalse(any(t.is_alive() for t in writers))
        self.assertEqual(list(self.cache.glob("*.part")), [])
        self.assertTrue(self.err.getvalue().endswith("\n"))

    def test_fd_parallel_warnings_and_progress(self):
        peak = Peak()
        total = 151 * 1048576
        cached = self.cache / gk.filename(T, "VI006", "FD")
        cached.touch()
        channels = ["IR105", "IR123", "SW038", "WV063"]
        for channel in channels:
            part = self.cache / (gk.filename(T, channel, "FD") + ".part")
            with part.open("wb") as f:
                f.truncate(total - 262144)

        def response(req, timeout):
            peak.visit(req.full_url)
            body = BytesIO(bytes(262144))
            body.status = 206
            body.headers = {"Content-Range": f"bytes {total-262144}-{total-1}/{total}"}
            return body

        self.net.side_effect = response
        with patch.object(gk, "validate_gk", return_value=True) as validate:
            scene = self.find_gk("FD")
        self.assertEqual(validate.call_count, 5)
        self.assertEqual(peak.peak, 4)
        self.assertEqual(list(scene.files), channels + ["VI006"])
        self.assertEqual(scene.files["VI006"], [cached])
        text = self.err.getvalue()
        for channel in channels:
            name = gk.filename(T, channel, "FD")
            self.assertIn(f"正在下载大文件 {name}，总大小 151.0 MB\n", text)
        self.assertEqual(text.count("正在下载大文件"), 4)
        self.assertIn("\r  并发下载：已完成 4/4 个文件  累计 1.0 MB", text)
        self.assertTrue(text.endswith("KB/s\n"))

    def test_throttled_tty_line_break_before_warning(self):
        with patch.object(ci.time, "monotonic", side_effect=[0, .1, .25, .3, .5]):
            progress = ci.DownloadProgress(2)
            progress.update(262144)
            self.assertEqual(self.err.getvalue(), "")
            progress.update(262144)
            progress.update(524288, completed=True)
            progress.message("大文件")
            progress.update(completed=True, final=True)
        text = self.err.getvalue()
        self.assertEqual(text.count("\r"), 2)
        self.assertIn("累计 0.5 MB  2048 KB/s\n大文件\n", text)
        self.assertTrue(text.endswith("累计 1.0 MB  2048 KB/s\n"))

    def test_one_uncached_keeps_original_progress(self):
        paths = [self.cache / str(i) for i in range(3)]
        paths[0].touch()
        paths[2].touch()
        body = BytesIO(b"abc")
        body.status = 200
        body.headers = {"Content-Length": "3"}
        self.net.side_effect = [body]
        tasks = [(p, lambda p=p: ci.download("https://example.invalid", p, lambda path: True))
                 for p in paths]
        with (patch.object(ci, "ThreadPoolExecutor", side_effect=AssertionError),
              patch.object(ci.time, "monotonic", side_effect=[0, 0, 1])):
            self.assertEqual(ci._download_many(tasks), paths)
        self.assertIn("\r1  ", self.err.getvalue())
        self.assertNotIn("并发下载", self.err.getvalue())
