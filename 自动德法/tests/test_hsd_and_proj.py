import bz2
from datetime import timedelta
from http.client import IncompleteRead
import io
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hsd_inputs as h
from hsd_inputs import local_xy, xy_to_latlon


def fixture(band=13):
    data = bytearray()
    for i, size in enumerate([282, 50, 127, 139, 147, 259, 47, 61, 49, 65550, 259], 1):
        block = bytearray(size)
        struct.pack_into("<BI" if i == 10 else "<BH", block, 0, i, size)
        if i == 2:
            struct.pack_into("<HHH", block, 3, 16, 3, 2)
        if i == 3:
            struct.pack_into("<dIIffddd", block, 3, 140.7, 20466275, 20466275,
                             1.6, 551.6, 42164, 6378.137, 6356.7523)
        if i == 5:
            struct.pack_into("<HdHHH", block, 3, band, 10, 12, 65535, 65534)
            struct.pack_into("<5d", block, 19, .01, -1., .1, .999, 1e-6)
            struct.pack_into("<3d", block, 83, 299792458., 6.62607015e-34, 1.380649e-23)
        if i == 7:
            struct.pack_into("<BBH", block, 3, 10, 2, 551)
        data.extend(block)
    return bytes(data) + struct.pack("<6H", 65534, 65535, 100, 0, 1100, 200)


class TestInputs(unittest.TestCase):
    def test_visible(self):
        m, raw = h.parse_hsd(fixture(4))
        self.assertEqual(m["albedo_coeff"], .1)
        np.testing.assert_allclose(h.calibrate(raw, m),
                                   [[np.nan, np.nan, 0], [np.nan, 1, .1]])
        for band in range(1, 17):
            res = "05" if band == 3 else "10" if band in (1, 2, 4) else "20"
            self.assertIn(f"B{band:02}_FLDK_R{res}_S0110", h.segment_url(h.SWITCH, band, 1))
        m.update(CFAC=40932550, LFAC=40932550, COFF=2., LOFF=1102., first_line=1101)
        self.assertAlmostEqual(float(h.sample([(m, raw)], 0., 140.7)), 1.)

    def test_projection(self):
        lat = np.array([-12., -9., -15., 50.])
        lon = np.array([179., -179., 174., 12.])
        x, y = local_xy(lat, lon, -12, 179)
        np.testing.assert_allclose(xy_to_latlon(x, y, -12, 179), [lat, lon], atol=1e-10)
        self.assertAlmostEqual(float(np.hypot(x[0], y[0])), 0)
        self.assertTrue(np.isnan(h.project(0, -39.3)[0]))

    def test_header_planck_and_nearest(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, raw in [("file.DAT", fixture()), ("file.DAT.bz2", bz2.compress(fixture()))]:
                path = Path(tmp)/name
                path.write_bytes(raw)
                m, counts = h.read_hsd(path)
                self.assertEqual((m["first_line"], m["segment_num"]), (551, 2))
                tb = h.calibrate(counts, m)
                self.assertTrue(np.isnan(tb.ravel()[:4]).all())
                eff = 1438.7768775 / np.log1p(1191.0429724/10)
                expected = .1 + .999*eff + 1e-6*eff**2 - 273.15
                self.assertAlmostEqual(tb[1, 1], expected, places=5)
                self.assertAlmostEqual(float(h.sample([(m, counts)], 0., 140.7)), expected, places=5)

    def test_routing(self):
        self.assertIn("himawari8", h.segment_url(h.SWITCH-timedelta(minutes=10), 7, 1))
        self.assertTrue(h.segment_url(h.SWITCH, 16, 10).endswith(
            "2022/12/13/0500/HS_H09_20221213_0500_B16_FLDK_R20_S1010.DAT.bz2"))
        self.assertEqual(h.required_segments(np.array([-1., 1.]), 140.7), [5, 6])
        with patch.object(h, "fetch", side_effect=[HTTPError("", 404, "", {}, None), "ok"]) as f:
            time, files = h.download("latest", 13, [4])
            self.assertEqual(files, ["ok"])
            self.assertEqual(f.call_args_list[0].args[0], h.segment_url(time+timedelta(minutes=10), 13, 4))

    def test_full_disk_s0101_routing(self):
        early = h.SEGMENT_START - timedelta(minutes=10)
        full_url = h.segment_url(early, 13, None)
        self.assertTrue(full_url.endswith(
            "2019/12/09/1800/HS_H08_20191209_1800_B13_FLDK_R20_S0101.DAT.bz2"))
        with self.assertRaisesRegex(ValueError, "需要 B01–16 和分段 1–10"):
            h.segment_url(early, 17, None)
        with self.assertRaisesRegex(ValueError, "需要 B01–16 和分段 1–10"):
            h.segment_url(early, 13, 11)
        self.assertEqual(h.band_urls(early, 13, [5, 6]), [full_url])

        with tempfile.TemporaryDirectory() as tmp:
            seg_urls = [h.segment_url(early, 13, s) for s in (5, 6)]
            for u in seg_urls:
                (Path(tmp) / u.rsplit("/", 1)[-1]).write_bytes(b"ok")
            self.assertEqual(h.band_urls(early, 13, [5, 6], tmp), seg_urls)
            (Path(tmp) / full_url.rsplit("/", 1)[-1]).write_bytes(b"full")
            self.assertEqual(h.band_urls(early, 13, [5, 6], tmp), [full_url])
            later_full = h.segment_url(h.SEGMENT_START, 13, None)
            (Path(tmp) / later_full.rsplit("/", 1)[-1]).write_bytes(b"full")
            self.assertEqual(h.band_urls(h.SEGMENT_START, 13, [5, 6], tmp), [later_full])

        with patch.object(h, "fetch_many", return_value=["full"]) as fm:
            time, files = h.download("2016-07-06T06:00Z", 13, [5, 6], None)
            self.assertEqual(files, ["full"])
            fm.assert_called_once_with([h.segment_url(time, 13, None)], None)

        mid = h.SEGMENT_START
        mid_full = h.segment_url(mid, 13, None)
        mid_segs = [h.segment_url(mid, 13, s) for s in (5, 6)]
        with patch.object(h, "fetch_many", side_effect=[HTTPError("", 404, "", {}, None), ["full"]]) as fm:
            _, files = h.download(mid.isoformat(), 13, [5, 6], None)
            self.assertEqual(files, ["full"])
            self.assertEqual([c.args[0] for c in fm.call_args_list], [mid_segs, [mid_full]])

        for ts in (h.SWITCH, h.SWITCH + timedelta(minutes=10)):
            with patch.object(h, "fetch_many", side_effect=HTTPError("", 404, "", {}, None)) as fm:
                with self.assertRaises(HTTPError):
                    h.download(ts.isoformat(), 13, [5, 6], None)
                self.assertEqual(fm.call_count, 1)

    def test_fetch_many(self):
        barrier = threading.Barrier(2, timeout=5)

        def get(url, cache):
            barrier.wait()
            return Path(cache)/Path(url).name

        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = ["https://example.org/"+name for name in "abc"]
            (Path(tmp)/"c").write_bytes(b"cached")
            with patch.object(h, "fetch", side_effect=get) as fetch:
                paths = h.fetch_many([b, c, a, b], tmp)
            self.assertEqual([p.name for p in paths], list("bcab"))
            self.assertCountEqual([call.args[0] for call in fetch.call_args_list], [a, b])
            with patch.object(h, "ThreadPoolExecutor", side_effect=AssertionError), patch.object(
                    h, "fetch") as fetch:
                h.fetch_many([c, c], tmp, refresh=True)
                fetch.assert_called_once_with(c, tmp, refresh=True)

    def test_fetch_many_error(self):
        error = HTTPError("", 404, "", {}, None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "fetch", side_effect=error):
            with self.assertRaises(HTTPError) as caught:
                h.fetch_many(["https://example.org/a", "https://example.org/b"], tmp)
            self.assertIs(caught.exception, error)

    def test_missing_length(self):
        response = io.BytesIO(b"abc")
        response.status, response.headers = 200, {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "urlopen", return_value=response):
            with self.assertRaisesRegex(OSError, "缺少有效 Content-Length"):
                h.fetch("https://example.org/seg", tmp)

    def test_auto_resume(self):
        for failure in (None, IncompleteRead(b"bc", 5), TimeoutError()):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                first, rest = io.BytesIO(b"abc"), io.BytesIO(b"def")
                first.headers = {"Content-Length": "6"}
                first.status = 200
                if failure:
                    prefix = b"a" if isinstance(failure, IncompleteRead) else b"abc"
                    first.read = unittest.mock.Mock(side_effect=[prefix, failure])
                rest.status = 206
                rest.headers = {"Content-Length": "3", "Content-Range": "bytes 3-5/6"}
                with patch.object(h, "urlopen", side_effect=[first, rest]) as open_url:
                    path = h.fetch("https://example.org/seg", tmp)
                self.assertEqual(open_url.call_count, 2)
                self.assertEqual(open_url.call_args_list[0].args[0].get_method(), "GET")
                self.assertEqual(open_url.call_args.args[0].get_header("Range"), "bytes=3-")
                self.assertEqual(path.read_bytes(), b"abcdef")
                self.assertFalse((Path(tmp)/"seg.part").exists())

    def test_process_private_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)/"seg.part.123"
            other.write_bytes(b"unrelated")
            get = io.BytesIO(b"abcdef")
            get.headers = {"Content-Length": "6"}
            get.status = 200
            with patch.object(h.os, "getpid", return_value=456), patch.object(
                    h, "urlopen", side_effect=[get]) as opened, patch.object(
                    h.os, "replace", wraps=h.os.replace) as publish:
                dest = h.fetch("https://example.org/seg", tmp)
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(opened.call_args.args[0].get_method(), "GET")
            publish.assert_called_once_with(Path(tmp)/"seg.part.456", dest)
            self.assertEqual(dest.read_bytes(), b"abcdef")
            self.assertEqual(other.read_bytes(), b"unrelated")

    def test_resume_rejects_inconsistent_response(self):
        for status in (200, 206):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/"seg.part").write_bytes(b"abc")
                head, get = io.BytesIO(), io.BytesIO(b"def")
                head.headers = {"Content-Length": "6"}
                get.status = status
                get.headers = {"Content-Length": "3", "Content-Range": "bytes 2-4/6"}
                with patch.object(h, "urlopen", side_effect=[head, get]), self.assertRaises(OSError):
                    h.fetch("https://example.org/seg", tmp)
                self.assertFalse((Path(tmp)/"seg").exists())

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp)/"seg.part"
            part.write_bytes(b"abc")
            head, get = io.BytesIO(), io.BytesIO(b"def")
            head.headers = {"Content-Length": "6"}
            get.status = 206
            get.headers = {"Content-Length": "3", "Content-Range": "bytes 3-5/6"}
            with patch.object(h, "urlopen", side_effect=[head, get]) as open_url:
                path = h.fetch("https://example.org/seg", tmp)
                self.assertEqual(open_url.call_args.args[0].get_header("Range"), "bytes=3-")
                self.assertEqual(open_url.call_args_list[0].args[0].get_method(), "HEAD")
                self.assertFalse(part.exists())
                self.assertEqual(path.read_bytes(), b"abcdef")
                self.assertEqual(h.fetch("https://example.org/seg", tmp), path)
                self.assertEqual(open_url.call_count, 2)
