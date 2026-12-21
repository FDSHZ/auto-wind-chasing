import bz2
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from 云图制图 import cloud_inputs as ci

DAY = datetime(2026, 10, 29, 3, tzinfo=UTC)
CENTER = (0, 140.7)


def hsd_bytes(counts=None, band=3, first=1, segment=1, total=1, utc=DAY, area="FLDK", bits=16):
    if counts is None:
        counts = np.full((128, 128), 800, "<u2")
    counts = np.asarray(counts, "<u2")
    rows, cols = counts.shape
    blocks = [None]
    for i, length in enumerate((282, 50, 127, 139, 147, 259, 47, 61, 45, 47, 259), 1):
        block = bytearray(length)
        struct.pack_into("<BI" if i == 10 else "<BH", block, 0, i, length)
        blocks.append(block)
    mjd = (utc-datetime(1858,11,17,tzinfo=UTC)).total_seconds()/86400
    struct.pack_into("<HB16s16s4s2sHdddII", blocks[1], 3, 11, 0, b"Himawari-9", b"JMA",
                     area.encode(), b"  ", utc.hour*100+utc.minute, mjd, mjd, mjd,
                     sum(map(len, blocks[1:])), counts.nbytes)
    struct.pack_into("<3H", blocks[2], 3, bits, cols, rows)
    struct.pack_into("<dIIff3d", blocks[3], 3, 140.7, 20466275, 20466275,
                     (cols+1)/2, (rows*total+1)/2, 42164., 6378.137, 6356.7523)
    struct.pack_into("<HdHHH2d", blocks[5], 3, band, 10.4, 12, 60001, 60002, 0.01, 0)
    if band <= 6:
        struct.pack_into("<d", blocks[5], 35, 0.1)
    else:
        struct.pack_into("<3d", blocks[5], 35, 0, 1, 0)
        struct.pack_into("<3d", blocks[5], 83, 299792458., 6.62607015e-34, 1.380649e-23)
    struct.pack_into("<BBH", blocks[7], 3, total, segment, first)
    return b"".join(blocks[1:]) + counts.tobytes()


class Response(BytesIO):
    def __init__(self, body, status=200, cr=None, length=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}
        if cr:
            self.headers["Content-Range"] = cr


def http_error(code):
    return HTTPError("https://example.invalid", code, "", {}, None)


class OfflineTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ci.ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.url = "https://example.invalid/scene.DAT.bz2"
        self.dest = self.root / "scene.DAT.bz2"
        self.part = self.root / "scene.DAT.bz2.part"
        self.net = self.enterContext(patch.object(ci, "urlopen", side_effect=AssertionError("禁止真实网络")))
        self.enterContext(patch.object(ci.time, "sleep"))

    def write(self, name, **kwargs):
        path = self.root / name
        data = hsd_bytes(**kwargs)
        path.write_bytes(bz2.compress(data) if name.endswith(".bz2") else data)
        return path


class HSDTests(OfflineTest):
    def test_b03_memory_bound(self):
        # 虚拟大文件只生成每次 read 的数据，记录跳行距离和单次读取上限。
        class Rows:
            def __init__(self):
                self.offset = self.largest = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def seek(self, pos):
                self.offset = pos

            def read(self, n):
                self.largest = max(n, self.largest)
                if n > ci.CHUNK:
                    raise AssertionError("小窗口读取超限")
                self.offset += n
                return bytes(n)

        header = ci.read_hsd_header(self.write("small.DAT"))
        for height, name in ((2200, "segment.DAT.bz2"), (22000, "full.DAT")):
            stream = Rows()
            meta = dict(header, columns=22000, lines=height, LOFF=height/2, COFF=11000)
            with patch.object(ci, "_stream", return_value=stream), \
                 patch.object(ci, "read_hsd_header", return_value=meta):
                result = ci.sample_band_bilinear([name], [0], [140.7])
            self.assertEqual(result[0], 0)
            self.assertLessEqual(stream.largest, ci.CHUNK)
            self.assertEqual(stream.offset, meta["header_size"] + (height//2+2)*44000)

    def test_header_only_and_window(self):
        header = hsd_bytes()[:-128*128*2]
        for compressed in (False, True):
            p = self.root / ("tiny.DAT.bz2" if compressed else "tiny.DAT")
            p.write_bytes(bz2.compress(header) if compressed else header)
            m = ci.read_hsd_header(p)
            self.assertEqual(m["header_size"], len(header))
            self.assertTrue(ci.target_covers(m, CENTER, 100))
            self.assertFalse(ci.target_covers(m, CENTER, 400))
            self.assertFalse(ci.target_covers(m, (0, -10), 100))
            with patch.object(ci, "_tiles", side_effect=AssertionError):
                self.assertTrue(np.isnan(ci.sample_band_bilinear([p], [20], [140])).all())

    def test_clipped_read_and_planck(self):
        for name in ("x.DAT", "x.DAT.bz2"):
            p = self.write(name, counts=np.full((1300, 600), 1000), band=13)
            with patch.object(ci, "_calibrate", wraps=ci._calibrate) as calibrate:
                sampled = ci.sample_band_bilinear([p], [[0]], [[140.7]])
            self.assertEqual(sampled.dtype, np.float32)
            self.assertEqual(calibrate.call_args.args[0].shape, (5, 5))
            wave = 10.4e-6
            ref = 0.01438776877/(wave*np.log1p(1.191042972e-16/wave**5/1e7))-273.15
            self.assertAlmostEqual(float(sampled[0,0]), ref, places=3)

    def test_weighted_interpolation_and_flags(self):
        p = self.write("a.DAT", counts=[[100, 200, 60001, 60002], [300, 65535, 65534, 65535]])
        coords = (np.array([1.25, 1.5, 1.5, 1, 2]), np.array([1.5, 1.5, 3.5, 1, 1]))
        with patch.object(ci.hsd, "project", return_value=coords):
            data = ci.sample_band_bilinear([p], *coords)
        np.testing.assert_allclose(data, [(0.1*3+0.2*3+0.3)/7, .2, np.nan, .1, .3], atol=1e-6)

    def test_segment_seam(self):
        a = self.write("a.DAT", counts=[[100,200],[300,400]], total=2)
        b = self.write("b.DAT.bz2", counts=[[500,600],[700,800]], first=3, total=2, segment=2)
        coords = (np.array([2.,2.25,2.5,2.75,3.]), np.full(5,1.5))
        with patch.object(ci.hsd, "project", return_value=coords):
            result = ci.sample_band_bilinear([b,a], *coords)
        np.testing.assert_allclose(result, [.35,.40,.45,.50,.55], atol=1e-6)

    def test_local_scenes(self):
        paths = [self.write(ci.filename(DAY, 3, f"R30{i}")) for i in range(1,5)]
        self.write(ci.filename(DAY, 13, "R302").removesuffix(".bz2"), band=13)
        self.write("renamed.DAT", band=8, area="R303")
        self.write(ci.filename(DAY, 13, "FLDK", 4), band=13)
        scenes = ci.local_scenes(self.root)
        self.assertEqual(scenes[0].mode, "FLDK")
        self.assertEqual([s.utc for s in scenes[1:]], [DAY+timedelta(seconds=150*i) for i in range(4)])
        self.assertEqual(set(scenes[2].files), {3,13})
        self.assertEqual(set(scenes[3].files), {3,8})
        self.assertEqual(ci.local_scenes(paths)[0].satellite, "H09")
        self.assertEqual(ci.local_scenes(paths[0])[0].mode, "Target")
        # 2025 年葵花 8 号接替期本地文件保留真实 H08 标签（文件名及头块识别）。
        h08_time = datetime(2025, 8, 1, 3, tzinfo=UTC)
        h08_name = "HS_H08_20250801_0300_B13_FLDK_R20_S0310.DAT.bz2"
        h08_file = self.write(h08_name, band=13, utc=h08_time)
        self.assertEqual(ci.local_scenes([h08_file])[0].satellite, "H08")

    def test_sun(self):
        t = datetime(2003,10,17,19,30,30,tzinfo=UTC)
        z = ci.solar_zenith(39.742476, -105.1786, t)
        self.assertAlmostEqual(z, 50.128, delta=.05)
        grid = ci.solar_zenith_grid(np.array([0,0]), np.array([140.7,-219.3]), DAY)
        np.testing.assert_allclose(grid, ci.solar_zenith(*CENTER, DAY), atol=1e-6)
        self.assertLess(grid[0], 20)
        self.assertGreater(ci.solar_zenith(*CENTER, DAY+timedelta(hours=12)), 150)


class ArchiveTests(OfflineTest):
    def test_target_checks_ir_before_visible(self):
        names = {ci.filename(DAY, b, "R301") for b in (3, 13)}
        infrared = self.write(ci.filename(DAY, 13, "R301"), band=13)
        with patch.object(ci, "_fetch", return_value=infrared) as fetch:
            self.assertIsNone(ci._target(DAY, names, CENTER, {3, 13}, 800, self.root))
            fetch.assert_called_once_with(DAY, "Target", infrared.name, self.root)

    def test_slot_cache_regions_segments_and_fallback(self):
        t = DAY + timedelta(seconds=450)
        def cached(**kwargs):
            return ci.is_slot_cached(t, {3, 13}, self.root, center=CENTER, width=100, **kwargs)

        self.write(ci.filename(t, 3, "R303"))
        self.write(ci.filename(t, 13, "R304"), band=13)
        self.write(ci.filename(t, 3, "R304") + ".part")
        self.assertFalse(cached())
        self.write(ci.filename(t, 3, "R304"))
        self.assertTrue(cached())
        self.assertFalse(cached(target=False))
        self.assertFalse(ci.is_slot_cached(t, {3, 13}, self.root, center=CENTER, width=800))
        fallback = DAY + timedelta(minutes=10)
        self.write(ci.filename(fallback, 3, "FLDK"))
        self.write(ci.filename(fallback, 13, "FLDK", 5), band=13)
        self.assertFalse(cached(target=False))
        self.write(ci.filename(fallback, 13, "FLDK", 6), band=13)
        self.assertTrue(cached(target=False))

    def test_start_switch_and_keys(self):
        self.assertEqual(ci.satellite(ci.START), "H08")
        self.assertEqual(ci.satellite(ci.SWITCH-timedelta(seconds=1)), "H08")
        self.assertEqual(ci.satellite(ci.SWITCH), "H09")
        with self.assertRaises(ValueError):
            ci.satellite(ci.START-timedelta(seconds=1))
        self.assertEqual(ci.filename(DAY, 3, "R302"), "HS_H09_20261029_0300_B03_R302_R05_S0101.DAT.bz2")
        self.assertIn("_R10_", ci.filename(DAY, 4, "FLDK", 1))
        self.assertIn("_R20_", ci.filename(DAY, 13, "FLDK", 1))

    def test_target_xml_and_latest(self):
        name = ci.filename(DAY, 3, "R303")
        listing = f'<ListBucketResult xmlns="urn:s3"><Contents><Key>prefix/{name}</Key></Contents></ListBucketResult>'
        self.net.side_effect = [Response(listing.encode()), Response(bz2.compress(hsd_bytes()))]
        scene = ci.fetch_scene(DAY+timedelta(seconds=450), lambda t: (CENTER, [3,3], 100),
                               self.root, latest=True)
        self.assertEqual(scene.utc, DAY+timedelta(minutes=5))
        self.assertEqual(scene.mode, "Target")
        self.assertIn("list-type=2&prefix=AHI-L1b-Target/2026/10/29/0300/", self.net.call_args_list[0].args[0])
        self.assertTrue(self.net.call_args_list[1].args[0].full_url.endswith("/0300/"+name))
        self.assertEqual(self.net.call_count, 2)

    def test_target_overflow_replans_fldk(self):
        t = DAY+timedelta(seconds=450)
        name = ci.filename(t, 3, "R304")
        self.write(name)
        with patch.object(ci, "list_slot", return_value={name}), patch.object(ci, "fetch_fldk") as fldk:
            ci.fetch_scene(t, lambda x: (CENTER, {3} if x==t else {13}, 2400), self.root)
        dt, bands, segments, _ = fldk.call_args.args
        self.assertEqual(dt, DAY+timedelta(minutes=10))
        self.assertEqual(bands, {13})
        self.assertEqual(segments, [4,5,6,7])

    def test_latest_incomplete_fldk(self):
        previous = DAY-timedelta(minutes=10)
        incomplete = {ci.filename(DAY,13,"FLDK",5)}
        complete = {ci.filename(previous,13,"FLDK",seg) for seg in (5,6)}
        with patch.object(ci, "list_slot", side_effect=[incomplete,complete]), \
             patch.object(ci, "fetch_fldk") as fetch:
            ci.fetch_scene(DAY, lambda t: (CENTER, {13}, 100), self.root, latest=True, target=False)
        fetch.assert_called_once_with(previous, {13}, [5,6], self.root)

    def test_unavailable_target(self):
        name = ci.filename(DAY,13,"R301")
        with patch.object(ci, "list_slot", return_value={name}), \
             patch.object(ci, "_fetch", side_effect=http_error(404)), \
             patch.object(ci, "fetch_fldk") as fetch:
            ci.fetch_scene(DAY, lambda t: (CENTER, {13}, 100), self.root)
        fetch.assert_called_once_with(DAY, {13}, [5,6], self.root)

    def test_all_segments_and_legacy(self):
        with patch.object(ci.hsd, "project", return_value=(np.array([1,5500]), None)):
            self.assertEqual(ci.required_segments(None,None), list(range(1,11)))
        t = datetime(2016,9,14,3,tzinfo=UTC)
        for status in (403,404):
            self.net.side_effect = [http_error(status), Response(bz2.compress(hsd_bytes(band=13)))]
            scene = ci.fetch_fldk(t, [13,13], [2,3,4], self.root)
            self.assertEqual(scene.files[13][0].name, "HS_H08_20160914_0300_B13_FLDK_R20_S0101.DAT.bz2")
            scene.files[13][0].unlink()
        self.assertEqual(self.net.call_count, 4)

    def test_fldk_per_band_segments(self):
        # 昼间 all 套图（VIS 500 + BD/OTT 800 + AWV 1600）在 FLDK 下 B03 分段数少于 B08–B10。
        center = (15.0, 125.0)
        band_widths = {3: 500, 8: 1600, 9: 1600, 10: 1600, 13: 800}
        with patch.object(ci, "fetch_fldk") as fldk:
            ci.fetch_scene(DAY, lambda t: (center, set(band_widths), band_widths), self.root, target=False)
        _, bands, segs, _ = fldk.call_args.args
        self.assertIsInstance(segs, dict)
        self.assertEqual(bands, set(band_widths))
        for wb in (8, 9, 10):
            self.assertLess(len(segs[3]), len(segs[wb]))
        self.assertLessEqual(len(segs[3]), 2)
        # is_slot_cached 仅要求 B03 自身所需分段存在即可命中。
        for b in sorted(bands):
            for s in segs[b]:
                self.write(ci.filename(DAY, b, "FLDK", s), band=b)
        self.assertTrue(ci.is_slot_cached(DAY, bands, self.root, target=False, center=center, width=band_widths))


class TransferTests(OfflineTest):
    def test_resume_and_restart(self):
        data = bz2.compress(hsd_bytes())
        for status in (206, 200):
            self.part.write_bytes(data[:17])
            reply = Response(data[17:], 206, f"bytes 17-{len(data)-1}/{len(data)}") if status==206 else Response(data)
            self.net.side_effect = [reply]
            path = ci.download(self.url, self.dest)
            self.assertEqual(self.net.call_args.args[0].get_header("Range"), "bytes=17-")
            self.assertEqual(path.read_bytes(), data)
            self.assertFalse(self.part.exists())
            path.unlink()

    def test_reset(self):
        data = bz2.compress(hsd_bytes())
        for error in (http_error(416), Response(b"bad", 206, "bytes 0-2/3")):
            self.part.write_bytes(b"bad")
            self.net.side_effect = [error, Response(data)]
            ci.download(self.url, self.dest)
            self.assertIsNone(self.net.call_args.args[0].get_header("Range"))
            self.assertEqual(self.dest.read_bytes(), data)
            self.dest.unlink()

    def test_invalid_deleted(self):
        truncated = bz2.compress(hsd_bytes()[:-10])
        for body in (b"<html>", bz2.compress(b"bad"), bz2.compress(hsd_bytes(bits=8)),
                     bz2.compress(hsd_bytes(band=17)), truncated):
            self.net.side_effect = [Response(body)]
            with self.assertRaises(OSError):
                ci.download(self.url, self.dest)
            self.assertFalse(self.part.exists())
            self.assertFalse(self.dest.exists())

    def test_missing_or_zero_content_length_rejected(self):
        body = bz2.compress(hsd_bytes())
        for cl in (None, "0", "-5"):
            resp = Response(body)
            if cl is None:
                resp.headers.pop("Content-Length")
            else:
                resp.headers["Content-Length"] = cl
            self.net.side_effect = [resp]*5
            with self.assertRaises(OSError):
                ci.download(self.url, self.dest)
            self.assertFalse(self.dest.exists())

    def test_exhaustion(self):
        self.net.side_effect = [Response(b"reason", length=100)] + [TimeoutError()]*4
        with self.assertRaises(OSError):
            ci.download(self.url, self.dest)
        self.assertEqual(self.net.call_count, 5)
        self.assertEqual(self.part.read_bytes(), b"reason")
