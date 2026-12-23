"""独立构造 HSD 头与计数、微型模型和临时缓存。"""
import bz2
from contextlib import redirect_stdout, redirect_stderr
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from 暖心测压 import wc_inputs as w, wc_weights as weights, warm_core as cli
from 暖心测压.wc_model import Summary, effective_lat, load_model

T = w.parse_utc("2024-08-01T06:00Z")
CENTER = (0., 140.7)
PTS = [(T, *CENTER)]
MIN = timedelta(minutes=1)
STAMP = w.iso(T)


def hsd_files(root, t=T, area="R301", parts=1, *, sealed=False):
    y, x = np.ogrid[:500, :500]
    counts = np.where(np.hypot(x-260, y-250) <= 7, 1000, 100).astype("<u2")
    if sealed:
        counts.fill(100)
    counts[0, 0] = 65535
    for i in range(parts):
        first = i * (500//parts)
        for b in w.DIAG_BANDS:
            blocks = [None]
            for n in range(1, 12):
                a = bytearray(128)
                struct.pack_into("<BI" if n == 10 else "<BH", a, 0, n, len(a))
                blocks.append(a)
            mjd = t.timestamp()/86400 + 40587
            struct.pack_into("<2d", blocks[1], 46, mjd, mjd + 1/1440)
            struct.pack_into("<3H", blocks[2], 3, 16, 500, 500//parts)
            struct.pack_into("<dIIff3d", blocks[3], 3, 140.7, 20466275, 20466275, 251, 251,
                             42164., 6378.137, 6356.7523)
            struct.pack_into("<HdHHH5d", blocks[5], 3, b, 11., 16, 65535, 65534, .008, 0., 0., 1., 0.)
            struct.pack_into("<3d", blocks[5], 83, 299792458., 6.62607e-34, 1.38065e-23)
            struct.pack_into("<BBH", blocks[7], 3, parts, i+1, first+1)
            data = b"".join(blocks[1:]) + counts[first:first+500//parts].tobytes()
            path = root / w.ci.filename(t, b, area, i+1 if parts > 1 else None)
            if b in (8, 13):
                path.write_bytes(bz2.compress(data))
            else:
                path.with_suffix("").write_bytes(data)


def raw_samples(n):
    a = np.arange(n, dtype=float)[:, None]
    raw = {f"{g}_{s}": a for g in weights.GROUP_NAMES for s in weights.STAT_NAMES}
    raw.update({g + "_seq": np.repeat(a[:, None, :], 6, axis=1) for g in weights.SEQ_GROUPS})
    return dict(raw, eff_lat=effective_lat(8*a + 8), seq_weights=np.full((n, 6), 1/6))


def models(root, kind="lat", *, legacy=False):
    for k in range(5):
        stream = io.BytesIO()
        weights._write_lat(stream, raw_samples(3), np.arange(3), np.arange(3.)+40+k,
                           np.ones(49)*.1, np.array([.1, -.2, .1]), (1., 0.))
        data = stream.getvalue()
        extension = struct.calcsize("<I4d3d2dd")  # flags、纬度参数、3 个支持点、LOO、下限
        if kind == "v1":
            data = b"H9V1MOD1" + data[8:-extension]
        elif legacy and k == 4:
            data = data[:-extension] + struct.pack("<I", 11) + data[-extension+4:-8]
        (root / f"{weights.MODEL_PREFIXES[kind]}fold{k}.v1m").write_bytes(data)


class Local(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=w.ROOT)))
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("离线测试禁止联网")))
        self.net = self.enterContext(patch.object(w.ci, "urlopen", side_effect=AssertionError("禁止请求")))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("禁止权重下载")))

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        plots = self.root / "plots"
        base = ["--weights-dir", str(self.root), "--cache", str(self.root)]
        if "--out-dir" not in args:
            base.extend(["--out-dir", str(plots)])
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main([*base, *args])
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue(), err.getvalue()

    def measure(self, *args, status=0):
        return self.invoke(str(self.root), "--center", "0", "140.7", *args, status=status)


class Bridge(Local):
    def test_coordinates_and_path(self):
        for lat, lon in ((91, 0), (-91, 0), (0, 361), (0, -181), ("NaN", 1), (1, "-inf")):
            with self.assertRaises(ValueError):
                w.parse_track_arg(f"{STAMP},{lat},{lon}")
            with self.assertRaises(ValueError):
                w.track_points_from_replay(dict(points=[dict(utc=STAMP, lat=lat, lon=lon)]))
        with self.assertRaises(ValueError):
            w.parse_track_arg(" ; ")
        pts = w.parse_track_arg(f"2024-08-01T08:00Z,6,-179;{STAMP},0,179")
        self.assertEqual(w.interp_track(pts, T-MIN), (0, 179))
        self.assertEqual(w.interp_track(pts, T+60*MIN), (3, -180))
        self.assertEqual(w.interp_track(pts, T+125*MIN), (6, -179))
        self.assertEqual(w.parse_utc("2024-08-01T14:00+08:00"), T)
        with self.assertRaisesRegex(w.ci.MissingScan, "圆盘外"):
            w.fetch_ahi_scene(T, [(T, 0, 0)], w.DIAG_BANDS, self.root)
        self.net.assert_not_called()

    def test_paste_relocation_and_target_priority(self):
        hsd_files(self.root, area="FLDK", parts=2)
        hsd_files(self.root)
        scenes = w.ci.local_scenes([self.root])
        scene = w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.root, local_scenes=scenes)
        self.assertEqual(scene.mode, "Target")
        self.assertTrue(w.is_slot_cached(T, CENTER, None, self.root))
        self.assertFalse(w.is_slot_cached(T, CENTER, PTS, self.root, no_target=True))
        fldk = w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.root, no_target=True, local_scenes=scenes)
        self.assertEqual(fldk.mode, "FLDK")
        self.assertEqual(len(fldk.files[8]), 2)
        a, b = (w.stitch_500_crop(s, *CENTER) for s in (scene, fldk))
        self.assertEqual(a.valid.sum(), 249999)
        self.assertTrue((a.temperature[:, 0, 0] == 10000).all())
        np.testing.assert_array_equal(a.temperature, b.temperature)
        self.assertTrue((b.temperature[:, 249:251, 260] > 12000).all())
        m = w.ci.read_hsd_header(scene.files[8][0])
        lat, lon = w.relocated_latlon(scene, *CENTER, 260, 251)
        np.testing.assert_allclose(w._project_finite(lat, lon, m), [252, 261], atol=1e-7)
        obs = w.sample_eye_diagnostics(fldk, lat, lon)
        self.assertGreater(obs["b13_eye_minus_cdo_k"], 60)
        self.assertGreater(obs["eye_pixels_gt_0c"], 16)
        self.assertEqual(obs["b09_minus_b08_k"], 0.)
        for band in (8, 9):
            self.assertAlmostEqual(w.read_mid_mjd(scene.files[band][0]), T.timestamp()/86400+40587+.5/1440)
        self.assertLess(w.crop_origin(m, 0, 139)[0], 0)
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T-MIN, PTS, w.DIAG_BANDS, self.root, local_scenes=scenes)

    def test_cache_and_offline(self):
        self.assertEqual(w._fldk_segments(PTS, T), [5, 6])
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.root, offline=True)
        for band in w.DIAG_BANDS:
            for seg in (5, 6):
                (self.root / w.ci.filename(T, band, "FLDK", seg)).touch()
        self.assertTrue(w.is_slot_cached(T, CENTER, None, self.root, no_target=True))
        self.assertFalse(w.is_slot_cached(T-10*MIN, CENTER, PTS, self.root))

    def test_online_target_fallback(self):
        t = T+7.5*MIN
        with (patch.object(w.ci, "list_slot", return_value=set()) as listing,
              patch.object(w.ci, "fetch_fldk", return_value=w.ci.Scene(T, "FLDK", "H09")) as fetch):
            self.assertEqual(w.fetch_ahi_scene(t, PTS, w.DIAG_BANDS, self.root).utc, T)
            listing.assert_called_once()
            fetch.assert_called_once_with(T, w.DIAG_BANDS, [5, 6], self.root)
        hsd_files(self.root, t, "R304")
        self.assertEqual(w.fetch_ahi_scene(t, PTS, w.DIAG_BANDS, self.root, offline=True).utc, t)

    def test_window_anchor_rolling_and_dedup(self):
        def scene(t, *args, **kw):
            return w.ci.Scene(min(T, t), "Target", "H09")
        with (patch.object(w, "fetch_ahi_scene", side_effect=scene) as fetch,
              patch.object(w, "_minute", side_effect=lambda s: s.utc.timestamp()/60),
              patch.object(w, "stitch_500_crop", return_value=w.Crop(None, None, 0, 0, 0))):
            for dt in (61, -61):
                with self.assertRaisesRegex(ValueError, "60"):
                    w.prepare_frames(T+dt*MIN, PTS, self.root)
            fetch.assert_not_called()
            frames = w.prepare_frames(T+60*MIN, PTS, self.root)
            self.assertEqual([f.minutes - frames[-1].minutes for f in frames], [-60, -30, -10, 0])
            fetch.reset_mock()
            frames = w.prepare_frames(T+5*MIN, PTS, self.root, enforce_window=False)
            self.assertEqual([f.minutes - frames[-1].minutes for f in frames], list(w.LAGS_MIN))
            self.assertEqual(fetch.call_args_list[1].args[0], T-10*MIN)
            frames[0].minutes = frames[-1].minutes - .49
            frames[1].scene.utc = T
            self.assertEqual([f.lag for f in w.unique_frames(frames)], [-60, -30, -10, 0])
            fetch.side_effect = lambda t, *a, **kw: w.ci.Scene(t+MIN, "FLDK", "H09")
            with self.assertRaises(w.ci.MissingScan):
                w.prepare_frames(T, PTS, self.root)
            fetch.side_effect = w.ci.MissingScan("缺帧")
            fetch.reset_mock()
            with self.assertRaises(w.ci.MissingScan):
                w.prepare_frames(T, PTS, self.root, latest=True, enforce_window=False)
            self.assertEqual(fetch.call_count, 18)
            fetch.side_effect = [w.ci.MissingScan(), scene(T)] + [w.ci.MissingScan()]*5
            self.assertEqual(w.prepare_frames(T+10*MIN, PTS, self.root, latest=True,
                                              enforce_window=False)[0].scene.utc, T)

    def test_latest_prefers_previous_slot_target_over_fldk(self):
        r304 = T + 7.5*MIN
        target_names = {w.ci.filename(r304, b, "R304") for b in w.DIAG_BANDS}

        def fake_list(slot_t, mode):
            return target_names if slot_t == T else set()

        def fake_target(t, keys, center, bands, width, cache):
            if t == r304 and keys == target_names:
                return w.ci.Scene(t, "Target", "H09")
            return None

        def fake_fldk(t, bands, segs, cache):
            if t == T:
                return w.ci.Scene(T, "FLDK", "H09")
            raise w.ci.MissingScan("缺失")

        with (patch.object(w.ci, "list_slot", side_effect=fake_list) as listing,
              patch.object(w.ci, "_target", side_effect=fake_target),
              patch.object(w.ci, "fetch_fldk", side_effect=fake_fldk),
              patch.object(w, "stitch_500_crop",
                           side_effect=lambda s, la, lo: w.Crop(None, None, 0, 0, s.utc.timestamp()/60))):
            frames = w.prepare_frames(T+10*MIN, PTS, self.root, latest=True, enforce_window=False)
        self.assertEqual(len(frames), 1)
        self.assertEqual((frames[0].scene.utc, frames[0].scene.mode), (r304, "Target"))
        self.assertEqual(listing.call_args_list[0].args, (T+10*MIN, "Target"))
        self.assertEqual(listing.call_args_list[1].args, (T, "Target"))

    def test_local_scenes_slot_floor_and_cross_slot_target_probe(self):
        # 混合多日期目录：T-10d FLDK、T-10m Target、T Target、T+2d FLDK
        old_t = T - timedelta(days=10)
        later_t = T + timedelta(days=2)
        hsd_files(self.root, old_t, area="FLDK", parts=2)
        hsd_files(self.root, T-10*MIN, area="R301")
        hsd_files(self.root, T, area="R301")
        hsd_files(self.root, later_t, area="FLDK", parts=2)
        scenes = w.ci.local_scenes([self.root])
        # 1) 目标时刻 T 仅命中 T 和 T-10m 两帧，绝不混入 T-10d 旧 FLDK。
        frames = w.prepare_frames(T, PTS, self.root, local_scenes=scenes, enforce_window=False)
        self.assertEqual([f.scene.utc for f in frames], [T-10*MIN, T])
        span = round(float(frames[-1].minutes - frames[0].minutes), 2)
        self.assertEqual(span, 10.0)
        self.assertTrue(len(frames) < 4 or span < 165.0)
        # 2) 不存在的 T+1d 必须抛 MissingScan，绝不返回旧扫描冒充。
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T+timedelta(days=1), [(T+timedelta(days=1), *CENTER)],
                              w.DIAG_BANDS, self.root, local_scenes=scenes)
        # 3) 整点在线查询（非 rolling）向前探测 4 个 150s 子帧，跨槽按 slot 缓存复用 list_slot。
        r304 = T - 2.5*MIN
        prev_slot = T - 10*MIN
        calls = []

        def fake_list(slot_t, mode):
            calls.append(slot_t)
            return {w.ci.filename(r304, b, "R304") for b in w.DIAG_BANDS} if slot_t == prev_slot else set()

        def fake_target(t, keys, center, bands, width, cache):
            if t == r304 and keys:
                return w.ci.Scene(t, "Target", "H09")
            return None

        with (patch.object(w.ci, "list_slot", side_effect=fake_list),
              patch.object(w.ci, "_target", side_effect=fake_target),
              patch.object(w.ci, "fetch_fldk", side_effect=AssertionError("不应跌落 FLDK"))):
            empty_cache = self.root / "empty"
            empty_cache.mkdir()
            scene = w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, empty_cache)
        self.assertEqual((scene.utc, scene.mode), (r304, "Target"))
        self.assertEqual(calls, [T, prev_slot])


class SharedCache(Local):
    def setUp(self):
        super().setUp()
        self.main, self.cloud, self.auto, self.custom = (
            self.root / name for name in ("暖心测压", "云图制图", "自动德法", "自定义"))
        for directory in (self.main, self.cloud, self.auto, self.custom):
            directory.mkdir()
        self.enterContext(patch.object(w, "CACHE", self.main))
        self.enterContext(patch.object(w, "SIBLING_CACHES", (self.cloud, self.auto)))

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for d in (self.cloud, self.auto)
                for p in d.iterdir()}

    def test_explicit_sibling_cache_cannot_be_download_destination(self):
        for directory in (self.cloud, self.auto):
            for no_target in (False, True):
                with self.assertRaisesRegex(ValueError, "只供读取"):
                    w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, directory, no_target=no_target)
        self.net.assert_not_called()
        self.assertEqual(self.snapshot(), {})

    def test_priority_offline_replay_and_custom_isolation(self):
        hsd_files(self.auto)
        name = w.ci.filename(T, 8, "R301")
        self.assertEqual(w._cached(self.main, name), self.auto / name)
        cloud = (self.cloud / name).with_suffix("")
        cloud.write_bytes(bz2.decompress((self.auto / name).read_bytes()))
        self.assertEqual(w._cached(self.main, name), cloud)
        primary = self.main / name
        primary.write_bytes((self.auto / name).read_bytes())
        self.assertEqual(w._cached(self.main, name), primary)
        before = self.snapshot()
        self.assertTrue(w.is_slot_cached(T, CENTER, None, self.main))
        frames = w.prepare_frames(T, PTS, self.main, offline=True)
        self.assertEqual([f.scene.utc for f in frames], [T])
        self.assertEqual(frames[0].scene.files[9][0].parent, self.auto)
        self.assertEqual(w._read_caches(self.custom), (self.custom,))
        self.assertEqual(w._cached(self.custom, name), self.custom / name)
        self.assertFalse(w.is_slot_cached(T, CENTER, None, self.custom))
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.custom, offline=True)
        self.assertEqual(before, self.snapshot())

    def test_target_partial_and_uncovered(self):
        hsd_files(self.cloud)
        name = w.ci.filename(T, 13, "R301")
        payload = (self.cloud / name).read_bytes()
        (self.cloud / name).unlink()
        before = self.snapshot()
        with patch.object(w.ci, "list_slot") as listing:
            self.assertIsNone(w._target(T, [(T, 10., 140.7)], w.DIAG_BANDS, self.main,
                                        False, single_slot=True))
            listing.assert_not_called()

        def download(t, mode, filename, cache):
            self.assertEqual((t, mode, filename, cache), (T, "Target", name, self.main))
            path = cache / filename
            path.write_bytes(payload)
            return path

        with (patch.object(w.ci, "list_slot", return_value={name}),
              patch.object(w.ci, "_fetch", side_effect=download) as fetch,
              patch.object(w.ci, "_target", wraps=w.ci._target) as target):
            scene = w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.main)
            target.assert_called_once_with(T, {name}, CENTER, (13,), 360, self.main)
            fetch.assert_called_once()
        self.assertEqual(tuple(scene.files), w.DIAG_BANDS)
        self.assertEqual(scene.files[13], [self.main / name])
        self.assertEqual(scene.files[9][0].parent, self.cloud)
        self.assertTrue(w.is_slot_cached(T, CENTER, PTS, self.main))
        self.assertEqual(before, self.snapshot())

    def test_fldk_partial_segments_full_disk_and_fallback(self):
        def name(band, seg=None):
            return w.ci.filename(T, band, "FLDK", seg)

        full = (self.cloud / name(8)).with_suffix("")
        full.touch()
        part9 = (self.auto / name(9, 6)).with_suffix("")
        part9.touch()
        (self.cloud / name(10, 5)).touch()
        (self.main / name(16, 5)).touch()
        (self.auto / name(16, 6)).touch()
        before = self.snapshot()
        self.assertFalse(w.is_slot_cached(T, CENTER, PTS, self.main, no_target=True))

        def download(t, mode, filename, cache):
            self.assertEqual((t, mode, cache), (T, "FLDK", self.main))
            if filename == name(10, 6):
                raise w.HTTPError(filename, 404, "整盘回退", {}, None)
            path = cache / filename
            path.touch()
            return path

        with (patch.object(w.ci, "_fetch", side_effect=download) as fetch,
              patch.object(w.ci, "fetch_fldk", wraps=w.ci.fetch_fldk) as fldk):
            scene = w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.main, no_target=True)
            fldk.assert_called_once_with(T, (9, 10, 13), {9: [5], 10: [6], 13: [5, 6]}, self.main)
            self.assertCountEqual([c.args[2] for c in fetch.call_args_list],
                                  [name(9, 5), name(10, 6), name(10), name(13, 5), name(13, 6)])
            self.assertEqual(tuple(scene.files), w.DIAG_BANDS)
            self.assertEqual(scene.files[8], [full])
            self.assertEqual(scene.files[9], [self.main / name(9, 5), part9])
            self.assertEqual(scene.files[10], [self.main / name(10)])
            self.assertEqual(scene.files[16], [self.main / name(16, 5), self.auto / name(16, 6)])
            self.assertTrue(w.is_slot_cached(T, CENTER, PTS, self.main, no_target=True))
            self.assertEqual(w.fetch_ahi_scene(T, PTS, w.DIAG_BANDS, self.main, no_target=True), scene)
            fldk.assert_called_once()
        self.assertFalse(w.is_slot_cached(T, CENTER, PTS, self.custom, no_target=True))
        self.assertEqual(before, self.snapshot())


class Command(Local):
    def test_bounded_latitude_response(self):
        models(self.root)
        model = load_model(weights.select_models("lat", self.root)[0])
        groups = {g: np.zeros((3, 1)) for g in weights.GROUP_NAMES}
        seq = {g: np.zeros((6, 1)) for g in weights.SEQ_GROUPS}

        def predict(lat):
            return model.predict(Summary(groups, seq, np.full(6, 1/6), lat))

        for lat in (-10, -8, 0, 5, 8):
            self.assertEqual(predict(lat), predict(10))
        self.assertNotEqual(predict(12), predict(10))
        high = np.array([predict(lat) for lat in range(35, 51)])
        self.assertTrue(np.all(np.diff(high) <= 0))
        self.assertGreater(high[0], high[-1])
        self.assertLess(high[-6] - high[-1], high[0] - high[5])
        self.assertEqual(high[-1], predict(90))

    def test_bounded_extension_validation(self):
        models(self.root)
        path = weights.select_models("lat", self.root)[0]
        data = path.read_bytes()
        for floor in (-1., 91., float("nan")):
            path.write_bytes(data[:-8] + struct.pack("<d", floor))
            self.assertFalse(weights._valid_lat(path))
        path.write_bytes(data[:-8])
        self.assertFalse(weights._valid_lat(path))
        for flags in (16, 32):
            path.write_bytes(data[:-struct.calcsize("<I4d3d2dd")] + struct.pack("<Id", flags, 10.))
            self.assertFalse(weights._valid_lat(path))

    def test_reject_legacy_latitude(self):
        models(self.root, legacy=True)
        old = weights.select_models("lat", self.root)[-1]
        self.assertEqual(load_model(old).flags, 11)
        self.assertFalse(weights._valid_lat(old))
        _, error = self.invoke("--center", "0", "140.7", "--utc", STAMP, "--offline", status=1)
        self.assertIn("--init-weights --force", error)

    def test_six_frames_cache_and_replay(self):
        models(self.root)
        for lag in w.LAGS_MIN:
            hsd_files(self.root, T+lag*MIN)
        flags = ["--offline", "--json", "--utc", STAMP]
        with (patch.object(cli, "load_model", wraps=load_model) as load,
              patch.object(w, "stitch_500_crop", wraps=w.stitch_500_crop) as stitch):
            rows = json.loads(self.invoke(*flags, "--center", "0", "140.7", "--utc", STAMP)[0])
            self.assertEqual(load.call_count, 5)
            self.assertEqual(stitch.call_count, 6)
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[0]["span_min"], 300.)
        self.assertFalse(rows[0]["degraded_history"])
        self.assertEqual(rows[0]["frame_count"], 6)
        spec = f"{w.iso(T-300*MIN)},0,140.7;{STAMP},0,140.7"
        self.assertEqual(json.loads(self.invoke(*flags, "--track", spec)[0]), rows[0])
        track = dict(points=[dict(utc=w.iso(t), lat=lat, lon=lon)
                             for t, lat, lon in w.parse_track_arg(spec)])
        with patch.object(sys, "stdin", io.StringIO(json.dumps(track))):
            self.assertEqual(json.loads(self.invoke(*flags, "--track-stdin")[0]), rows[0])
        late = w.iso(T+61*MIN)
        out, _ = self.invoke(*flags, "--track", spec, "--utc", late)
        self.assertIn("60", json.loads(out)[1]["error"])

    def test_default_utc_in_mixed_directory_uses_track_window(self):
        models(self.root)
        hsd_files(self.root, T-timedelta(days=10), area="FLDK", parts=2)
        hsd_files(self.root, T-10*MIN, area="R301")
        hsd_files(self.root, T, area="R301")
        hsd_files(self.root, T+timedelta(days=2), area="FLDK", parts=2)
        spec = f"{w.iso(T-10*MIN)},0,140.7;{STAMP},0,140.7"
        out, _ = self.invoke(str(self.root), "--track", spec, "--json")
        row = json.loads(out)
        self.assertEqual(row["target_utc"], STAMP)
        self.assertEqual(row["frame_count"], 2)
        self.assertEqual(row["span_min"], 10.0)
        self.assertTrue(row["degraded_history"])

    def test_cache_does_not_replace_future_or_other_models(self):
        models(self.root, "v1")
        for path in self.root.glob("fold*.v1m"):
            path.rename(path.with_name("phase1a_lat_" + path.name))
        hsd_files(self.root)
        self.assertIn("H9V1MOD2", self.measure("--offline", status=1)[1])
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T-MIN, PTS, w.DIAG_BANDS, self.root, offline=True)

    def test_batch_independence_and_formats(self):
        models(self.root)
        times = [T-20*MIN, T-10*MIN, T]
        for t in times:
            hsd_files(self.root, t, sealed=t == times[1])

        def batch(order):
            flags = [v for t in order for v in ("--utc", w.iso(t))]
            return json.loads(self.measure(*flags, "--json", "--offline", "--poci", "1010")[0])

        rows = batch(times)
        self.assertEqual(batch(times[::-1]), rows[::-1])
        self.assertEqual(batch([T, *times[:2]]), [rows[2], *rows[:2]])
        for t, row in zip(times, rows):
            self.assertEqual(batch([t]), row)
            self.assertEqual(row["mslp_est_hpa"], round(1010-row["dp_mean"], 2))
            self.assertEqual(row["model_format"], "H9V1MOD2")
            self.assertEqual(len(row["folds"]), 5)
        self.assertEqual(rows[-1]["frame_count"], 2)
        self.assertTrue(rows[1]["sealed_anchor"])
        self.assertEqual(rows[1]["quality"], "Poor")
        self.assertEqual(rows[-1]["scan_utc"], STAMP)
        self.assertGreater(rows[-1]["wc_lon"], 140.7)
        self.assertIn("error", batch([T-30*MIN, T])[0])
        self.measure("--utc", w.iso(T-30*MIN), status=1)
        out, _ = self.measure("--utc", w.iso(times[1]), "--poci", "1008")
        for word in ("目标 UTC", "扫描 UTC", "Target", "lat", "重定位", "偏移", "Poor", "dP =",
                     "MSLP ≈", "POCI 1008.0", "历史帧", "云盖封眼，退守路径点"):
            self.assertIn(word, out)
        out, _ = self.measure("--utc", "2024-08-01T05:30Z..06:00Z@10m")
        self.assertIn("跳过", out)
        self.assertEqual(out.count("dP ="), 3)

    def test_csv_and_v1(self):
        models(self.root, "v1")
        hsd_files(self.root, area="FLDK", parts=2)
        csv_path = self.root / "result.csv"
        flags = ["--model-set", "v1", "--no-target", "--center-mode", "orig"]
        out, _ = self.measure(*flags, "--json", "--csv", str(csv_path))
        self.assertEqual(json.loads(out)["model_format"], "H9V1MOD1")
        self.assertIn("dp_mean", csv_path.read_text(encoding="utf-8-sig"))
        with patch.object(w, "RECORDS", self.root):
            self.measure(*flags, "--storm-name", "风暴", "--csv")
        self.assertTrue((self.root / "风暴_20240801_0600Z.csv").is_file())
        self.assertIn("phase1a_lat_fold0", self.measure("--offline", status=1)[1])
        self.assertIn("缺少", self.invoke("--offline", "--init-weights", "--weights-dir",
                                         str(self.root / "empty"), status=1)[1])

    def test_inspect_and_storms(self):
        path = self.root / "path.txt"
        path.write_text(f"2024-08-01T00:00Z,0,0\n{STAMP},0,140.7\n", encoding="utf8")
        info = json.loads(self.invoke("--inspect-track", "--offline", "--storm", str(path))[0])
        self.assertEqual(info["disk_start_utc"], STAMP)
        self.assertEqual(info["example_utc"], STAMP)
        with patch.object(sys, "stdin", io.StringIO(json.dumps(info))):
            self.assertEqual(json.loads(self.invoke("--inspect-track", "--track-stdin")[0]), info)
        with patch.object(w.hsd, "active_storms", return_value={"storms": []}) as active:
            self.assertEqual(json.loads(self.invoke("--list-storms")[0]), {"storms": []})
            self.invoke("--offline", "--list-storms", status=1)
            active.assert_called_once_with(disk_only=True)
        self.invoke("--offline", "--inspect-track", "--storm", "202401", status=1)

    def test_offline_derive(self):
        models(self.root, "v1")
        hashes = {p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in self.root.glob("*.v1m")}
        a = np.arange(15)
        lat = 3.*a - 12
        folds = weights.storm_split(a, a*8.)
        raw = raw_samples(15)
        with (patch.object(weights, "EXPECTED_V1_SHA256", hashes),
              patch.object(weights, "_metadata", return_value=(a*8., lat, a%3, a)),
              patch.object(weights, "_recover_base", return_value=raw)):
            out, _ = self.invoke("--init-weights", "--offline", "--force", "--json")
            for k, path in enumerate(json.loads(out)["weights"]):
                model = load_model(path)
                self.assertEqual((model.flags, model.lat_weight, model.lat_floor), (26, 0., 10.))
                tr = np.flatnonzero(folds != k)
                self.assertTrue(weights._valid_lat(Path(path), len(tr)))
                x = np.maximum(np.abs(lat[tr]), 10.)
                self.assertEqual((model.lat_mean, model.lat_scale), (x.mean(), x.std()))
                z = np.clip((effective_lat(lat[tr], model.lat_floor) - model.lat_mean) / model.lat_scale, -5., 5.)
                np.testing.assert_array_equal(model.latitude, z)
                blocks, prior = weights._fold_blocks(raw, tr)
                self.assertEqual(len(blocks), 49)
                self.assertEqual(prior[-1], np.log(.065))
                r = np.sqrt(3 * (z[:, None] - z)**2 + 1e-12)
                np.testing.assert_array_equal(blocks[-1], (1+r)*np.exp(-r))
            models(self.root, legacy=True)
            self.invoke("--init-weights", "--offline")
            self.assertTrue(all(weights._valid_lat(p) for p in weights.select_models("lat", self.root)))
            (self.root / "fold0.v1m").write_bytes(b"bad")
            self.assertIn("SHA-256", self.invoke("--offline", "--init-weights", status=1)[1])

    def test_mirror_resume_and_hash(self):
        import os
        payload = b"abcdef"
        digest = (6, hashlib.sha256(payload).hexdigest())
        part = self.root / "fold0.v1m.part"
        part.write_bytes(payload[:2])

        def fetch(request, timeout):
            self.assertEqual(request.get_header("Range"), "bytes=2-")
            if request.host != "hf-mirror.com":
                raise OSError("模拟连接失败")
            r = io.BytesIO(payload[2:])
            r.status = 206
            r.headers = {"Content-Range": "bytes 2-5/6"}
            return r

        with (patch.dict(os.environ, HF_ENDPOINT="https://huggingface.co"),
              patch.object(weights, "EXPECTED_V1_SHA256", {"fold0.v1m": digest}),
              patch("urllib.request.urlopen", side_effect=fetch) as get):
            dest, = weights.fetch_v1_weights(self.root, progress=None)
            self.assertEqual(get.call_count, 5)
            self.assertEqual(dest.read_bytes(), payload)
            part.write_bytes(b"xx")
            with self.assertRaisesRegex(OSError, "SHA-256"):
                weights._download("https://hf-mirror.com/test", part, digest)
            self.assertFalse(part.exists())

    def test_plots_single_card_and_timeline(self):
        from PIL import Image
        models(self.root)
        times = [T-20*MIN, T-10*MIN, T, T+240*MIN]
        for t in times:
            hsd_files(self.root, t, sealed=t == times[1])
        plots = self.root / "plots"

        # 1) --json 默认不出图；--no-plot 亦不出图
        self.measure("--utc", STAMP, "--json")
        self.assertFalse(plots.exists())
        out, err = self.measure("--utc", STAMP, "--no-plot")
        self.assertIn("眼区诊断", out)
        self.assertNotIn("已保存图像", err)
        self.assertFalse(plots.exists())

        # 2) 单帧默认生成 1380x770 业务风左廓线右切图面板，--preview 调用 open_preview
        with patch.object(cli, "open_preview") as preview:
            _, err = self.measure("--utc", STAMP, "--storm-name", "2631 In-fa", "--poci", "1006", "--preview")
            preview.assert_called_once()
            single_png = Path(preview.call_args.args[0])
        self.assertIn("已保存图像", err)
        self.assertTrue(single_png.is_file())
        with Image.open(single_png) as im:
            self.assertEqual(im.size, (1380, 770))

        # 3) 批处理仅 1 帧成功时自动回退单帧面板
        fallback_png = self.root / "fallback.png"
        self.measure("--utc", w.iso(T-30*MIN), "--utc", STAMP, "--plot", str(fallback_png))
        with Image.open(fallback_png) as im:
            self.assertEqual(im.size, (1380, 770))

        # 4) 多帧无 POCI 单联折线图（1520x495）与有 POCI 双联折线图（1520x870，含封眼虚线与跨窗断线）
        single_panel = self.root / "timeline_dp.png"
        flags = [v for t in times for v in ("--utc", w.iso(t))]
        self.measure(*flags, "--plot", str(single_panel))
        with Image.open(single_panel) as im:
            self.assertEqual(im.size, (1520, 495))

        dual_panel = self.root / "timeline_dual.png"
        self.measure(*flags, "--poci", "1008", "--json", "--plot", str(dual_panel))
        with Image.open(dual_panel) as im:
            self.assertEqual(im.size, (1520, 870))
