"""独立构造 HSD 头与计数、微型模型和临时缓存。"""
import bz2
import csv
from contextlib import redirect_stdout, redirect_stderr
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from 暖心测压 import wc_inputs as w, wc_model as wm, wc_weights as weights, warm_core as cli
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
        elif kind in ("m2", "m3"):
            count = int(kind[1])
            data = data[:-extension] + struct.pack("<I", 58) + data[-extension+4:] + struct.pack("<I", count)
            for dim in (134, 180, 16)[:count]:
                data += struct.pack("<III7d", dim, 1, 0, 0., 100., .1, 1., -1., 0., 1.)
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


class LiveTrack(Local):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(w, "DVORAK_RECORDS", self.root))
        self.active = dict(source="JMA", id="2430", name="KONG-REY",
                           utc=w.iso(T-6*w.HOUR), center=list(CENTER))
        self.fixes = [dict(utc=w.iso(T-6*w.HOUR), center=[0, 140.1], inputs=dict(center_source="ir_eye")),
                      dict(utc=w.iso(T-2*w.HOUR), center=[0, 140.5], center_source="mw_archer")]
        self.feed = self.enterContext(patch.object(w.hsd, "read_feed", side_effect=AssertionError))
        self.deck = self.enterContext(patch.object(w.hsd, "jtwc_track", side_effect=AssertionError))

    def record(self, stem, rows):
        path = self.root / (stem+".json")
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    def test_local_ids_and_cross_agency_name(self):
        for source, code, stem in (
                ("JMA", "2430", "2430"), ("JTWC", "30W", "WP302024"),
                ("JTWC", "WP302024", "30W"), ("NHC", "10E", "202410EP"),
                ("JTWC", "12P", "SH122025"), ("JTWC", "SH122025", "202512S"),
                ("JTWC", "SH12", "202512P"), ("JTWC", "12S", "SH12"),
                ("JTWC", "21W", "2430-Kong_Rey"), ("JMA", "2430", "202421W-KongRey")):
            with self.subTest(stem=stem):
                path = self.record(stem, self.fixes)
                before = path.stat().st_mtime_ns
                points, source_id = w.resolve_active_track(dict(self.active, source=source, id=code), T)
                self.assertEqual(source_id, "dvorak_local")
                self.assertAlmostEqual(w.interp_track(points, T-5*w.HOUR)[1], 140.2)
                self.assertAlmostEqual(points[-1][2], 140.7)
                self.assertEqual(path.stat().st_mtime_ns, before)
                path.unlink()
        self.feed.assert_not_called()
        self.deck.assert_not_called()

    def test_non_measurements_and_stale_matching_names(self):
        bad = dict(utc=STAMP, center=[10, 130], center_source="ir_eye")
        rows = [dict(bad, **change) for change in (
            dict(seeded=True), dict(interpolated=True), dict(center=None), dict(center=[True, 130]),
            dict(center=[-91, 130]), dict(utc="bad"), dict(center_source="initial_guess"),
            dict(center_source="unknown"), dict(center_source="ascat_llcc", backfilled=True),
            dict(center_source=None, inputs=dict(center_source="initial_guess")))]
        self.record("2430", [*rows, self.fixes[0]])
        self.record("202412W-Kong-Rey", [dict(r, utc=w.iso(T-48*w.HOUR)) for r in self.fixes])
        self.record("202430W-Other", self.fixes)
        self.record("2431-Kong-Rey", self.fixes)
        self.record("202430SH-Kong-Rey", self.fixes)
        (self.root/"2430-Bad.json").write_text("{", encoding="utf-8")
        self.assertEqual(w.resolve_active_track(self.active, T, offline=True), (PTS, "manual_center"))
        self.record("2430", [*rows, dict(self.fixes[0], backfilled=True), self.fixes[1]])
        pts, label = w.resolve_active_track(self.active, T, offline=True)
        self.assertEqual(label, "dvorak_local")
        self.assertAlmostEqual(pts[-1][2], 140.7)

    def test_distinct_number_systems_and_recency(self):
        self.record("202430W-Other", self.fixes)
        self.assertEqual(w.resolve_active_track(self.active, T, offline=True)[1], "manual_center")
        self.record("202421W-Kong-Rey", [dict(r, utc=w.iso(w.parse_utc(r["utc"])-48*w.HOUR))
                                           for r in self.fixes])
        self.assertEqual(w.resolve_active_track(self.active, T, offline=True)[1], "manual_center")
        self.record("202421W-Kong-Rey", self.fixes)
        self.record("2430", [dict(r, center=[0, 142]) for r in self.fixes])
        pts, label = w.resolve_active_track(self.active, T)
        self.assertEqual(label, "dvorak_local")
        self.assertAlmostEqual(pts[-1][2], 142.)

    def test_jtwc_nhc_live_only(self):
        for source, code, basin in (("JTWC", "30W", "wp"), ("NHC", "30E", "ep")):
            active = dict(self.active, source=source, id=code)
            for hours in (6, 9, 18):
                deck = dict(points=[dict(utc=w.iso(T-(hours+i)*w.HOUR), lat=0, lon=140-i/6)
                                    for i in (6, 0)])
                self.deck.side_effect = None
                self.deck.return_value = deck
                pts, label = w.resolve_active_track(active, T)
                self.assertEqual(label, "bulletin_"+source.lower())
                self.assertEqual(self.deck.call_args.args[:3], ("2024", "30", basin))
                self.assertAlmostEqual(pts[-1][2], 140+hours/6)
                with self.assertRaisesRegex(ValueError, "60 min"):
                    w.prepare_frames(T, w.track_points_from_replay(deck), self.root)
            self.assertEqual(w.resolve_active_track(active, T+MIN)[1], "manual_center")

    def test_jma_bosai_and_xml(self):
        targets = [dict(tropicalCyclone="TC2435", typhoonNumber="2430")]
        obs = dict(part={"en": "Analysis"}, advancedHours=0, validtime={"JST": "2024-08-01T09:00+09:00"},
                   center=[0, 140.7])
        rows = [dict(part="title"), obs, dict(obs, advancedHours=1, center=[40, 135]),
                dict(part="f", time=STAMP, center=[50, 130])]
        self.feed.side_effect = [json.dumps(rows), json.dumps([dict(name={"en": "KONG-REY"})])]
        base = w.hsd.JMA_BASE+"TC2435/"
        fix = w.hsd.jma_fix(targets[0], json.loads(w.active_feed(base+"forecast.json")),
                            json.loads(w.active_feed(base+"specifications.json")))
        self.assertEqual(fix, ("2430", "KONG-REY", T-6*w.HOUR, list(CENTER)))
        prev = dict(part="a", time=w.iso(T-12*w.HOUR), center=[0, 140.1])
        self.feed.side_effect = [json.dumps(targets), json.dumps([*rows, prev])]
        pts, label = w.resolve_active_track(self.active, T)
        self.assertEqual(label, "bulletin_jma")
        self.assertAlmostEqual(pts[-1][2], 141.3)
        feed = f"""<feed xmlns="urn:atom"><entry><updated>{w.iso(T-12*w.HOUR)}</updated>
            <link href="https://www.data.jma.go.jp/developer/xml/data/20240731180000_0_VPTW60_010000.xml"/>
            </entry></feed>"""
        report = f"""<Report xmlns="urn:jma"><MeteorologicalInfo>
            <DateTime type="実況">{prev['time']}</DateTime>
            <TyphoonNamePart><Number>2430</Number></TyphoonNamePart>
            <Coordinate>+00.0+140.1/</Coordinate></MeteorologicalInfo></Report>"""
        self.assertIsNone(w._jma_xml_fix(report, "2431"))
        self.assertIsNone(w._jma_xml_fix(report.replace("実況", "予報"), "2430"))
        self.feed.side_effect = [json.dumps(targets), json.dumps(rows), feed, report]
        self.assertEqual(w.resolve_active_track(self.active, T), (pts, label))

    def test_no_network_and_failed_bulletin(self):
        for source, code in (("JMA", "TD"), ("JTWC", "91W")):
            active = dict(self.active, source=source, id=code)
            self.assertEqual(w.resolve_active_track(active, T), (PTS, "manual_center"))
        self.feed.side_effect = OSError("unavailable")
        self.assertEqual(w.resolve_active_track(self.active, T), (PTS, "manual_center"))
        self.deck.side_effect = ValueError("no fixes")
        active = dict(self.active, source="JTWC", id="01W")
        self.assertEqual(w.resolve_active_track(active, T), (PTS, "manual_center"))
        self.assertEqual(w.resolve_active_track(active, T, offline=True), (PTS, "manual_center"))
        self.deck.assert_called_once()

    def test_active_inference_provenance_and_replay_isolation(self):
        models(self.root, "m2")
        for lag in w.LAGS_MIN:
            hsd_files(self.root, T+lag*MIN)
        self.record("2430", self.fixes)
        filename = self.root/"live.csv"
        args = ["--center", "0", "140.7", "--offline", "--active-storm", json.dumps(self.active)]
        with patch.object(cli, "datetime") as clock, patch.object(w, "stitch_500_crop", wraps=w.stitch_500_crop) as read:
            clock.now.return_value = T
            out, _ = self.invoke(*args, "--utc", "latest", "--csv", str(filename), "--json")
            row = json.loads(out)
            self.assertEqual(row["initial_track_source"], "dvorak_local")
            self.assertEqual(read.call_count, 6)
            self.assertAlmostEqual(read.call_args_list[-1].args[2], 140.2)
            self.assertIn("初猜 dvorak_local", cli.format_row(row))
            self.assertIn("初猜 dvorak_local", cli.format_row(row, batch=True))
        with filename.open(encoding="utf-8-sig") as f:
            self.assertEqual(next(csv.DictReader(f))["initial_track_source"], "dvorak_local")
        self.invoke(*args, "--utc", STAMP, status=1)
        with patch.object(w.hsd, "replay_track", return_value=dict(points=[
                dict(utc=STAMP, lat=0, lon=140.7)])):
            for dt in (-61, 61):
                out, _ = self.invoke("--storm", "2430", "--utc", w.iso(T+dt*MIN), "--json", status=1)
                self.assertIn("±60 min", json.loads(out)["error"])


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
        crop, tile = w.stitch_500_crop(fldk, *CENTER, keep_b5=True)
        np.testing.assert_array_equal(crop.temperature, b.temperature)
        self.assertEqual(tile.bt_c.dtype, np.float32)
        self.assertEqual(w.sample_eye_diagnostics(fldk, lat, lon, tile=tile), obs)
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
    def test_geo_anchor_b13_for_all_models_and_orig_isolation(self):
        hsd_files(self.root)
        pts = [(T, -.12, 140.7)]
        cache = {}
        frames = w.prepare_frames(T, pts, self.root, offline=True, crops=cache, keep_b5=True)
        native = frames[-1].tile.bt_c[3]
        native[32, 41:43] = [-18.234, np.nan]  # 区分 B13 与其余四通道及行序
        for kind, flags in (("v1", 0), ("lat", 26), ("m2", 58), ("m3", 58)):
            for mode in ("geo", "orig"):
                args = cli.parser().parse_args(["--offline", "--cache", str(self.root),
                                                "--center", "-0.12", "140.7",
                                                "--model-set", kind, "--center-mode", mode])
                with (self.subTest(kind=kind, mode=mode),
                      patch.object(w, "prepare_frames", wraps=w.prepare_frames) as prepare,
                      patch.object(cli, "describe_with_diag", wraps=cli.describe_with_diag) as describe,
                      patch.object(cli, "polar_5band_quantiles", wraps=cli.polar_5band_quantiles) as polar,
                      patch.object(cli, "predict_ensemble", return_value={})):
                    cli.infer(args, T, False, pts, None, [SimpleNamespace(flags=flags)], cache)
                    extended = kind in ("m2", "m3")
                    self.assertEqual(prepare.call_args.kwargs["keep_b5"], extended or mode == "geo")
                    self.assertEqual(describe.call_args.kwargs["geo"], mode == "geo")
                    anchor = describe.call_args.kwargs["anchor_b13"]
                    if mode == "geo":
                        step = 1 if kind == "v1" else -1
                        k = native[::step] + 273.15
                        valid = np.isfinite(k)
                        self.assertIsInstance(anchor, cli.AnchorB13)
                        np.testing.assert_array_equal(anchor.valid, valid)
                        np.testing.assert_array_equal(anchor.temperature[valid], np.rint(k[valid]*100 - 15000))
                        np.testing.assert_array_equal(anchor.temperature[~valid], 10000)
                    else:
                        self.assertIsNone(anchor)
                    if extended:
                        np.testing.assert_array_equal(polar.call_args.args[0][3], native[::-1] + 273.15)
                    else:
                        polar.assert_not_called()

    def test_missing_pixels_before_missing_anchor_tile(self):
        hsd_files(self.root)
        frames = w.prepare_frames(T, PTS, self.root, offline=True)
        args = cli.parser().parse_args(["--offline", "--center", "0", "140.7"])
        with patch.object(w, "prepare_frames", return_value=frames):
            for error in ("缺少五波段亮温", "眼区无有效亮温"):
                with self.assertRaisesRegex(w.ci.MissingScan, error):
                    cli.infer(args, T, False, PTS, None, [SimpleNamespace(flags=58)], {})
                frames[-1].crop.valid.fill(False)

    def test_sh_native_relocation_and_missing_target_pixels(self):
        for lag in w.LAGS_MIN:
            hsd_files(self.root, T + lag*MIN)
        for kind in ("m2", "m3", "lat", "v1"):
            models(self.root, kind)
            use_b13 = kind in ("m2", "m3")
            frames = w.prepare_frames(T, [(T, -.12, 140.7)], self.root, enforce_window=False,
                                      offline=True, keep_b5=use_b13)
            self.assertEqual(len(frames), 6)
            self.assertTrue(all(frame.tile is None for frame in frames[:-1]))
            anchor = frames[-1]
            if use_b13:
                anchor.tile.bt_c[3].fill(np.nan)
            with (self.subTest(kind=kind), patch.object(w, "prepare_frames", return_value=frames),
                  patch.object(cli, "describe_with_diag", wraps=cli.describe_with_diag) as describe,
                  patch.object(cli, "polar_5band_quantiles", wraps=cli.polar_5band_quantiles) as polar,
                  patch.object(w, "relocated_latlon", wraps=w.relocated_latlon) as relocate,
                  patch.object(cli, "predict_ensemble", wraps=cli.predict_ensemble) as predict):
                out, _ = self.invoke("--center", "-0.12", "140.7", "--utc", STAMP, "--json",
                                     "--offline", "--model-set", kind)
                row = json.loads(out)
                for frame, crop in zip(frames, describe.call_args.args[0], strict=True):
                    step = 1 if kind == "v1" else -1
                    self.assertEqual(crop.y, 250. if kind == "v1" else 249.)
                    np.testing.assert_array_equal(crop.valid, frame.crop.valid[::step])
                    np.testing.assert_array_equal(crop.temperature, frame.crop.temperature[:, ::step])
                center = predict.call_args.args[1]
                native_y = center.wc_y if kind == "v1" else 499. - center.wc_y
                self.assertEqual(relocate.call_args.args[-1], native_y)
                self.assertEqual(row["wc_y"], native_y)
                self.assertAlmostEqual(row["wc_lat"], 0., places=6)
                if use_b13:
                    kelvin, valid, earth, x, y = polar.call_args.args
                    self.assertEqual((x, y), (center.wc_x, center.wc_y))
                    np.testing.assert_array_equal(kelvin, anchor.tile.bt_c[:, ::-1] + 273.15)
                    np.testing.assert_array_equal(valid, anchor.crop.valid[::-1])
                    np.testing.assert_array_equal(earth, valid)
                    d = predict.call_args.kwargs["b13_diags"]
                    self.assertEqual(d.dtype, np.float64)
                    self.assertTrue(np.isnan(d[5]))
                    self.assertIsNone(row["b13_max_c"])
                    self.assertTrue(np.isfinite(row["dp_mean"]))
                else:
                    polar.assert_not_called()

    def test_import_gen2_names_and_reject_bad_fold(self):
        source = self.root / "source"
        source.mkdir()
        for kind, prefix in (("m2", "m2_"), ("m2", "gen2_s4b_orig_lat_"),
                             ("m2", "gen2_s4b_m2_lat_"), ("m3", "gen2_s4b_m3_lat_")):
            src = source / prefix
            src.mkdir()
            models(src, kind)
            for k, p in enumerate(weights.select_models(kind, src)):
                p.rename(src / f"{prefix}fold{k}.v1m")
            args = ["--init-weights", "--offline", "--from-dir", str(src), "--model-set", kind, "--json"]
            out, _ = self.invoke(*args)
            for k, name in enumerate(json.loads(out)["weights"]):
                self.assertEqual(Path(name).name, f"{kind}_fold{k}.v1m")
                self.assertEqual(Path(name).read_bytes(), (src / f"{prefix}fold{k}.v1m").read_bytes())
            last = src / f"{prefix}fold4.v1m"
            data = last.read_bytes()
            last.write_bytes(data[:-8] + struct.pack("<d", np.nan))
            self.assertIn("fold4", self.invoke(*args, status=1)[1])
            self.assertEqual((self.root / f"{kind}_fold4.v1m").read_bytes(), data)
        with patch.object(weights, "SIBLING_MODELS", source):
            models(source, "m3")
            self.invoke("--init-weights", "--offline", "--force", "--model-set", "m3")
            self.assertEqual((source / "m3_fold4.v1m").read_bytes(), (self.root / "m3_fold4.v1m").read_bytes())

    def test_wrong_gen2_block_count(self):
        src = self.root / "source"
        src.mkdir()
        models(src, "m3")
        for k, p in enumerate(weights.select_models("m3", src)):
            p.rename(src / f"m2_fold{k}.v1m")
        with self.assertRaisesRegex(ValueError, "2 个 B13 块"):
            weights.init_weights(self.root, from_dir=src)
        self.assertFalse(list(self.root.glob("*.v1m")))
        _, err = self.invoke("--weights-dir", str(src), "--center", "0", "140.7", "--offline", status=1)
        self.assertIn("2 个 B13 块", err)

    def test_release_override_resume_and_failure(self):
        src = self.root / "source"
        src.mkdir()
        models(src, "m2")
        base = "https://example.invalid/test"
        self.enterContext(patch.dict(os.environ, ZHUIFENG_WEIGHTS_BASE_URL=base + "/"))
        self.enterContext(patch.object(weights, "SIBLING_MODELS", self.root / "absent"))
        self.assertIn("--from-dir PATH", self.invoke("--init-weights", "--offline", status=1)[1])
        with patch("urllib.request.urlopen", side_effect=w.HTTPError(base, 404, "missing", {}, None)):
            err = self.invoke("--init-weights", status=1)[1]
            self.assertIn(base + "/m2_fold0.v1m", err)
            self.assertIn("--init-weights --from-dir PATH", err)
        payloads = {p.name: p.read_bytes() for p in src.glob("*.v1m")}
        hashes = {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in payloads.items()}
        (self.root / "m2_fold0.v1m.part").write_bytes(payloads["m2_fold0.v1m"][:10])

        def download(request, timeout):
            name = request.full_url.rsplit("/", 1)[1]
            self.assertEqual(request.full_url, f"{base}/{name}")
            start = 10 if name == "m2_fold0.v1m" else 0
            if start:
                self.assertEqual(request.get_header("Range"), "bytes=10-")
            size = len(payloads[name])
            response = io.BytesIO(payloads[name][start:])
            response.status = 206 if start else 200
            response.headers = {"Content-Range": f"bytes {start}-{size-1}/{size}"}
            return response

        with (patch.object(weights, "EXPECTED_V2_SHA256", hashes),
              patch("urllib.request.urlopen", side_effect=download) as fetch):
            self.invoke("--init-weights")
            self.assertEqual(fetch.call_count, 5)
            for p in weights.select_models("m2", self.root):
                self.assertEqual(p.read_bytes(), payloads[p.name])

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
        _, error = self.invoke("--model-set", "lat", "--center", "0", "140.7", "--utc", STAMP,
                               "--offline", status=1)
        self.assertIn("--init-weights --force", error)

    def test_six_frames_cache_and_replay(self):
        models(self.root, "m2")
        for lag in w.LAGS_MIN:
            hsd_files(self.root, T+lag*MIN)
        flags = ["--offline", "--json", "--utc", STAMP]
        with (patch.object(cli, "load_model", wraps=load_model) as load,
              patch.object(w, "_paste", wraps=w._paste) as paste,
              patch.object(w.ci, "sample_band_bilinear", side_effect=AssertionError("不重复读取锚帧")),
              patch.object(w, "stitch_500_crop", wraps=w.stitch_500_crop) as stitch):
            rows = json.loads(self.invoke(*flags, "--center", "0", "140.7", "--utc", STAMP)[0])
            self.assertEqual(load.call_count, 5)
            self.assertEqual(stitch.call_count, 6)
            self.assertEqual([call.args[1] for call in paste.call_args_list],
                             [*w.H9DP_BANDS, 13, *(w.H9DP_BANDS * 5)])
        self.assertEqual(rows[0]["model_set"], "m2")
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[0]["span_min"], 300.)
        self.assertFalse(rows[0]["degraded_history"])
        self.assertEqual(rows[0]["frame_count"], 6)
        spec = f"{w.iso(T-300*MIN)},0,140.7;{STAMP},0,140.7"
        self.assertEqual(rows[0]["initial_track_source"], "manual_center")
        manual = dict(rows[0], initial_track_source="manual_track")
        self.assertEqual(json.loads(self.invoke(*flags, "--track", spec)[0]), manual)
        track = dict(points=[dict(utc=w.iso(t), lat=lat, lon=lon)
                             for t, lat, lon in w.parse_track_arg(spec)])
        with patch.object(sys, "stdin", io.StringIO(json.dumps(track))):
            self.assertEqual(json.loads(self.invoke(*flags, "--track-stdin")[0]),
                             dict(rows[0], initial_track_source="replay_track"))
        late = w.iso(T+61*MIN)
        out, _ = self.invoke(*flags, "--track", spec, "--utc", late)
        self.assertIn("60", json.loads(out)[1]["error"])

    def test_default_utc_in_mixed_directory_uses_track_window(self):
        models(self.root, "m2")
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
        self.assertIn("H9V1MOD2", self.measure("--offline", "--model-set", "lat", status=1)[1])
        with self.assertRaises(w.ci.MissingScan):
            w.fetch_ahi_scene(T-MIN, PTS, w.DIAG_BANDS, self.root, offline=True)

    def test_batch_independence_and_formats(self):
        models(self.root, "m2")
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
        for word in ("目标 UTC", "扫描 UTC", "Target", "m2", "重定位", "偏移", "Poor", "dP =",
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
        self.assertIn("m2_fold0", self.measure("--offline", status=1)[1])
        self.assertIn("phase1a_lat_fold0", self.measure("--model-set", "lat", "--offline", status=1)[1])
        self.assertIn("缺少", self.invoke("--offline", "--init-weights", "--model-set", "lat", "--weights-dir",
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
            active.assert_called_once_with(read=w.active_feed, disk_only=True)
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
            out, _ = self.invoke("--init-weights", "--model-set", "lat", "--offline", "--force", "--json")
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
            self.invoke("--init-weights", "--model-set", "lat", "--offline")
            self.assertTrue(all(weights._valid_lat(p) for p in weights.select_models("lat", self.root)))
            (self.root / "fold0.v1m").write_bytes(b"bad")
            self.assertIn("SHA-256", self.invoke("--offline", "--init-weights", "--model-set", "lat", status=1)[1])

    def test_mirror_resume_and_hash(self):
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
        models(self.root, "m2")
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

        # 2) 单帧默认生成 1380x770 业务风左廓线右切图面板，落盘 <storm>/单帧图/，--preview 调用 open_preview
        with patch.object(cli, "open_preview") as preview:
            _, err = self.measure("--utc", STAMP, "--storm-name", "2631 In-fa", "--poci", "1006", "--preview")
            preview.assert_called_once()
            single_png = Path(preview.call_args.args[0])
        self.assertIn("已保存图像", err)
        self.assertTrue(single_png.is_file())
        self.assertEqual(single_png.parent, plots / "2631 In-fa" / "单帧图")
        self.assertEqual(single_png.name, "2631 In-fa_20240801_0600Z_H9dP.png")
        with Image.open(single_png) as im:
            self.assertEqual(im.size, (1380, 770))
            rgb = np.asarray(im.convert("RGB"))
            white_frac = float(np.all(rgb >= 245, axis=-1).mean())
            self.assertGreater(white_frac, 0.60)
            sat = rgb.max(axis=-1).astype(int) - rgb.min(axis=-1).astype(int)
            self.assertGreater(int(np.count_nonzero(sat >= 40)), 200)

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

        # 5) 默认多帧折线图落盘 <storm>/折线图/ 及无 storm 回退路径、跨高频空档断线规则
        from 暖心测压 import wc_plot
        with patch.object(cli, "open_preview") as preview:
            self.measure(*flags, "--storm-name", "2631 In-fa", "--preview")
            preview.assert_called_once()
            tl_png = Path(preview.call_args.args[0])
        self.assertEqual(tl_png.parent, plots / "2631 In-fa" / "折线图")
        self.assertEqual(tl_png.name, "2631 In-fa_20240801_0540Z-20240801_1000Z_H9dP.png")
        self.assertTrue(tl_png.is_file())
        sample_rows = [dict(scan_utc=w.iso(times[0])), dict(scan_utc=w.iso(times[-1]))]
        self.assertEqual(
            wc_plot.default_plot_path(plots, "", sample_rows, timeline=False),
            plots / "单帧图" / "warm_core_20240801_1000Z_H9dP.png",
        )
        self.assertEqual(
            wc_plot.default_plot_path(plots, "", sample_rows, timeline=True),
            plots / "折线图" / "warm_core_20240801_0540Z-20240801_1000Z_H9dP.png",
        )
        # 两段高频 10 min 窗口隔 17.5 h -> 断开；稀疏极轨隔 18 h -> 连线，隔 31 h -> 断开
        hf_gap = [T, T + 10*MIN, T + 20*MIN, T + 1070*MIN, T + 1080*MIN, T + 1090*MIN]
        self.assertEqual(wc_plot._split_contiguous(hf_gap), [[0, 1, 2], [3, 4, 5]])
        sparse_conn = [T, T + 300*MIN, T + 1380*MIN, T + 1800*MIN]
        self.assertEqual(wc_plot._split_contiguous(sparse_conn), [[0, 1, 2, 3]])
        sparse_brk = [T, T + 300*MIN, T + 2160*MIN, T + 2400*MIN]
        self.assertEqual(wc_plot._split_contiguous(sparse_brk), [[0, 1], [2, 3]])

    def test_comparison_timeline_with_motis(self):
        from PIL import Image
        from 暖心测压 import wc_plot

        def row(dt_min, dp, std=2.5, *, sealed=False, poci=None, model="m2"):
            r = dict(
                target_utc=w.iso(T + dt_min * MIN),
                scan_utc=w.iso(T + dt_min * MIN),
                satellite="H09",
                model_set=model,
                dp_mean=dp,
                dp_std=std,
                sealed_anchor=sealed,
                degraded_history=False,
            )
            if poci is not None:
                r.update(poci_hpa=poci, mslp_est_hpa=poci - dp)
            return r

        motis = [
            dict(utc=w.iso(T - 10 * MIN), dp_hpa=64.0, quality="Good", satellite="AQUA"),
            dict(utc=w.iso(T + 30 * MIN), dp_hpa=70.5, quality="Fair", satellite="TERRA"),
            dict(utc=w.iso(T + 70 * MIN), dp_hpa=55.0, quality="Poor", satellite="AQUA"),
        ]
        # 单联（无 POCI）
        rows_s = [row(0, 62.0), row(20, 68.0), row(40, 66.0, sealed=True), row(60, 63.0)]
        ref_s = [row(0, 52.0, model="v1"), row(20, 58.0, model="v1"),
                 row(40, 54.0, model="v1"), row(60, 51.0, model="v1")]
        p_single = self.root / "cmp_single.png"
        wc_plot.render_comparison_timeline(p_single, "2025 Errol", rows_s, ref_s, motis_points=motis)
        with Image.open(p_single) as im:
            self.assertEqual(im.size, (1520, 495))
            rgb = np.asarray(im.convert("RGB"))
            self.assertGreater(float(np.all(rgb >= 245, axis=-1).mean()), 0.70)
            sat = rgb.max(axis=-1).astype(int) - rgb.min(axis=-1).astype(int)
            self.assertGreater(int(np.count_nonzero(sat >= 40)), 500)

        # 双联（含 POCI）
        rows_d = [row(0, 62.0, poci=1008.0), row(20, 68.0, poci=1008.0),
                  row(40, 66.0, sealed=True, poci=1008.0), row(60, 63.0, poci=1008.0)]
        p_dual = self.root / "cmp_dual.png"
        wc_plot.render_comparison_timeline(p_dual, "2631 In-fa", rows_d, ref_s, motis_points=motis)
        with Image.open(p_dual) as im:
            self.assertEqual(im.size, (1520, 870))
            rgb = np.asarray(im.convert("RGB"))
            # 确认下联存在海蓝像素 (#095fac -> B > R + 40)
            blue_mask = (rgb[..., 2].astype(int) - rgb[..., 0].astype(int)) > 40
            self.assertGreater(int(np.count_nonzero(blue_mask)), 200)
