from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from test_patterns_and_bf import R, X, UTC, rainband, spiral
import dvorak_dt as dt
import ascat_nrt
import center_fix
import dvorak_plot as plot
import dvorak_rules as rules
import hsd_inputs as hsd


class Rulers(unittest.TestCase):
    def test_independent_import(self):
        # A stub plot module cannot add the project root on dvorak_dt's behalf.
        script = """import sys, types
sys.path.insert(0, sys.argv[1])
sys.modules["dvorak_plot"] = types.ModuleType("dvorak_plot")
import dvorak_dt, zhuifeng_common
print(zhuifeng_common.__file__)
"""
        base = Path(dt.__file__).resolve().parent
        with TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", script, str(base)],
                                    cwd=folder, capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()), base.parent / "zhuifeng_common.py")

    def test_eye_tracking_footer(self):
        draw_text = ImageDraw.ImageDraw.text
        labels = []

        def capture(draw, xy, text, *args, **kwargs):
            if 1054 < xy[1] < 1198:
                bounds = draw.textbbox(xy, text, font=kwargs["font"], anchor=kwargs["anchor"])
                labels.append((text, bounds))
            return draw_text(draw, xy, text, *args, **kwargs)

        with TemporaryDirectory() as folder, patch.object(ImageDraw.ImageDraw, "text", capture):
            for ea in (.5, 0., -.5, None):
                labels.clear()
                data = dict(utc=UTC, center=[15, 130], pattern="eye", CF=5.5+(ea or 0), E=5.5, EA=ea)
                report = dict(band=13, center_source="ir_eye")
                dt.apply_row(report, rules.analyze([], data), "S1")
                plot.render(Path(folder)/"eye.png", R, data["center"], .5, report)
                texts = [" ".join(text.split()) for text, _ in labels]
                self.assertEqual(texts[:2], ["眼型", "" if ea is None else f"E 5.5 / EA {ea:+.1f}"])
                self.assertEqual(texts[3:7], [f"DT {report['DT']:.1f}", f"连续 FT {report['FT_cont']:.2f}",
                                             f"FT {report['FT']:.1f}", f"CI {report['CI']:.1f}"])
                self.assertEqual(texts[7:], [f"1-min {report['wind_1min_kt']} kt",
                                             f"JMA 10-min {report['wind_jma_10min_kt']} kt",
                                             f"Koba MSLP {report['mslp_koba_hpa']} hPa", "CI 规则 beven"])
                for (_, bounds), edge in zip(labels, [208, 912, 1208] + [320, 616, 912, 1208]*2):
                    self.assertLess(bounds[2], edge)

    def test_single_measurement_table(self):
        draw = ImageDraw.Draw(Image.new("RGB", (1232, 1230), "white"))
        with patch.object(plot, "label", wraps=plot.label) as labels:
            plot.draw_table(draw, dict(pattern="shear", CF=2.5, distance_nmi=40.))
        texts = [" ".join(call.args[3].split()) for call in labels.call_args_list]
        self.assertIn("RAW-DT / CF 2.5", texts)
        self.assertIn("中心在对流边缘外 40.0 nmi", texts)

    def assert_ruler_draws(self, result):
        tile = Image.new("RGB", (900, 900))
        plot.draw_ruler(ImageDraw.Draw(tile, "RGBA"), result, [15, 130], 3)
        self.assertIsNotNone(tile.getbbox())

    def test_displacement_threshold_and_bf_gate(self):
        center = [15, 130]
        def paint(distance, **kwargs):
            tile = Image.new("RGB", (900, 900))
            initial = hsd.xy_to_latlon(distance*hsd.NMI_KM, 0, *center)
            plot.draw_ruler(ImageDraw.Draw(tile, "RGBA"), dict(input_center=initial, **kwargs),
                          center, 3)
            return tile.getbbox()

        self.assertIsNone(paint(1.99))
        self.assertIsNotNone(paint(2.))
        ruler = {}
        value = dt.auto_bf(rainband(180), .5, ruler)
        self.assertIsNotNone(paint(0, ruler=ruler, auto_bf=value))
        self.assertIsNone(paint(0, ruler=ruler, auto_bf=value, BF=0.))
        self.assertIsNotNone(paint(0, ruler=ruler, auto_bf=value, BF=.5))

    def test_band_and_cold_axis(self):
        for sign in (1, -1):
            result = dt.curved_band(spiral(.9, sign, -72), .5, sign*15)
            r = result["ruler"]
            self.assertEqual(r["rotation"], "CCW" if sign == 1 else "CW")
            self.assertEqual(r["focus_offset_nmi"], result["focus_offset_nmi"])
            self.assertEqual(r["phase_deg"] % 6, 0)
            self.assertAlmostEqual((r["end_idx"]-r["start_idx"]+1)/120, result["wraps"])
            self.assertTrue(r["start_idx"] <= r["cold_start_idx"] < r["cold_end_idx"] <= r["end_idx"])
            json.dumps(r, allow_nan=False)
            self.assert_ruler_draws(result)

    def test_pixel_edges(self):
        for edge in (-44, 27):
            field = np.where(X >= edge, -65., 20.)
            result = dt.shear(field, .5)
            self.assertEqual(result["ruler"], dict(dx_nmi=edge-.25, dy_nmi=0.))
            self.assertEqual(result["distance_nmi"], edge-.25)
            if edge < 0:
                embedded = dt.embc(field, .5)
                self.assertEqual(embedded["ruler"], result["ruler"])
                self.assertEqual(embedded["depths_nmi"][embedded["level"]], .25-edge)
                self.assert_ruler_draws(embedded)

    def test_eye_outer_band_and_replay(self):
        field = rainband(180)
        field[R < 40] = -65
        field[R < 10] = 15
        eye = dt.eye(field, .5)
        result = dt.classify(field, .5, 15, detected_eye=eye, allow_embc=False)
        r = result["ruler"]
        self.assertEqual(len(r["inner_nmi"]), 72)
        _, start, end = r["chord_deg_nmi"]
        self.assertEqual(end-start, eye["widths_nmi"][eye["E_level"]])
        bf = r["bf"]
        self.assertTrue(bf["start_deg"] < 360 < bf["end_deg"])
        self.assertTrue(bf["window_nmi"][0] <= bf["radius_nmi"] <= bf["window_nmi"][1])
        result.update(utc=UTC, center=[15, 130])
        self.assert_ruler_draws(result)
        inputs = dt.frame_inputs(result)
        self.assertNotIn("ruler", json.dumps(inputs, allow_nan=False))
        fallback = result["auto_patterns"]["fallback"]
        dt.apply_row(result, dict(pattern=fallback["pattern"], inputs=inputs), "S1")
        self.assertEqual(result["ruler"], fallback["ruler"])


class Timeline(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "S1/强度曲线.png"

    def test_jma_pairs_axis_and_intervals(self):
        rows = [dict(utc="2026-06-01T18:00Z", CI=8, FT=8, seeded=True),
                dict(utc=UTC, CI=2, FT=2, center=[15, 140],
                     inputs=dict(track_source="jma", track_wind_kt=40)),
                dict(utc="2026-06-02T06:00Z", CI=2.5, FT=2.5, pattern="eye", center=[31, 116],
                     inputs=dict(track_source="jma", track_wind_kt=35)),
                dict(utc="2026-06-02T12:00Z", CI=2.5, FT=1.5, ccc=True,
                     inputs=dict(track_source="jma", track_wind_kt=0)),
                dict(utc="2026-06-02T18:00Z", FT=3)]
        with patch.object(plot, "label", wraps=plot.label) as labels:
            plot.render_timeline(self.path, "S1", rows[::-1])
        seen = {c.args[3]: c.args[1:3] for c in labels.call_args_list}
        self.assertIn("风速  /  JMA 10-min kt", seen)
        self.assertIn(rules._wind_summary("10m", [(36, 40), (43, 35)]), seen)
        self.assertIn(plot.DISCLAIMER, seen)
        self.assertAlmostEqual(seen["2.5"][1], 768-592*43/60)
        self.assertEqual(seen["06-02 00Z"][0], 104)
        with Image.open(self.path) as chart:
            self.assertEqual(chart.size, (1560, 880))
            self.assertEqual(chart.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(chart.getpixel((94, 176)), (48, 61, 71))
            self.assertEqual(chart.getpixel((104, int(768-592*40/60))), (213, 75, 19))
            self.assertEqual(chart.getpixel((350, 760)), (181, 137, 73))
            self.assertEqual(chart.getpixel((766, 748)), (9, 148, 126))
            self.assertEqual(chart.getpixel((1190, 748)), (147, 102, 191))
            colors = chart.crop((800, 340, 1428, 520)).getcolors()
            self.assertIn((133, 62, 134), {rgb for _, rgb in colors})

    def test_one_minute_scale_and_mixed_archive(self):
        rows = [dict(utc=UTC, CI=1.5, FT=1), dict(utc="2026-06-02T00:10Z", CI=3, FT=2)]
        with patch.object(plot, "label", wraps=plot.label) as labels:
            plot.render_timeline(self.path, "S1", rows)
        seen = [c.args[3] for c in labels.call_args_list]
        self.assertIn("风速  /  1-min kt", seen)
        self.assertIn("1.0 / 1.5", seen)
        self.assertIn("06-02 00:10Z", seen)
        self.assertNotIn("路径", seen)
        for source in ("jtwc", "local"):
            rows[0]["inputs"] = dict(track_source=source, track_wind_kt=30)
            rows[1]["inputs"] = dict(track_source="jma", track_wind_kt=55)
            self.assertEqual(plot._track_points(rows), (False, [(0, 30)], 1))

    def test_adaptive_ticks(self):
        start = rules.instant(UTC)
        for hours in (1/6, 2, 6, 12, 36, 120, 720, 2400):
            ticks = list(plot._utc_ticks(start, start+hours*rules.HOUR))
            self.assertTrue(2 <= len(ticks) <= 10)
            self.assertEqual(len({text for _, text in ticks}), len(ticks))
            for (a, text), (b, _) in zip(ticks, ticks[1:]):
                self.assertGreater(1324*((b-a)/(hours*rules.HOUR)), plot.font(17).getlength(text))


class Panels(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(rules, "RECORDS", self.folder))
        self.enterContext(patch.object(hsd, "required_segments", return_value=[4]))
        self.enterContext(patch.object(hsd, "read_hsd", return_value=(
            {"band_num": 13, "segment_num": 4}, None)))
        def sample(frames, lat, lon):
            if lat.shape == X.shape:
                return np.where(X > 30, -60., 18.)
            return np.linspace(-2, 2, lat.size).reshape(lat.shape)

        self.enterContext(patch.object(hsd, "sample", side_effect=sample))
        self.enterContext(patch.object(dt, "find_eye", return_value=None))

    def run_frame(self, source, flag=None, single=False, missing=False):
        path = self.folder/"bd.png"
        argv = ["dt", "--local", "fixture", "--utc", UTC, "--center", "15", "130",
                "--output", str(path), "--storm", "S1", "--pattern", "shear"]
        if flag:
            argv.append(flag)
        if single:
            argv.append("--no-panel")
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
            dt.main()
        report = json.loads(out.getvalue())
        history = (self.folder/"S1.json").read_text(encoding="utf8")
        self.assertEqual(json.loads(history)[-1]["inputs"]["center_source"], source)
        self.assertEqual(report["center_source"], source)
        self.assertNotIn("_panel", out.getvalue()+history)
        self.assertNotIn("ruler", history)
        self.assertIn("ruler", report)
        with Image.open(path) as image:
            image.load()
            self.assertEqual(image.size, (1232 if single or missing or not flag else 2180, 1230))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            for xy in [(24, 20), (82, 118), (982, 1018), (1054, 118), (1100, 1018),
                       (24, 1054), (616, 1122), (1208, 1198)]:
                self.assertEqual(image.getpixel(xy), (48, 61, 71))
            if image.width == 2180:
                for xy in [(1256, 20), (1256, 118), (2156, 1018), (1256, 1198)]:
                    self.assertEqual(image.getpixel(xy), (48, 61, 71))
                self.assertGreater(len(image.crop((1256, 118, 2156, 1018)).getcolors(1000000)), 5)
                if source == "ascat_llcc":
                    self.assertEqual(image.getpixel((1260, 122)), (10, 26, 41))

    def test_single_and_ascat(self):
        self.run_frame("initial_guess")
        summary = dict(raw_center=[15.1, 130.1], platform="Metop-B", score=.7,
                       confidence="high", overpass_utc=UTC, max_wind_kt=30., n_vectors=25)
        scene = dict(summary=summary, origin=[15, 130],
                     vectors=np.array([[0, 30, -40, 230], [50, 0, 10, 0], [3, 4, 5, 6],
                                       [5, 6, 7, 8], [0, .3, 1, 1], [15]*4]))
        with patch.object(ascat_nrt, "retrieve", return_value=(scene, None)), patch.object(
                plot, "barb", wraps=plot.barb) as barb:
            self.run_frame("ascat_llcc", "--ascat-fix")
            self.run_frame("ascat_llcc", "--ascat-fix", single=True)
            self.assertEqual(barb.call_count, 2)

    def test_microwave(self):
        pps, mw = Mock(), Mock(STEP=2.)
        scene = SimpleNamespace(horns={"A": {}})
        pps.fetch_overpass.return_value = SimpleNamespace(scene=scene, paths=[], overpass_utc=UTC)
        mw.find_mw_center.return_value = SimpleNamespace(center=[15.1, 130.1], sensor="GMI",
            score=.5, ring_detected=True, confidence="high", overpass_utc=UTC)
        mw._fields.return_value = (np.linspace(100, 300, 2*161**2).reshape(2, 161, 161), None)
        with patch.dict(sys.modules, pps_nrt=pps, mw_center=mw):
            self.run_frame("mw_archer", "--mw-fix")
            mw._fields.return_value = (None, None)
            self.run_frame("mw_archer", "--mw-fix", single=True)
            mw._fields.assert_called_once()
            self.run_frame("mw_archer", "--mw-fix", missing=True)

    def test_cloud_motion_day_and_night(self):
        theta = np.arange(36)*np.pi/18
        vectors = [50*np.cos(theta)+20, 50*np.sin(theta), -10*np.sin(theta+.3), 10*np.cos(theta+.3)]
        with patch.object(hsd, "fetch", return_value="fixture"), patch.object(
                center_fix, "cloud_vectors", return_value=vectors):
            for zenith in (20, 120):
                with patch.object(center_fix, "solar_zenith", return_value=zenith):
                    self.run_frame("vis_cloud_motion", "--vis-fix")

    def test_storm_output_subfolder(self):
        base = Path(dt.__file__).resolve().parent
        with patch.object(plot, "render"):
            argv = ["dt", "--local", "fixture", "--utc", UTC, "--center", "15", "130",
                    "--storm", "Fixture", "--pattern", "shear", "--dry-run"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
                dt.main()
            self.assertEqual(json.loads(out.getvalue())["png"],
                             str(base / "出图/Fixture/Fixture_20260602_0000_B13_BD.png"))
            argv = ["dt", "--local", "fixture", "--utc", UTC, "--center", "15", "130",
                    "--pattern", "shear"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
                dt.main()
            self.assertEqual(Path(json.loads(out.getvalue())["png"]).parent, base / "出图/测试")
        with (patch.object(sys, "argv", ["dt", "--center", "15", "130", "--storm", "../escape"]),
              patch.object(sys, "stderr", StringIO()), self.assertRaises(SystemExit)):
            dt.main()
