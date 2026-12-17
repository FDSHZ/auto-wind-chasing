from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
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
    def test_eye_tracking_footer(self):
        draw_text = ImageDraw.ImageDraw.text
        labels = []

        def capture(draw, xy, text, *args, **kwargs):
            if xy == (60, 1061):
                bounds = draw.textbbox(xy, text, font=kwargs["font"], anchor=kwargs["anchor"])
                labels.append((text, bounds))
            return draw_text(draw, xy, text, *args, **kwargs)

        with TemporaryDirectory() as folder, patch.object(ImageDraw.ImageDraw, "text", capture):
            for ea in (.5, 0., -.5, None):
                data = dict(utc=UTC, center=[15, 130], pattern="eye", CF=5.5+(ea or 0), E=5.5, EA=ea)
                report = dict(band=13, center_source="ir_eye")
                dt.apply_row(report, rules.analyze([], data), "S1")
                plot.render(Path(folder)/"eye.png", R, data["center"], .5, report)
                text, bounds = labels.pop()
                kind = "眼型" if ea is None else f"眼型 (E 5.5 / EA {ea:+.1f})"
                self.assertEqual(" ".join(text.split()), kind + f" DT {report['DT']:.1f} "
                                 f"连续 FT {report['FT_cont']:.2f} FT {report['FT']:.1f} CI {report['CI']:.1f}")
                self.assertLessEqual(bounds[2], 1245)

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
            self.assertEqual(image.size, (1280 if single or missing or not flag else 2140, 1150))
            if image.width == 2140:
                self.assertGreater(len(image.crop((1280, 85, 2080, 885)).getcolors(1000000)), 5)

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
