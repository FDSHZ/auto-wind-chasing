from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import center_fix
import dvorak_plot as plot
import dvorak_rules as rules
import hsd_inputs as hsd


HTML = """<title>Digital Typhoon: Typhoon 202630 (CHAMPI) - Detailed Track</title>
<table><tr><th>Year</th><th>Month</th><th>Day</th><th>Hour (UTC)</th>
<th>Lat.</th><th>Long.</th><th>Class</th><th>Pressure</th><th>Wind (kt)</th></tr>
<tr><td>2026</td><td>10</td><td>2</td><td>00</td><td>20.5</td><td>140.0</td>
<td>3</td><td>990</td><td><b>45</b></td></tr>
<tr><td>2026</td><td>10</td><td>2</td><td>06</td><td>21</td><td>142</td>
<td>6</td><td>994</td><td>-</td></tr></table>"""


def deck(name="CHAMPI", radius=34):
    fields = ["WP", "29", "2026100200", "", "BEST", "0", "125S", "1795W",
              "55", "980", "TS", str(radius)]
    return ", ".join(fields + [""]*(27-len(fields)) + [name, "D"])


BASE = rules.instant("2026-10-02T00:00Z")


def point(hour, wind=25, status="TD", **kwargs):
    return hsd.track_point(BASE + hour*rules.HOUR, 15, 140, wind, status, **kwargs)


def track(*points, source="jtwc"):
    return hsd.make_track(source, "ReplayTest", "", points)


class Sources(unittest.TestCase):
    def test_normalize_storm_number(self):
        for token in ("2630", "T2630", "t202630", "202630"):
            storm = hsd.normalize_storm_number(token)
            self.assertEqual(storm, hsd.StormNumber("2026", "30", "", "2630"))
            self.assertEqual(storm.aliases, {"2630"})
        for token in ("wp292026", "202629W", "2629w", "29W", "202629WP"):
            storm = hsd.normalize_storm_number(token, year="2026")
            self.assertEqual(storm, hsd.StormNumber("2026", "29", "wp", "202629W"))
            self.assertEqual(storm.aliases, {"WP292026", "202629WP", "202629W"})
        for token in ("", "TD01", "30", "WP29", "WP2926", "202629Z", "2630-Champi",
                      "JMA-2026-2630", "JTWC-2026-29W"):
            self.assertIsNone(hsd.normalize_storm_number(token), token)

    def test_active_numbers(self):
        for source, token, expected in [
                ("JMA", "3", "2503"), ("JMA", "T30", "2530"), ("JMA", "2630", "2630"),
                ("JTWC", "WP29", "202529W"), ("JTWC", "wp2926", "202629W"),
                ("JTWC", "SH072027", "202707S"), ("JTWC", "2707P", "202707P")]:
            number = hsd.normalize_storm_number(token, source=source, year="2025")
            self.assertEqual(number.code, expected)
        southern = hsd.normalize_storm_number("SH072027")
        self.assertEqual(southern.aliases, {"202707S", "202707P", "202707SH", "SH072027"})
        self.assertEqual(southern.code, "202707SH")

    def test_digital_typhoon(self):
        for token in ("2630", "t2630", "T2630", "202630"):
            with patch.object(hsd, "read_feed", return_value=HTML) as fetch:
                result = hsd.replay_track(token)
            fetch.assert_called_once_with("https://agora.ex.nii.ac.jp/digital-typhoon/summary/wnp/l/202630.html.en")
            self.assertEqual(result["storm"], "2630-Champi")
            self.assertEqual(result["source"], "jma")
            first, last = result["points"]
            self.assertEqual(first, hsd.track_point(BASE, 20.5, 140, 45, storm_class=3))
            self.assertEqual(last["storm_class"], 6)
            self.assertIsNone(last["wind_kt"])
            self.assertEqual(dt.replay_points(result), [first])
            self.assertEqual(dt.replay_points(result, end=last["utc"]), [first, last])

    def test_combined_utc_without_wind(self):
        html = """<table><tr><th>UTC</th><th>Latitude</th><th>Longitude</th>
        <th>Pressure</th><th>Class</th></tr><tr><td>2026-10-02 00:00</td>
        <td>15</td><td>140</td><td>980</td><td>6</td></tr></table>"""
        data = hsd.parse_digital_typhoon(html, "2630")
        self.assertEqual(data["storm"], "2630")
        self.assertEqual(data["points"], [point(0, None, "", storm_class=6)])

    def test_jtwc(self):
        year = str(datetime.now(timezone.utc).year)
        for token, filename, code in [
                ("202629W", "bwp292026", "202629W"), ("2629w", "bwp292026", "202629W"),
                ("WP292026", "bwp292026", "202629W"), ("29W", "bwp29"+year, year+"29W"),
                ("202704P", "bsh042027", "202704P"), ("SH072027", "bsh072027", "202707SH"),
                ("2707S", "bsh072027", "202707S"), ("2707B", "bio072027", "202707B"),
                ("2707A", "bio072027", "202707A"), ("2707C", "bcp072027", "202707C"),
                ("2707E", "bep072027", "202707E")]:
            with patch.object(hsd, "urlopen", return_value=BytesIO(deck("XAVIER").encode())) as fetch:
                result = hsd.replay_track(token)
            expected = (hsd.NHC+f"btk/{filename}.dat" if filename.startswith(("bcp", "bep"))
                        else f"https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/{filename[-4:]}/{filename}.dat")
            self.assertEqual(fetch.call_args.args[0], expected)
            self.assertEqual(result["storm"], code+"-Xavier")
            self.assertEqual(result["source"], "nhc" if filename.startswith(("bcp", "bep")) else "jtwc")

    def test_bdeck_wind_radii_and_name(self):
        for name in ("INVEST", "NONAME", "UNNAMED", "29"):
            self.assertEqual(hsd.parse_bdeck(deck(name), "202629W")["storm"], "202629W")
        result = hsd.parse_bdeck("\n".join(deck(radius=r) for r in (34, 50, 64)), "202629W")
        self.assertEqual(result["storm"], "202629W-Champi")
        self.assertEqual(result["points"], [hsd.track_point(BASE, -12.5, -179.5, 55, "TS")])

    def test_fallback(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("other.dat", "unrelated")
            archive.writestr("wpdb/BWP292026.DAT", deck())
        data.seek(0)
        with patch.object(hsd, "urlopen", side_effect=[OSError(), BytesIO(b"<html>"), data]) as fetch:
            self.assertEqual(hsd.replay_track("2629W")["storm"], "202629W-Champi")
        self.assertEqual([call.args[0] for call in fetch.call_args_list], [
            "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/2026/bwp292026.dat",
            "https://www.ssd.noaa.gov/PS/TROP/DATA/ATCF/JTWC/bwp292026.dat",
            "https://www.metoc.navy.mil/jtwc/products/best-tracks/2026/2026s-bwp/bwp2026.zip"])

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "路径 1.txt"
            path.write_text(deck(), encoding="utf-8")
            self.assertEqual(hsd.replay_track(str(path))["source"], "jtwc")
            path.write_text("66666 2630 2 0029 2630 0 6 CHAMPI 20261002\n"
                            "26100200 002 3 150 1400  990     045\n"
                            "26100206 002 6 160 1420  994     000", encoding="utf-8")
            result = hsd.replay_track(str(path))
            self.assertEqual(result["storm"], "2630-Champi")
            self.assertEqual(dt.replay_points(result), [point(0, 45, "", storm_class=3)])
            path.write_text("# comment\nutc,lat,lon,wind\n2026-10-02T06:00Z 15 140\n"
                            "2026-10-02T00:00Z,15,140,45", encoding="utf-8")
            result = hsd.replay_track(str(path))
            rules.validate_seed(result["storm"], False, None)
            self.assertEqual(result["points"], [point(0, 45, ""), point(6, None, "")])


class Selection(unittest.TestCase):
    def test_cutoffs(self):
        old = hsd.track_point(rules.instant("2015-07-06T18:00Z"), 15, 140, 35)
        outside = hsd.track_point(BASE-rules.HOUR*6, 15, 0, 35)
        weak = point(0, 15, "DB")
        for status in ("EX", "ET", "PT", "LO", "MD", "DS"):
            stop = point(18, status=status)
            data = track(old, outside, weak, point(6, 20, "DB"), point(12), stop)
            self.assertEqual(dt.replay_points(data), [point(6, 20, "DB"), point(12)])
            self.assertEqual(dt.replay_points(data, start=weak["utc"], end=stop["utc"]), data["points"][2:])
            self.assertEqual(dt.replay_points(data, start=point(24)["utc"]), [])
            data["points"].extend([point(24), point(30, status=status)])
            self.assertEqual(dt.replay_points(data), data["points"][3:-1])
        self.assertEqual(dt.replay_points(track(weak, point(6, 15))), [point(6, 15)])

    def test_early_and_interior_transitions(self):
        early = [point(i*6, 15, s) for i, s in enumerate(("LO", "MD", "EX", "ET", "PT", "WV", "DB", ""))]
        self.assertEqual(dt.replay_points(track(*early)), [])
        self.assertEqual(dt.replay_points(track(*early, point(48))), [point(48)])
        points = [point(i*6, status="", storm_class=c) for i, c in enumerate((6, 2, 6, 5, 6))]
        self.assertEqual(dt.replay_points(track(*points, source="jma")), points[1:-1])
        local = point(0, None, "")
        self.assertEqual(dt.replay_points(track(local, source="local")), [local])

    def test_coarse_grid_keeps_only_original_fixes(self):
        data = track(*(point(i) for i in (3, 6, 9, 12, 18, 24)))
        self.assertEqual(dt.replay_points(data, 6), [point(i) for i in (6, 12, 18, 24)])
        self.assertEqual(dt.replay_points(data, 12), [point(12), point(24)])
        self.assertEqual(dt.replay_points(data, 7), [point(3), point(12), point(24)])
        self.assertEqual(dt.replay_points(track(point(1), point(4), point(7))), [point(1), point(7)])

    def test_dense_grid_and_centers(self):
        first = point(0, 25)
        last = hsd.track_point(BASE + 6*rules.HOUR, 30, 165, 45, "TS")
        for step in (1, 1.5, 2, 3):
            with self.subTest(step=step):
                result = dt.replay_points(track(first, last), step)
                self.assertEqual([rules.instant(p["utc"]) for p in result],
                                 [BASE + i*step*rules.HOUR for i in range(int(6/step) + 1)])
                self.assertIs(result[0], first)
                self.assertIs(result[-1], last)
                for i, p in enumerate(result[1:-1], 1):
                    lat, lon = dt.interpolate_center([15, 140], [30, 165], i*step/6)
                    self.assertAlmostEqual(p["lat"], lat)
                    self.assertAlmostEqual(p["lon"], lon)
                    self.assertIsNone(p["wind_kt"])
                    self.assertNotIn("track_wind_kt", p)

    def test_dense_grid_clips_after_interpolation(self):
        data = track(point(0, status="LO"), point(1), point(7), point(13), point(19, status="EX"))
        self.assertEqual([p["utc"] for p in dt.replay_points(data, 3)],
                         [point(h)["utc"] for h in (3, 6, 9, 12)])
        for start, end, hours in [(2, 14, (3, 6, 9, 12)), (0, 12, (3, 6, 9, 12)), (2, 5, (3,))]:
            result = dt.replay_points(data, 3, point(start)["utc"], point(end)["utc"])
            self.assertEqual([p["utc"] for p in result], [point(h)["utc"] for h in hours])
        self.assertEqual(dt.replay_points(track(point(.5), point(1.5), point(3)), 1.5),
                         [point(1.5), point(3)])

    def test_fractional_steps_across_midnight(self):
        first = hsd.track_point(BASE + timedelta(hours=23, minutes=3), 15, 140, 25, "TD")
        data = track(first, point(26))
        for minutes, offsets in [(10, range(-50, 121, 10)), (40, (-40, 0, 40, 80, 120)),
                                 (70, (-50, 20, 90))]:
            result = dt.replay_points(data, minutes/60)
            self.assertEqual([rules.instant(p["utc"]) for p in result],
                             [BASE + timedelta(days=1, minutes=m) for m in offsets])
        for step in (.01, .25):
            with self.assertRaisesRegex(ValueError, "10 分钟"):
                dt.replay_points(data, step)

    def test_decimal_tick_and_off_disk_anchor(self):
        data = track(point(0), point(6))
        for step, count in ((1/6, 37), (.1667, 37), (.3333, 19)):
            result = dt.replay_points(data, step)
            self.assertEqual(len(result), count)
            self.assertEqual(result[-1], point(6))
        data = track(point(0), dict(point(6), lon=150))
        with patch.object(hsd, "on_disk", side_effect=lambda lat, lon: lon < 148):
            result = dt.replay_points(data, 3, point(1)["utc"], point(5)["utc"])
        self.assertEqual([p["utc"] for p in result], [point(3)["utc"]])

    def test_dense_does_not_bridge_extratropical_segment(self):
        data = track(point(0), point(6, status="EX"), point(12), point(18))
        result = dt.replay_points(data, 3)
        self.assertEqual([p["utc"] for p in result], [point(h)["utc"] for h in (0, 12, 15, 18)])

    def test_dense_short_arc_across_dateline(self):
        data = track(dict(point(0), lon=179), dict(point(6), lon=-179))
        first, mid, last = dt.replay_points(data, 3)
        self.assertAlmostEqual(abs(mid["lon"]), 180)
        self.assertGreater(mid["lat"], 15)
        self.assertEqual([first, last], data["points"])

    def test_dense_gap_and_visibility(self):
        data = track(point(0), point(24), point(51), point(54))
        result = dt.replay_points(data, 3)
        self.assertEqual([p["utc"] for p in result],
                         [point(h)["utc"] for h in (*range(0, 25, 3), 51, 54)])
        data = track(point(0), dict(point(6), lon=150))
        with patch.object(hsd, "on_disk", side_effect=lambda lat, lon: not 144 < lon < 146):
            self.assertEqual(dt.replay_points(data, 3), data["points"])


class Replay(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(rules, "RECORDS", self.folder))
        self.enterContext(patch.object(dt, "PLOTS", self.folder / "出图"))
        self.fetch = self.enterContext(patch.object(hsd, "replay_track"))
        self.measure = self.enterContext(patch.object(dt, "measure", side_effect=self.frame))
        self.render = self.enterContext(patch.object(plot, "render"))
        self.preview = self.enterContext(patch.object(dt, "open_preview"))
        self.eye = None

    def frame(self, args, parser):
        report = dict(utc=args.utc, center=args.center, center_source="initial_guess",
                      pattern="curved", CF=3., png=args.utc+".png")
        if self.eye is not None:
            report.update(pattern="eye", CF=5., cold_start_ok=self.eye)
        return report, None

    def execute(self, data, *options):
        self.fetch.return_value = data
        out, err = StringIO(), StringIO()
        with (patch.object(sys, "argv", ["dt", *options]), redirect_stdout(out), redirect_stderr(err)):
            dt.main()
        self.logs = err.getvalue()
        return json.loads(out.getvalue(), parse_constant=self.fail)

    def test_archived_timeline_and_offline_redraw(self):
        data = track(point(0, 55), point(6, 50))
        path = dt.PLOTS / "ReplayTest/ReplayTest_强度曲线.png"
        first = self.execute(track(point(0, 55)), "--replay", "2630")
        self.assertNotIn("timeline_png", first)
        self.assertFalse(path.exists())
        summary = self.execute(data, "--replay", "2630", "--preview")
        self.assertEqual(summary["skipped_frames"], 1)
        self.assertEqual(summary["timeline_png"], str(path))
        self.preview.assert_called_once_with(summary["last_frame"]["png"])
        original = path.read_bytes()
        self.assertTrue(original.startswith(b"\x89PNG"))
        records = [self.folder / name for name in ("ReplayTest.json", "ReplayTest_报文.md")]
        before = [p.read_bytes() for p in records]
        path.unlink()
        self.assertEqual(self.execute(data, "--replay", "2630")["timeline_png"], str(path))
        self.assertEqual(path.read_bytes(), original)
        path.unlink()
        self.fetch.reset_mock()
        self.assertEqual(self.execute(None, "--timeline", "ReplayTest"), dict(timeline_png=str(path)))
        self.fetch.assert_not_called()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual([p.read_bytes() for p in records], before)

    def test_seeding(self):
        for i, (source, wind, eye, expected) in enumerate([
                ("jma", 50, None, 3.), ("jtwc", 55, None, 3.5), ("local", 35, None, 2.5),
                ("jtwc", 30, None, None), ("local", None, None, None),
                ("jtwc", 55, True, 5.), ("jtwc", 55, False, 3.5)]):
            self.eye = eye
            self.execute(track(point(0, wind), source=source), "--replay", "2630", "--storm", str(i))
            rows = rules.load_history(str(i))[1]
            self.assertEqual([r["FT"] for r in rows if r.get("seeded")], [expected]*4 if expected else [])
        self.preview.assert_not_called()

    def test_seed_before_measurement_and_eye_reset(self):
        self.eye = True

        def inspect(args, parser):
            self.assertEqual(args.seed, [3.5])
            self.assertEqual(center_fix.prior_ft(args, BASE, []), 3.5)
            return self.frame(args, parser)

        self.measure.side_effect = inspect
        with patch.object(dt, "finish_frame", wraps=dt.finish_frame) as finish:
            self.execute(track(point(0, 55)), "--replay", "2630")
            self.assertIsNone(finish.call_args.args[0].seed)

    def test_manual_controls(self):
        data = track(point(0, 55), point(6, 55))
        self.execute(data, "--replay", "2630", "--seed", "4")
        self.assertEqual(rules.load_history("ReplayTest")[1][0]["FT"], 4.)
        result = self.execute(data, "--replay", "2630", "--init")
        self.assertEqual(result["processed_frames"], 2)
        first, second = rules.load_history("ReplayTest")[1]
        self.assertTrue(first["inputs"]["init"])
        self.assertFalse(second["inputs"]["init"])

    def test_jma_wind_comparison_survives_replay(self):
        data = track(point(0, 0, storm_class=2), point(6, 40, storm_class=3),
                     point(12, 35, storm_class=3), point(18, None, storm_class=3), source="jma")
        self.execute(data, "--replay", "2630")
        rows = rules.load_history("ReplayTest")[1]
        for row in (rows[0], rows[3]):
            self.assertNotIn("track_wind_kt", row["inputs"])
            self.assertNotIn("track_source", row["inputs"])
        for row, wind in zip(rows[1:3], (40, 35)):
            self.assertEqual(row["inputs"]["track_wind_kt"], wind)
            self.assertEqual(row["inputs"]["track_source"], "jma")

        archive = self.folder / "ReplayTest_报文.md"
        text = archive.read_text(encoding="utf-8")
        self.assertEqual(text.splitlines()[2:10], [
            "| UTC | 中心 | 云型 | FT | CI | Koba (hPa) | 德法 (10m kt) | 路径 (10m kt) | 偏差 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            "| 2026-10-02 00:00Z | 15.00N 140.00E | curved | 1.5 | 1.5 | 1002 | 29 | — | — |",
            "| 2026-10-02 06:00Z | 15.00N 140.00E | curved | 2.0 | 2.0 | 998 | 36 | 40 | -4 |",
            "| 2026-10-02 12:00Z | 15.00N 140.00E | curved | 2.5 | 2.5 | 993 | 43 | 35 | +8 |",
            "| 2026-10-02 18:00Z | 15.00N 140.00E | curved | 3.0 | 3.0 | 987 | 50 | — | — |",
            "",
            "对照汇总（2 帧，10m kt）：平均偏差 Bias +2.0 kt，平均绝对误差 MAE 6.0 kt，峰值 德法 43 vs 路径 40 kt",
        ])
        rules.record("ReplayTest", rows[0]["inputs"])
        self.assertEqual(archive.read_text(encoding="utf-8"), text)

    def test_one_minute_wind_comparison(self):
        for source in ("jtwc", "local"):
            with self.subTest(source=source):
                data = track(point(0, 45), point(6, 40.5), point(12, 51), source=source)
                self.execute(data, "--replay", "2630", "--storm", source)
                rows = [r for r in rules.load_history(source)[1] if not r.get("seeded")]
                self.assertEqual([r["inputs"]["track_source"] for r in rows], [source]*3)
                archive = self.folder / f"{source}_报文.md"
                text = archive.read_text(encoding="utf-8")
                lines = text.splitlines()
                self.assertTrue(lines[2].endswith("| 德法 (1m kt) | 路径 (1m kt) | 偏差 |"))
                self.assertTrue(lines[4].endswith("| 45 | 45 | +0 |"))
                self.assertTrue(lines[5].endswith("| 45 | 40.5 | +4.5 |"))
                self.assertTrue(lines[6].endswith("| 45 | 51 | -6 |"))
                self.assertEqual(lines[8], "对照汇总（3 帧，1m kt）：平均偏差 Bias -0.5 kt，"
                                 "平均绝对误差 MAE 3.5 kt，峰值 德法 45 vs 路径 51 kt")
                rules.record(source, rows[0]["inputs"])
                self.assertEqual(archive.read_text(encoding="utf-8"), text)

    def test_dense_archive_pairs_only_original_winds(self):
        data = track(point(0, 25), point(6, 40), point(12, 45))
        self.execute(data, "--replay", "2630", "--step", "2")
        rows = rules.load_history("ReplayTest")[1]
        self.assertEqual([r["utc"] for r in rows], [point(h)["utc"] for h in range(0, 13, 2)])
        for row, fix in zip(rows[::3], data["points"]):
            self.assertEqual(row["inputs"]["track_wind_kt"], fix["wind_kt"])
            self.assertEqual(row["inputs"]["track_source"], "jtwc")
        for row in (rows[1], rows[2], rows[4], rows[5]):
            self.assertNotIn("track_wind_kt", row["inputs"])
            self.assertNotIn("track_source", row["inputs"])
        text = (self.folder / "ReplayTest_报文.md").read_text(encoding="utf-8")
        self.assertIn("对照汇总（3 帧，1m kt）", text)

    def test_dense_seed_never_enters_comparison(self):
        data = track(point(0, 45), point(6, 65))
        result = self.execute(data, "--replay", "2630", "--step", "0.1667",
                              "--start", point(3)["utc"], "--end", point(3.5)["utc"])
        self.assertEqual(result["processed_frames"], 4)
        rows = rules.load_history("ReplayTest")[1]
        self.assertEqual([r["FT"] for r in rows if r.get("seeded")], [3.5]*4)
        self.assertEqual([c.args[0].seed for c in self.measure.call_args_list], [[3.5], None, None, None])
        for row in rows[4:]:
            self.assertTrue({"track_wind_kt", "seed_wind_kt", "track_source"}.isdisjoint(row["inputs"]))
        self.assertNotIn("对照汇总", (self.folder / "ReplayTest_报文.md").read_text(encoding="utf-8"))

    def test_dense_resume_skips_only_within_half_step(self):
        self.execute(track(point(0), point(1.5), point(3)), "--replay", "2630", "--step", "1.5")
        self.measure.reset_mock()
        data = track(point(0), point(3))
        result = self.execute(data, "--replay", "2630", "--step", "1")
        self.assertEqual((result["skipped_frames"], result["processed_frames"]), (2, 2))
        self.assertEqual([call.args[0].utc for call in self.measure.call_args_list],
                         [point(1)["utc"], point(2)["utc"]])
        result = self.execute(data, "--replay", "2630", "--step", "1")
        self.assertEqual((result["skipped_frames"], result["processed_frames"]), (4, 0))

    def test_init_replaces_archive_at_first_success_then_resumes(self):
        path = self.folder / "ReplayTest.json"
        old = [dict(utc=point(hour)["utc"], FT=3.) for hour in (-8760, 0, 6, 12, 8760)]
        path.write_text(json.dumps(old), encoding="utf-8")
        seen = []

        def inspect(args, parser):
            seen.append([r["utc"] for r in center_fix.fix_history(args)])
            if rules.instant(args.utc) == BASE:
                raise OSError("missing")
            return self.frame(args, parser)

        self.measure.side_effect = inspect
        data = track(point(0), point(6), point(12))
        result = self.execute(data, "--replay", "2630", "--init")
        self.assertEqual((result["failed_frames"], result["processed_frames"]), (1, 2))
        self.assertEqual(seen, [[], [], [point(6)["utc"]]])
        saved = rules.load_history("ReplayTest")[1]
        self.assertEqual([r["utc"] for r in saved], [point(6)["utc"], point(12)["utc"]])
        self.assertEqual([r["inputs"]["init"] for r in saved], [True, False])
        timeline = (self.folder / "ReplayTest_报文.md").read_text(encoding="utf-8")
        self.assertEqual(timeline.count("SATFIX ReplayTest"), 2)
        result = self.execute(track(point(6), point(12), point(18)), "--replay", "2630")
        self.assertEqual((result["skipped_frames"], result["processed_frames"]), (2, 1))
        self.assertEqual(rules.load_history("ReplayTest")[1][:2], saved)

    def test_init_preserves_archive_without_a_committed_frame(self):
        path = self.folder / "ReplayTest.json"
        old = json.dumps([dict(utc=point(-6)["utc"], FT=3.)])
        path.write_text(old, encoding="utf-8")
        self.execute(track(point(0)), "--replay", "2630", "--init", "--dry-run")
        self.assertEqual(path.read_text(encoding="utf-8"), old)
        self.measure.side_effect = OSError("missing")
        result = self.execute(track(point(0)), "--replay", "2630", "--init")
        self.assertEqual(result["processed_frames"], 0)
        self.assertEqual(path.read_text(encoding="utf-8"), old)

    def test_dry_run(self):
        data = track(point(0, 55), point(6, 55))
        with patch.object(rules, "analyze", wraps=rules.analyze) as analyze:
            result = self.execute(data, "--replay", "2630", "--dry-run")
        self.assertNotIn("timeline_png", result)
        self.assertEqual(len(analyze.call_args.args[0]), 5)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_resume(self):
        records = [dict(utc=point(1.5)["utc"], FT=2.), dict(utc=point(6)["utc"], FT=2., seeded=True)]
        path = self.folder / "old.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        result = self.execute(track(point(0), point(6), point(12)), "--replay", "2630", "--history-file", str(path))
        self.assertNotIn("timeline_png", result)
        self.assertFalse(dt.PLOTS.exists())
        self.assertEqual(result["skipped_frames"], 1)
        self.assertIn("[1/3] 跳过已完成", self.logs)
        self.assertEqual(result["processed_frames"], 2)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), records)
        self.assertFalse((self.folder / "ReplayTest.json").exists())

    def test_missing_and_preview(self):
        times = []
        def measure(args, parser):
            times.append(rules.instant(args.utc))
            if len(times) <= 7:
                raise HTTPError("", 403 if len(times)%2 else 404, "", {}, None)
            return self.frame(args, parser)
        self.measure.side_effect = measure
        self.preview.side_effect = lambda *a, **kw: self.assertEqual(self.render.call_count, 2)
        data = track(point(0), point(6), point(12))
        result = self.execute(data, "--replay", "2630", "--preview")
        self.assertEqual([(time-BASE).total_seconds()/60 for time in times],
                         [0, -10, 10, -20, 20, 360, 350, 370, 720])
        self.assertEqual(result["total_frames"], 3)
        self.assertEqual(result["processed_frames"], 2)
        self.assertEqual(result["failed_frames"], 1)
        self.assertIn("警告", self.logs)
        self.assertEqual(result["last_frame"]["utc"], point(12)["utc"])
        self.preview.assert_called_once_with(point(12)["utc"]+".png")
        self.preview.reset_mock()
        result = self.execute(track(point(6), point(12)), "--replay", "2630", "--preview")
        self.assertEqual(result["skipped_frames"], 2)
        self.preview.assert_not_called()

    def test_single_frame_preview(self):
        self.measure.side_effect = None
        self.measure.return_value = ({"png": "单帧.png"}, None)
        with patch.object(dt, "finish_frame"):
            self.execute(None, "--center", "12", "135", "--preview")
        self.preview.assert_called_once_with("单帧.png")

    def test_dragged_files_and_track(self):
        paths = [str(self.folder / name) for name in ("第一 段.DAT", "第二 段.DAT.bz2")]
        entry = " ".join(f'"{path}"' for path in paths)
        with patch("builtins.input", side_effect=["12 135", ""]):
            self.assertEqual(dt.interactive_args(entry)[:3], ["--local", *paths])
        path = str(self.folder / "台风 路径.txt")
        self.fetch.return_value = track(point(0))
        with patch("builtins.input", side_effect=[f'"{path}"', "", ""]), redirect_stdout(StringIO()):
            self.assertEqual(dt.interactive_args("3")[:2], ["--replay", path])
        self.fetch.assert_called_once_with(path)

    def test_menu(self):
        data = track(point(0), point(6), point(12))
        with patch("builtins.input", side_effect=["2630", "", "--step 12 --no-auto-fix"]):
            result = self.execute(data, "--interactive", "3")
        self.fetch.assert_called_once_with("2630")
        self.assertIn("共 3 帧", self.logs)
        self.assertFalse(self.measure.call_args.args[0].auto_fix)
        self.assertEqual(result["processed_frames"], 2)
        with patch("builtins.input", side_effect=["2630", "", ""]), redirect_stdout(StringIO()):
            self.assertNotIn("--auto-fix", dt.interactive_args("3"))

    def test_fix_overrides(self):
        data = track(point(0))
        self.execute(data, "--replay", "2630", "--dry-run")
        self.assertFalse(self.measure.call_args.args[0].auto_fix)
        for option, enabled in [("", True), ("--no-auto-fix", False), ("--mw-fix", False)]:
            with patch("builtins.input", side_effect=["2630", "", "--dry-run " + option]):
                self.execute(data, "--interactive", "3", "--auto-fix")
            args = self.measure.call_args.args[0]
            self.assertEqual(args.auto_fix, enabled)
            self.assertEqual(args.mw_fix, option == "--mw-fix")

    def test_invalid(self):
        for flags in (["--local", "test.dat"], ["--catchup"], ["--step", "nan"],
                      ["--step", "inf"], ["--step", "0"], ["--step", "-2"]):
            with self.assertRaises(SystemExit):
                self.execute(track(point(0)), "--replay", "2630", *flags)
        self.fetch.assert_not_called()
