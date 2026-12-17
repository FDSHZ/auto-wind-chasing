from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_rules as r
import dvorak_dt as dt
import dvorak_plot as plot
import hsd_inputs as h

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(hours):
    return (BASE + hours*r.HOUR).isoformat()


def rows(*pairs):
    return [dict(utc=at(t), FT=f) for t, f in pairs]


class Bulletin(unittest.TestCase):
    def test_eye_breakdown(self):
        frame = dict(utc=at(0), center=[15, 140], pattern="eye", major_nmi=21.7, minor_nmi=16.9,
                     E_level="B", widths_nmi={"B": 39.}, E=5.5, ring="CMG", eye_level="OW",
                     eye_c=-16.3, EA=.5, raw_EA=.5, CF=6.)

        def pattern_line(**changes):
            inputs = dt.frame_inputs(dict(frame, **changes))
            row = r.record("测试", inputs, directory=directory, dry_run=True)
            return row["bulletin"].splitlines()[2]

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            self.assertEqual(pattern_line(),
                             "PATTERN: eye 眼径 21.7 × 16.9 nmi (E: B 39.0 nmi = 5.5, "
                             "EA: CMG/OW -16.3°C = +0.5) → CF 6.0 / BF 0.0 / DT 6.0")
            self.assertEqual(pattern_line(major_nmi=70.5, minor_nmi=62.2, E_level="CMG",
                                          widths_nmi={"CMG": 41.8}, E=6.5, eye_level="WMG",
                                          eye_c=22.3, EA=0., raw_EA=1., CF=6.5),
                             "PATTERN: eye 眼径 70.5 × 62.2 nmi (E: CMG 41.8 nmi = 6.5, "
                             "EA: CMG/WMG +22.3°C = +0.0 [查表+1.0]) → CF 6.5 / BF 0.0 / DT 6.5")
            self.assertIn("= -0.5 [查表+0.0])", pattern_line(EA=-.5, raw_EA=0., CF=5.))
            self.assertIn("= +0.5) →", pattern_line(raw_EA=None))
            for missing in (dict(widths_nmi={}), dict(E=None), dict(eye_c=None), dict(EA=None)):
                self.assertEqual(pattern_line(**missing),
                                 "PATTERN: eye 眼径 21.7 × 16.9 nmi → CF 6.0 / BF 0.0 / DT 6.0")

    def test_pressure_grades(self):
        pressures = [1005, 1002, 998, 993, 987, 981, 973, 965, 956, 947, 937, 926, 914, 901, 888]
        self.assertEqual(r.KOBA_MSLP, pressures)
        for i, pressure in enumerate(pressures):
            ci = 1+i/2
            row = r.analyze([], dict(utc=at(0), CF=ci, pattern="eye"))
            self.assertEqual((row["CI"], row["mslp_koba_hpa"]), (ci, pressure))

    def test_single_cli(self):
        frame = dict(utc=at(0), center=[-12, -130], pattern="shear", CF=None, png="test.png")
        argv = ["dt", "--center", "-12", "-130", "--print-bulletin"]
        with (patch.object(sys, "argv", argv), patch.object(dt, "measure", return_value=(frame, None)),
              patch.object(plot, "render"), patch.object(sys, "stdout", StringIO()) as out,
              patch.object(sys, "stderr", StringIO()) as err):
            dt.main()
        message = json.loads(out.getvalue())["bulletin"]
        self.assertEqual(err.getvalue(), message+"\n")
        self.assertEqual(message.splitlines()[0],
                         "SATFIX SINGLE 2026-01-01 00:00Z  12.00S 130.00W  RAW-DT N/A (shear)")
        self.assertIn("单帧无历史规则", message)
        self.assertIn("RAW-DT 2.5", r.format_bulletin(dict(frame, CF=2.5)))

    def test_measured_change(self):
        frame = dict(utc=at(24), storm="X", center=[12, 130], input_center=[12, 129],
                     center_source="mw_archer", mw_fix=dict(used=True, dt_hours=1, confidence="high"),
                     FT=4., CI=4., pattern="curved_band", wraps=.9, CF=4., BF=0., DT=4.)
        for history, code in [([], "INIT"), (rows((12, 3)), "D+1.0/12HRS"),
                              (rows((0, 4.5), (12, 4)), "W-0.5/24HRS"),
                              (rows((0, 4)), "S+0.0/24HRS")]:
            lines = r.format_bulletin(frame, history).splitlines()
            self.assertEqual(lines[0], "SATFIX X 2026-01-02 00:00Z  12.00N 130.00E  T4.0/4.0/"+code)
            self.assertEqual([line.split()[0] for line in lines[1:]],
                             ["FIX:", "PATTERN:", "RULES:", "INTENSITY:"])
            self.assertIn("+1.00 h  confidence high", lines[1])
            self.assertIn("0.90 圈", lines[2])
            self.assertIn("1-min 65 kt  JMA 10-min 64 kt  Koba MSLP 973 hPa", lines[4])

    def test_archive_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            archive = directory / "测试_报文.md"

            def insert(hour, cf, init=False, **opts):
                data = dict(utc=at(hour), center=[12, 130], pattern="shear", CF=cf, init=init)
                return r.record("测试", data, directory=directory, **opts)

            insert(0, 2, dry_run=True)
            self.assertFalse(archive.exists())
            first = insert(0, 2, seed=[2])
            self.assertIn("/INIT", first["bulletin"])
            self.assertNotIn("bulletin", first["inputs"])
            insert(24, 3)
            insert(12, 2.5)
            before = archive.read_bytes()
            text = before.decode("utf-8")
            self.assertEqual(text.splitlines()[2:4], [
                "| UTC | 中心 | 云型 | FT | CI | Koba (hPa) |",
                "|---|---|---|---:|---:|---:|",
            ])
            self.assertNotIn("对照汇总", text)
            self.assertEqual(text.count("SATFIX 测试"), 3)
            self.assertNotIn("2025-", text)
            self.assertLess(text.index("12:00Z"), text.index("2026-01-02"))
            self.assertIn("D+0.5/12HRS", text)
            self.assertIn("D+1.0/24HRS", text)
            insert(12, 2.5)
            self.assertEqual(archive.read_bytes(), before)
            insert(24, 2, history_file=directory / "测试.json")
            self.assertEqual(archive.read_bytes(), before)
            insert(12, 2, init=True)
            self.assertEqual(archive.read_text(encoding="utf-8").count("/INIT"), 2)

    def test_timeline_ignores_seed_and_invalid_winds(self):
        inputs = dt.frame_inputs(dict(utc=at(0), center=[12, 130], pattern="shear", CF=1.5))
        self.assertNotIn("track_source", inputs)
        self.assertNotIn("track_wind_kt", inputs)
        row = r.analyze([], inputs)
        row["bulletin"] = "SATFIX 测试"
        seed = dict(seeded=True, inputs=dict(track_source="jma", track_wind_kt=50))
        expected = ("# 测试 追踪记录\n\n| UTC | 中心 | 云型 | FT | CI | Koba (hPa) |\n"
                    "|---|---|---|---:|---:|---:|\n"
                    "| 2026-01-01 00:00Z | 12.00N 130.00E | shear | 1.5 | 1.5 | 1002 |\n"
                    "\n## 2026-01-01 00:00Z\n\n```text\nSATFIX 测试\n```\n")
        self.assertEqual(r._timeline("测试", [row]), expected)
        for wind in (None, 0, -1):
            invalid = dict(inputs, track_source="jma", track_wind_kt=wind)
            self.assertEqual(r._timeline("测试", [seed, dict(row, inputs=invalid)]), expected)

    def test_timeline_keeps_averaging_periods_separate(self):
        frames = []
        for hour, source in [(0, "jma"), (6, "jtwc")]:
            row = r.analyze([], dict(utc=at(hour), CF=1.5, track_source=source, track_wind_kt=27))
            frames.append(dict(row, bulletin="SATFIX 测试"))
        text = r._timeline("测试", frames)
        self.assertIn("| 29 (10m) | 27 | +2 |", text)
        self.assertIn("| 25 (1m) | 27 | -2 |", text)
        self.assertIn("对照汇总（1 帧，10m kt）：平均偏差 Bias +2.0 kt", text)
        self.assertIn("对照汇总（1 帧，1m kt）：平均偏差 Bias -2.0 kt", text)


class Rules(unittest.TestCase):
    def test_unanchored_drop(self):
        history = rows((0, 5.), (12, 4.5))
        history[0]["structure"] = dict(raw_dt=5., mg_frac=.95, core_p10_c=-80.)
        data = dict(utc=at(24), pattern="shear", CF=3.5, center_source="initial_guess",
                    structure=dict(raw_dt=3.5, mg_frac=.85, core_p10_c=-75.))
        result = r.analyze(history, data)
        self.assertEqual((result["trend"], result["dt_clear"], result["MET"], result["FT"]),
                         ("S", False, 5., 5.))
        self.assertIn("初选 MET", result["triggers"])
        self.assertEqual(result["inputs"]["structure"]["raw_dt"], 3.5)
        self.assertFalse(result["ccc"])
        self.assertIn("初选 PT", r.analyze(history, dict(data, pt=4.5))["triggers"])
        missing = r.analyze(history, dict(data, CF=None, structure=dict(data["structure"], raw_dt=None)))
        self.assertIn("无物理定心且深对流维持，DT 存疑回退", missing["triggers"])
        for overrides in (dict(manual_dt=4.), dict(unclear_dt=True), dict(ccc=True)):
            row = r.analyze(history, dict(data, **overrides))
            self.assertNotIn("无物理定心且深对流维持，DT 存疑回退", row["triggers"])
        for source in ("ascat_llcc", "mw_archer", "vis_cloud_motion", "ir_eye"):
            with self.subTest(source=source):
                row = r.analyze(history, dict(data, center_source=source))
                self.assertEqual((row["trend"], row["dt_clear"], row["FT"]), ("W", True, 3.5))
        for change in (dict(mg_frac=.849), dict(core_p10_c=-74.9), dict(core_p10_c=None)):
            with self.subTest(change=change):
                row = r.analyze(history, dict(data, structure=dict(data["structure"], **change)))
                self.assertEqual((row["trend"], row["dt_clear"], row["FT"]), ("W", True, 3.5))

    def test_unanchored_maturity_and_drop_thresholds(self):
        data = dict(utc=at(24), center_source="initial_guess", trend="S",
                    structure=dict(mg_frac=.9, core_p10_c=-80.))
        for old, recent, cf, clear in [(3.5, 3.5, 2.5, True), (3.5, 4., 2.5, False),
                                       (4., 3.5, 3., False), (4., 4., 3.5, True)]:
            with self.subTest(old=old, recent=recent, cf=cf):
                row = r.analyze(rows((0, old), (12, recent)), dict(data, CF=cf))
                self.assertEqual(row["dt_clear"], clear)

    def test_eye_history(self):
        now = BASE + 24*r.HOUR
        self.assertTrue(r.eye_allowed([dict(utc=at(18), FT=1, seeded=True)], now))
        self.assertFalse(r.eye_allowed(rows((0, 1.5), (18, 2), (24, 4)), now))
        self.assertTrue(r.eye_allowed(rows((0, 2), (18, 1.5)), now))
        self.assertTrue(r.eye_allowed(rows((12, 2.5), (18, 2)), now))

    def test_rate_over_met(self):
        for first, recent, trend, expected in [(3, 5, "W", 4), (5, 3, "D", 4)]:
            out = r.analyze(rows((0, first), (18, recent)),
                            dict(utc=at(24), trend=trend, manual_dt=7))
            self.assertEqual(out["FT"], expected)
            self.assertIn("规则 8 速率约束优先于 MET ±1.0", out["triggers"])

    def test_rebound_below_plateau(self):
        self.assertEqual(self.sequence([6, 5, 4.5, 5, 4], "1984"), [6, 6, 6, 6, 5])

    def test_bf(self):
        for met, expected in [(5.5, 5.5), (5, 5)]:
            out = r.analyze(rows((0, met)), dict(utc=at(24), CF=5., bf=.5, trend="S"))
            self.assertEqual(out["DT"], expected)
            self.assertEqual(out["BF"], expected-5)
        self.assertEqual(r.analyze(rows((0, 4)), dict(utc=at(24), CF=3.5, bf=1))["BF"], 0)

    def test_bf_cap(self):
        out = r.analyze(rows((0, 4.5)), dict(utc=at(24), CF=4., bf=1.))
        self.assertEqual((out["BF"], out["DT"], out["MET"]), (.5, 4.5, 4.5))
        self.assertIn("BF 截断至 CF + BF = MET", out["triggers"])

    def test_embc_history(self):
        data = dict(utc=at(24), pattern="embc", CF=4., bf=.5)
        for hist, pt, ft in [(rows((0, 4.5)), None, 4.5), (rows((0, 4.5), (12, 3)), 4., 4.)]:
            out = r.analyze(hist, dict(data, pt=pt))
            self.assertEqual((out["CF"], out["BF"], out["DT"], out["dt_clear"], out["FT"]),
                             (None, 0, None, False, ft))
            self.assertIn("EMBC 未启用：12h 前 FT 未达 3.5", out["triggers"])
            self.assertEqual(plot.storm_kind(out), "PT / MET")
        valid = r.analyze(rows((0, 4.5), (12, 3.5)), data)
        self.assertEqual((valid["CF"], valid["DT"], plot.storm_kind(valid)), (4., 4.5, "嵌入中心型"))
        manual = r.analyze([], dict(data, manual_dt=3.))
        self.assertEqual((manual["CF"], manual["DT"], plot.storm_kind(manual)), (4., 3., "人工 DT"))

    def test_storm_labels(self):
        out = r.analyze([], dict(utc=at(0), pattern="eye", CF=5.))
        self.assertEqual(plot.storm_kind(out), "眼型")
        self.assertEqual(out["utc"], "2026-01-01T00:00:00Z")
        self.assertEqual(plot.display_time(out["utc"]), "2026-01-01 00:00   UTC")
        self.assertEqual(plot.display_time("LOCAL"), "LOCAL")

    def test_intersection(self):
        hist = rows((0, 5), (18, 4.5))
        out = r.analyze(hist, dict(utc=at(24), manual_dt=6.5))
        self.assertEqual((out["MET"], out["FT"]), (5, 5.5))
        for hours, limit in [(6, 1), (12, 1.5), (18, 2)]:
            hist = rows((0, 5), (24-hours+1.5, 5-limit))
            self.assertEqual(r.analyze(hist, dict(utc=at(24), CF=6))["FT"], 5)

    def test_xavier(self):
        out = r.analyze(rows((0, 3.5)), dict(utc=at(24), trend="D", rate="rapid",
                                            manual_dt=6.5, allow_ri=True))
        self.assertEqual((out["MET"], out["FT"], out["CI"]), (5, 6.5, 6.5))
        for label in ["MET", "24h"]:
            self.assertIn("RI 突破 " + label, " ".join(out["triggers"]))
        weak = r.analyze(rows((0, 6), (12, 6.5), (18, 6)), dict(utc=at(24), trend="W", CF=5))
        self.assertEqual((weak["FT"], weak["CI"], weak["wind_1min_kt"]), (5, 6, 115))

    def sequence(self, values, rule):
        hist = []
        for i, ft in enumerate(values):
            ci = r.intensity(hist, BASE + 6*i*r.HOUR, ft, rule)
            hist.append(dict(utc=at(i*6), FT=ft, CI=ci))
        return [row["CI"] for row in hist]

    def test_beven_page92(self):
        rising = [1.5, 2, 2.5, 3, 3.5, 4, 4.5]
        self.assertEqual(self.sequence(rising, "beven"), rising)
        self.assertEqual(self.sequence([6, 5.5, 4.5, 4, 3.5, 3, 2], "beven"),
                         [6, 6, 5.5, 5, 4.5, 4, 3])
        self.assertEqual(self.sequence([6, 5, 4.5, 4.5, 4.5, 4, 3.5], "beven"),
                         [6, 6, 5.5, 5, 4.5, 4.5, 4.5])
        fourth = [5.5, 5, 4.5, 3.5, 4, 4.5, 5]
        self.assertEqual(self.sequence(fourth, "beven"), [5.5, 5.5, 5.5, 4.5, 4.5, 4.5, 5])
        self.assertEqual(self.sequence(fourth, "1984"), [5.5]*7)

    def test_extended_weakening(self):
        self.assertEqual(self.sequence([6, 5.5, 5, 4, 3.5], "1984"), [6, 6, 6, 6, 4.5])
        self.assertEqual(self.sequence([6, 5.5, 5.5, 5.5, 5.5], "1984")[-1], 6)

    def test_ccc(self):
        for initial, rate, expected in [(3.5, "normal", [3.5]*4), (2, "normal", [2.5]*4),
                                        (3., "rapid", [3.5, 4., 4., 4.])]:
            hist = rows((0, initial))
            hist[0].update(trend="D", rate=rate)
            for t in (6, 12, 18, 24):
                hist.append(r.analyze(hist, dict(utc=at(t), ccc=True, manual_dt=7)))
                self.assertEqual("CCC 沿前期趋势至 12h 后持平" in hist[-1]["triggers"], initial <= 3)
            self.assertEqual([item["FT"] for item in hist[1:]], expected)
            self.assertIsNone(hist[-1]["DT"])
            self.assertEqual(plot.storm_kind(hist[-1]), "CCC")
        self.assertEqual(r.analyze([dict(utc=at(0), FT=2, ccc=True)], dict(utc=at(6), ccc=True))["FT"], 1.)

    def test_first_day_and_reset(self):
        hist = []
        for t in range(0, 25, 6):
            hist.append(r.analyze(hist, dict(utc=at(t), CF=8 if t else 1)))
        self.assertEqual([row["FT"] for row in hist], [1, 1.5, 2, 2.5, 2.5])
        reset = r.analyze(hist, dict(utc=at(30), init=True, CF=8, allow_ri=True))
        self.assertEqual((reset["MET"], reset["FT"], reset["CI"]), (1, 1.5, 1.5))
        for bad in [0, 1.2, 8.5]:
            with self.assertRaises(ValueError):
                r.grade(bad)

    def test_rate_and_pt(self):
        for change, rate in [(1.5, "rapid"), (-.5, "slow"), (1., "normal")]:
            hist = rows((0, 4), (6, 4), (24, 4+change), (30, 4+change))
            out = r.analyze(hist, dict(utc=at(36), trend="W" if change < 0 else "D",
                                       manual_dt=2, unclear_dt=True, pt=4+change+.5))
            self.assertEqual((out["rate"], out["FT"]), (rate, 4+change+.5))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "风暴.json"

            def insert(t, cf, **opts):
                return r.record("风暴", dict(utc=at(t), CF=cf), directory=directory, **opts)

            insert(0, 1, dry_run=True)
            self.assertFalse(path.exists())
            insert(0, 1)
            insert(6, 3)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))[-1]["FT"], 1.5)
            insert(0, 1.5)
            before = path.read_bytes()
            self.assertEqual([x["FT"] for x in json.loads(before)], [1.5, 2])
            insert(0, 1, dry_run=True)
            insert(12, 3, history_file=path)
            self.assertEqual(before, path.read_bytes())

    def test_readonly_ft_and_ci_independence(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "fixture.json"
            hist = rows((0, 5.5), (6, 5), (12, 4.5), (18, 3.5), (30, 7))
            raw = json.dumps(hist)
            file.write_text(raw, encoding="utf-8")
            out = r.record("demo", dict(utc=at(24), manual_dt=4, ci_rule="1984",
                                        trend="W", pt=5), history_file=file)
            self.assertEqual((out["FT"], out["CI"]), (4, 5.5))
            self.assertEqual(file.read_text(encoding="utf-8"), raw)

    def test_missing_dt_and_empty_intersection(self):
        hist = rows((0, 4), (18, 4))
        self.assertEqual(r.analyze(hist, dict(utc=at(24), pt=4.5))["FT"], 4.5)
        self.assertEqual(r.analyze(hist, dict(utc=at(24), CF=5, unclear_dt=True))["FT"], 4)
        with self.assertRaisesRegex(ValueError, "交集为空"):
            r.analyze(rows((0, 2), (18, 7)), dict(utc=at(24), manual_dt=5))


class FlexibleWindows(unittest.TestCase):
    def test_interpolation_and_rate(self):
        for gap in (9, 15):
            hist = rows((0, 4), (gap, 5))
            out = r.analyze(hist, dict(utc=at(24 + gap/4), trend="S"))
            self.assertEqual(out["MET"], 4.5)
            self.assertIn("24h 基准内插", out["triggers"])
        self.assertEqual(r.rate_for(rows((0, 3), (15, 3), (27, 4.5), (33, 5)), "D"), "rapid")
        self.assertIsNone(r.reference(rows((0, 3), (25, 4)), r.instant(at(36)), 24))

    def test_embc(self):
        def check(hist):
            return r.analyze(hist, dict(utc=at(24), pattern="embc", CF=4))
        self.assertEqual(check(rows((6, 3), (15, 4)))["DT"], 4)
        self.assertIsNone(check(rows((15, 4)))["DT"])
        self.assertIsNone(check(rows((9, 3)))["DT"])
        self.assertIsNone(check(rows((-1, 4)))["DT"])
        out = check(rows((9, 3.5)))
        self.assertEqual(out["DT"], 4)
        self.assertIn("EMBC 参考最近前序记录", out["triggers"])

    def test_continuous_limits(self):
        for gap, width, change in [(9, 1.25, 1), (15, 1.75, 1.5), (3, .75, .5)]:
            for sign in (1, -1):
                hist = rows((0, 4 + sign), (24-gap, 4))
                out = r.analyze(hist, dict(utc=at(24), manual_dt=4+3*sign))
                self.assertEqual(out["FT"], 4 + sign*change)
                self.assertIn(f"触发 {gap:.1f}h ±{width:.2f}", out["triggers"])
        first = r.analyze(rows((0, 1.5)), dict(utc=at(9), manual_dt=5))
        self.assertIn("触发 9.0h ±1.00", first["triggers"])
        with self.assertRaisesRegex(ValueError, "交集为空"):
            r.analyze(rows((0, 4), (20, 3.5), (21, 5)), dict(utc=at(24)))


class Catchup(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        directory = Path(folder.name)
        self.path = directory / "测试.json"
        self.raw = json.dumps([dict(utc=at(0), FT=4, center=[12, 120], trend="S")])
        self.path.write_text(self.raw, encoding="utf-8")
        self.mock(r, "RECORDS", directory)
        self.download = self.mock(h, "download")
        self.download.side_effect = lambda utc, *args: (r.instant(utc), ["fixture"])
        self.mock(h, "read_hsd").return_value = (dict(band_num=13), None)
        self.mock(h, "sample").return_value = dt.np.zeros((3, 3))
        self.mock(h, "grid").return_value = (12, 120)
        self.mock(h, "required_segments").return_value = [4]
        self.mock(dt, "find_eye").return_value = None
        self.mock(dt, "embc").side_effect = lambda *args: dict(pattern="embc", CF=4.5)
        self.render = self.mock(plot, "render")

    def mock(self, obj, name, *values):
        ctx = patch.object(obj, name, *values)
        self.addCleanup(ctx.stop)
        return ctx.start()

    def run_cli(self, *extra, hour=18):
        argv = ["dt", "--catchup", "--storm", "测试", "--utc", at(hour),
                "--center", "13", "122", *extra]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", StringIO()) as out:
            dt.main()
            return json.loads(out.getvalue())

    def test_numeric_seed_fallback_and_next_trend(self):
        self.mock(dt, "curved_band").return_value = dict(pattern="curved_band", CF=3.)
        first = self.run_cli("--seed", "2.5", "3.0", "--no-bf", hour=0)
        pool = first["inputs"]["auto_patterns"]
        self.assertEqual(pool["embc"]["CF"], 4.5)
        self.assertEqual(pool["fallback"]["CF"], 3.)
        self.assertEqual((first["pattern"], first["CF"]), ("curved_band", 3.))
        self.assertEqual(first["structure"]["raw_dt"], 3.)
        second = self.run_cli("--no-bf", hour=6)
        self.assertIn("自动趋势 S", second["triggers"])

    def test_rejected_explicit_embc_and_next_trend(self):
        self.mock(dt, "curved_band").return_value = dict(pattern="curved_band", CF=3.)
        first = self.run_cli("--pattern", "embc", "--seed", "2.5", "3.0", "--no-bf", hour=0)
        self.assertIsNone(first["CF"])
        self.assertEqual(first["inputs"]["CF"], 4.5)
        self.assertIsNone(first["inputs"]["structure"]["raw_dt"])
        second = self.run_cli("--no-bf", hour=6)
        self.assertIn("自动趋势 S", second["triggers"])
        replay = r.analyze(rows((-12, 4)), first["inputs"])
        self.assertEqual(replay["inputs"]["structure"]["raw_dt"], 4.5)

    def test_dateline_and_windows(self):
        lat, lon = dt.interpolate_center([10, 179], [10, -179], .5)
        self.assertGreater(lat, 10)
        self.assertAlmostEqual(abs(lon), 180)
        self.assertEqual(list(dt.missing_slots(rows((10.5, 4)), r.instant(at(4.5)),
                                               r.instant(at(19.5)))), [])
        self.assertEqual(list(dt.missing_slots([], BASE, r.instant(at(7.5)))), [])
        self.assertEqual(len(list(dt.missing_slots([], BASE, r.instant(at(48))))), 7)

    def test_backfills_and_isolation(self):
        out = self.run_cli("--manual-dt", "6", "--pt", "5", "--bf", "1",
                           "--rate", "rapid", "--ci-rule", "1984", "--allow-ri")
        self.assertEqual(out["backfilled"], [r.stamp(at(t)) for t in (6, 12)])
        self.assertEqual(out["DT"], 6)
        self.assertEqual(self.render.call_count, 3)
        history = json.loads(self.path.read_bytes())
        self.assertEqual([row.get("DT") for row in history], [None, None, 4.5, 6])
        for row in history[1:3]:
            self.assertIs(row["backfilled"], True)
            self.assertIn("自动回补帧", row["triggers"])
            self.assertEqual((row["trend"], row["ci_rule"], row["rate"]), ("S", "1984", "normal"))
            self.assertFalse(set(row["inputs"]).intersection(
                ("manual_dt", "pt", "bf", "allow_ri", "ccc", "unclear_dt", "seed")))
        self.assertEqual(self.run_cli()["backfilled"], [])

    def test_readonly(self):
        for opts in [("--dry-run",), ("--history-file", str(self.path))]:
            self.render.reset_mock()
            out = self.run_cli(*opts, "--manual-dt", "3")
            self.assertEqual(len(out["backfilled"]), 2)
            # The 12 UTC fill at FT 4.5 limits the current drop to 3.5.
            self.assertEqual((out["DT"], out["FT"], out["CI"]), (3, 3.5, 4.5))
            self.render.assert_called_once()
            self.assertEqual(self.path.read_text(encoding="utf-8"), self.raw)

    def test_missing_and_nearby(self):
        def download(utc, *args):
            time = r.instant(utc)
            if time.hour == 18 or (time.hour, time.minute) == (12, 10):
                return time, ["fixture"]
            raise dt.HTTPError("", 404, "", {}, None)
        self.download.side_effect = download
        with patch.object(sys, "stderr", StringIO()) as err:
            out = self.run_cli("--dry-run")
        self.assertIn("跳过回补", err.getvalue())
        self.assertEqual(out["backfilled"], ["2026-01-01T12:10:00Z"])
        self.assertEqual([r.instant(c.args[0]).strftime("%H%M") for c in self.download.call_args_list],
                         ["1800", "0600", "0550", "0610", "0540", "0620", "1200", "1150", "1210"])

    def test_limit_and_options(self):
        with self.assertRaisesRegex(ValueError, "距上次定位超过 48 小时"):
            self.run_cli(hour=49)
        self.download.assert_called_once()
        self.render.assert_not_called()
        for options in [[], ["--storm", "A", "--init"], ["--storm", "A", "--local", "file"]]:
            with patch.object(sys, "argv", ["dt", "--catchup", *options]), patch.object(
                    sys, "stderr", StringIO()) as err, self.assertRaises(SystemExit):
                dt.main()
            self.assertIn("--catchup 必须", err.getvalue())

    def test_prompt(self):
        for hour in (7.5, 8):
            with patch("builtins.input", side_effect=[at(hour)+" 12 120", "测试", ""]) as ask:
                dt.interactive_args("2")
            self.assertEqual("--catchup" in ask.call_args.args[0], hour > 7.5)


class Seed(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.path = self.directory / "测试.json"

    def test_marginal_eye_first_assessment(self):
        data = dt.frame_inputs(dict(utc=at(0), center=[12, 120], pattern="eye", CF=4.5,
                                    cold_start_ok=False))
        result = r.record("测试", data, directory=self.directory)
        self.assertEqual(result["FT"], 1.5)
        self.assertNotIn("BDO 冷启动", result["triggers"])
        self.assertEqual(len(r.load_history("测试", directory=self.directory)[1]), 1)

    def test_replay_eye_gate(self):
        details = dict(E_level="B", widths_nmi={"B": 32}, E=5.5, ring="CMG",
                       eye_level="B", eye_c=-65., raw_EA=-.5, EA=-.5)
        patterns = dict(eye=dict(pattern="eye", CF=5, cold_start_ok=True, **details),
                        fallback=dict(pattern="shear", CF=2))
        data = dict(patterns["eye"], utc=at(6), auto_patterns=patterns,
                    structure=dict(has_eye=True))
        self.path.write_text(json.dumps(rows((-6, 2), (0, 1.5))), encoding="utf-8")
        result = r.record("测试", data, directory=self.directory)
        self.assertEqual(result["pattern"], "shear")
        self.assertTrue(details.keys().isdisjoint(result["inputs"]))
        self.assertFalse(result["inputs"]["structure"]["has_eye"])
        r.record("测试", dict(utc=at(0), CF=3, pattern="shear"), directory=self.directory)
        saved = r.load_history("测试", directory=self.directory)[1]
        self.assertEqual(saved[-1]["pattern"], "eye")
        self.assertEqual({k: saved[-1]["inputs"][k] for k in details}, details)
        self.assertIn("EA: CMG/B -65.0°C = -0.5", saved[-1]["bulletin"])
        self.assertTrue(saved[-1]["inputs"]["structure"]["has_eye"])

    def test_init_prunes_seeds_with_later_real_frame(self):
        history = [dict(utc=at(-6), FT=5, seeded=True), dict(utc=at(6), FT=2)]
        self.path.write_text(json.dumps(history), encoding="utf-8")
        r.record("测试", dict(utc=at(0), init=True, CF=2), directory=self.directory)
        saved = r.load_history("测试", directory=self.directory)[1]
        self.assertEqual([r.instant(row["utc"]) for row in saved], [BASE, BASE+6*r.HOUR])

    def insert(self, hour, **options):
        data = dict(utc=at(hour), CF=4., pattern="embc", trend="S")
        return r.record("测试", data, directory=self.directory, **options)

    def test_eye_cold_start_and_followup(self):
        data = dict(utc=at(0), pattern="eye", CF=5.)
        first = r.record("测试", data, directory=self.directory)
        self.assertEqual((first["MET"], first["FT"], first["CI"]), (5, 5, 5))
        self.assertIn("BDO 冷启动", first["triggers"])
        history = json.loads(self.path.read_bytes())
        self.assertEqual([(row["utc"], row["FT"]) for row in history if row.get("seeded")],
                         [(r.stamp(at(t)), 5) for t in (-24, -18, -12, -6)])
        self.assertEqual(history[-1], first)
        follow = self.insert(6)
        self.assertEqual((follow["MET"], follow["DT"], follow["FT"]), (5, 4, 4))
        self.assertNotIn("BDO 冷启动", follow["triggers"])
        with self.assertRaisesRegex(ValueError, "已有其他时次的真实记录"):
            self.insert(6, seed=[])

    def test_eye_rerun_and_reset(self):
        data = dict(utc=at(0), pattern="eye", CF=5.)
        r.record("测试", data, directory=self.directory)
        rerun = r.record("测试", dict(data, manual_dt=6), directory=self.directory)
        self.assertEqual(rerun["MET"], 6)
        self.assertEqual([row["FT"] for row in json.loads(self.path.read_bytes())], [6]*5)
        reset = r.record("测试", dict(data, init=True), directory=self.directory)
        self.assertEqual((reset["MET"], reset["FT"], reset["CI"]), (1, 1.5, 1.5))
        self.assertNotIn("BDO 冷启动", reset["triggers"])
        self.assertEqual(json.loads(self.path.read_bytes()), [reset])

    def test_eye_direct_analysis(self):
        data = dict(utc=at(0), pattern="eye", CF=5.)
        self.assertTrue(r.can_cold_start(data))
        self.assertTrue(r.can_cold_start(dict(data, CF=None, manual_dt=5.)))
        first = r.analyze([], data)
        self.assertEqual((first["MET"], first["FT"], first["DT"]), (5, 5, 5))
        self.assertIn("BDO 冷启动", first["triggers"])
        self.assertEqual(r.analyze([], dict(data, init=True))["FT"], 1.5)
        for flags in (dict(ccc=True), dict(unclear_dt=True), dict(CF=None),
                      dict(cold_start_ok=False), dict(init=True), dict(pattern="embc")):
            self.assertFalse(r.can_cold_start(dict(data, **flags)))
        for flags in (dict(ccc=True), dict(unclear_dt=True), dict(CF=None)):
            out = r.record("测试", dict(data, **flags), directory=self.directory)
            self.assertLessEqual(out["FT"], 1.5)
            self.assertEqual(json.loads(self.path.read_bytes()), [out])

    def test_embc_empty_seed(self):
        self.assertLessEqual(self.insert(0)["FT"], 1.5)
        first = self.insert(0, seed=[])
        self.assertEqual((first["MET"], first["FT"], first["CI"]), (4, 4, 4))
        self.assertIn("BDO 冷启动", first["triggers"])
        history = json.loads(self.path.read_bytes())
        self.assertEqual([row["FT"] for row in history if row.get("seeded")], [4]*4)

    def test_empty_seed_cli(self):
        argv = ["dvorak_dt.py", "--storm", "X", "--seed", "--trend", "D", "--center", "12", "120"]
        report = dict(utc=at(0), center=[12, 120], pattern="embc", CF=4., png="test.png")
        with (patch.object(sys, "argv", argv), patch.object(r, "RECORDS", self.directory),
              patch.object(dt, "measure", return_value=(report, None)), patch.object(plot, "render"),
              patch.object(sys, "stdout", StringIO()) as stdout):
            dt.main()
        out = json.loads(stdout.getvalue())
        self.assertEqual((out["storm"], out["trend"], out["MET"], out["FT"]), ("X", "D", 5, 4))
        self.assertIn("BDO 冷启动", out["triggers"])

    def test_empty_seed_requires_clear_value(self):
        data = dict(utc=at(0), pattern="embc", CF=None)
        with self.assertRaisesRegex(ValueError, "当前帧无有效客观 BDO CF，请补充 --manual-dt 或给定 --seed 数值"):
            r.record("测试", data, seed=[], directory=self.directory)
        for flags in (dict(ccc=True), dict(unclear_dt=True)):
            with self.assertRaisesRegex(ValueError, "--ccc 或 --unclear-dt"):
                r.record("测试", dict(data, manual_dt=5, **flags), seed=[], directory=self.directory)
        self.assertFalse(self.path.exists())
        for values, expected in [(dict(manual_dt=5), 5), (dict(CF=4, manual_dt=6), 6), (dict(CF=9), 8)]:
            out = r.record("测试", dict(data, **values), seed=[], directory=self.directory)
            self.assertEqual((out["MET"], out["FT"]), (expected, expected))

    def test_seed_and_followup(self):
        for values, expected in [
            ([4.5], [4.5]*4),
            ([4, 5.5], [4, 4.5, 5.5, 5.5]),
            ([5.5, 4], [5.5, 5, 4, 4]),
            ([4, 4.5, 5, 3.5], [4, 4.5, 5, 3.5]),
        ]:
            with self.subTest(values=values):
                first = self.insert(0, seed=values)
                history = json.loads(self.path.read_bytes())
                self.assertEqual([row["utc"] for row in history],
                                 [r.stamp(at(t)) for t in range(-24, 1, 6)])
                self.assertEqual([row["FT"] for row in history if row.get("seeded")], expected)
                follow = self.insert(6)
                for frame, met in zip((first, follow), expected[:2]):
                    self.assertEqual((frame["MET"], frame["DT"]), (met, 4))
                    self.assertNotIn("缺少 24h 记录，MET 暂取前次 FT", frame["triggers"])
                self.path.unlink()

    def test_weakening(self):
        first = self.insert(0, seed=[6, 5.5])
        history = json.loads(self.path.read_bytes())
        self.assertEqual([row["FT"] for row in history[:-1]], [6, 6, 5.5, 5.5])
        self.assertEqual([row["CI"] for row in history[:-1]], [6]*4)
        self.assertEqual((first["FT"], first["CI"]), (5, 5.5))
        self.assertEqual(self.insert(6)["CI"], 5.5)

    def test_replace_and_protect(self):
        self.insert(0, seed=[6])
        self.insert(0, seed=[4])
        history = json.loads(self.path.read_bytes())
        self.assertEqual([(row["FT"], row["CI"]) for row in history], [(4, 4)]*5)
        self.insert(6)
        before = self.path.read_bytes()
        for hour in (0, 6, 12):
            with self.assertRaisesRegex(ValueError, "已有其他时次的真实记录"):
                self.insert(hour, seed=[5])
        self.assertEqual(self.path.read_bytes(), before)

    def test_readonly(self):
        self.assertEqual(self.insert(0, seed=[4], dry_run=True)["MET"], 4)
        self.assertFalse(self.path.exists())
        self.insert(0, seed=[4])
        before = self.path.read_bytes()
        for options in (dict(dry_run=True), dict(history_file=self.path)):
            self.assertEqual(self.insert(0, seed=[5], **options)["MET"], 5)
            self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_seed(self):
        count_error = "--seed 仅接受 0、1、2 或 4 个历史 FT 值"
        for storm, init, values, error in [
            (None, False, [], "--seed 必须配合 --storm 使用"),
            ("测试", True, [], "--seed 与 --init 互斥"),
            (None, False, [4], "--seed 必须配合 --storm 使用"),
            ("测试", True, [4], "--seed 与 --init 互斥"),
            ("测试", False, [4]*3, count_error),
            ("测试", False, [4]*5, count_error),
            ("测试", False, [4, 4.2], "步长 0.5"),
            ("测试", False, [8.5], "1.0–8.0"),
        ]:
            with self.subTest(values=values, error=error):
                with self.assertRaisesRegex(ValueError, error):
                    r.record(storm, dict(utc=at(0), init=init), seed=values, directory=self.directory)
                argv = ["dvorak_dt.py", "--seed", *map(str, values)]
                if storm:
                    argv.extend(["--storm", storm])
                if init:
                    argv.append("--init")
                with patch.object(sys, "argv", argv), patch.object(sys, "stderr", StringIO()) as err:
                    with self.assertRaises(SystemExit) as exit_info:
                        dt.main()
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn(error, err.getvalue())

    def test_prompt(self):
        with patch.object(r, "RECORDS", self.directory):
            for prompt in ("首次建档规则参数", "可选规则参数"):
                with patch("builtins.input", side_effect=["2026-01-01T00:00 12 120", "测试", ""]) as ask:
                    dt.interactive_args("2")
                    self.assertEqual(ask.call_count, 3)
                    self.assertIn(prompt, ask.call_args.args[0])
                    if prompt.startswith("首次"):
                        self.assertIn("初生扰动直接回车，清晰成眼台风自动冷启动，其余半途起报输 --seed",
                                      ask.call_args.args[0])
                self.path.touch()


class Live(unittest.TestCase):
    def test_jma(self):
        fixtures = {"targetTc.json": [{"tcCode": "123"}],
                    "123/forecast.json": [{"part": "f", "center": [20, 0]},
                                          {"part": "a", "time": "2026-01-01T09:00+09:00",
                                           "center": [15, 127]}],
                    "123/specifications.json": {"typhoonNumber": "2601", "name": "ABC"}}
        out = h.active_storms(lambda url: json.dumps(fixtures[url.removeprefix(h.JMA_BASE)]))
        self.assertEqual(out["storms"], [dict(id="2601", source="JMA", utc="2026-01-01T00:00Z",
                                              name="ABC", center=[15, 127])])

    def test_rss_and_disk(self):
        fixtures = {"jtwc.rss": """<rss xmlns="urn:rss"><item><description><![CDATA[
                    <a href='/products/sh0726web.txt'>Warning</a>]]></description></item>
                    <link>wp0126web.txt</link><link>sh0226web.txt</link></rss>""",
                    "sh0726web.txt": "07P (ABC) WARNING POSITION: 010000Z --- NEAR 10.5S 165.4W",
                    "wp0126web.txt": "01W (B) WARNING POSITION: 311800Z --- NEAR 12N 130E",
                    "sh0226web.txt": "02S (C) WARNING POSITION: 010000Z --- NEAR 12S 25E",
                    "abpwweb.txt": "AT 31DEC25 1800Z, TROPICAL CYCLONE 07P (ABC) WAS LOCATED NEAR 10S 165W"}
        out = h.active_storms(lambda url: fixtures[url.split("/")[-1]], BASE)
        items = {item["id"]: item for item in out["storms"]}
        self.assertEqual(set(items), {"01W", "07P"})
        self.assertEqual(items["07P"]["center"], [-10.5, -165.4])
        self.assertEqual(items["01W"]["utc"], "2025-12-31T18:00Z")

    def test_offline(self):
        def offline(url):
            raise OSError("offline")
        for read in (offline, lambda url: "bad", lambda url: "[]" if url.endswith("json") else "<rss/>"):
            out = h.active_storms(read)
            self.assertEqual(out["storms"], [])
            self.assertTrue(out["status"])
