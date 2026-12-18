"""Offline landfall, re-emergence and archive replay tests."""
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_rules as rules
import landmask

SEA = [15., 145.]
LAND = [16., 121.]
BASE = rules.instant("2026-01-01T00:00Z")


def at(hour):
    return BASE + hour * rules.HOUR


def row(hour, ft, center=SEA, **options):
    return dict(utc=at(hour).isoformat(), FT=ft, center=center, **options)


def analyze(history, hour, ft, center=LAND, **options):
    data = dict(utc=at(hour).isoformat(), center=center, manual_dt=ft)
    return rules.analyze(history, dict(data, **options))


class LandMask(unittest.TestCase):
    def test_mainland_and_islands(self):
        land = {"吕宋": LAND, "卡坦端内斯": (13.85, 124.25), "台湾": (23.7, 121),
                "海南": (19.2, 109.7), "北海道": (43.5, 142.5), "本州": (36, 138),
                "四国": (33.7, 133.5), "九州": (32.8, 130.8), "冲绳本岛": (26.6, 128),
                "棉兰老": (7.8, 125), "加里曼丹": (0, 114), "澳大利亚": (-25, 135),
                "华南": (24, 113)}
        water = {"关岛": (13.45, 144.75), "塞班": (15.2, 145.75), "宫古": (24.8, 125.3),
                 "石垣": (24.4, 124.2), "雅浦": (9.5, 138.1), "西太": SEA, "南海": (15, 115)}
        for places, expected in ((land, True), (water, False)):
            for name, point in places.items():
                with self.subTest(place=name):
                    self.assertIs(landmask.is_land(*point), expected)

    def test_bounds_and_lazy_load(self):
        with patch.object(landmask, "_mask", None):
            for point in ((60, 120), (-60.01, 120), (20, 79.99), (20, 200), (None, 120),
                          (20, None), (float("nan"), 120), (20, float("inf")), (-float("inf"), 120)):
                self.assertIs(landmask.is_land(*point), False)
            self.assertIsNone(landmask._mask)
            self.assertTrue(landmask.is_land(53.325, 192.425))
            decoded = landmask._mask
            self.assertEqual(decoded.shape, (2400, 2400))
            self.assertTrue(landmask.is_land(53.325, -167.575))
            self.assertEqual(landmask.is_land(15, -170), landmask.is_land(15, 190))
            self.assertIs(landmask._mask, decoded)
            with patch.object(landmask, "_mask", {(2399, 0): 1, (0, 2399): 1}):
                self.assertTrue(landmask.is_land(-60, 80))
                self.assertTrue(landmask.is_land(59.999, 199.999))


class LandRules(unittest.TestCase):
    def test_koba_accumulates_from_peak_and_trough(self):
        for rule in ("1984", "beven"):
            history = [row(0, 5.8, CI=5.8)]
            # Set a new high, revisit the dead band, then fall in hourly tenths.
            for h, ft in enumerate((6., 5.8, 6., 5.9, 5.8, 5.7), 1):
                self.assertEqual(rules._land_decay(history, ft, True), h == 6)
                ci = rules.intensity(history, at(h), ft, rule, on_land=True)
                self.assertEqual(ci, 5.7 if h == 6 else 6.)
                history.append(row(h, ft, LAND, CI=ci))
            self.assertEqual(ci, rules.intensity(history[:4], at(6), 5.7, rule, on_land=True))
            for h, ft in enumerate((5.5, 5.7, 5.5, 5.6, 5.7, 5.8), 7):
                self.assertEqual(rules._land_decay(history, ft, False), h < 12)
                history.append(row(h, ft, SEA))
                self.assertEqual(rules._land_decay(history), h < 12)
        # A previous sea decline cannot start land decay on a flat landfall.
        self.assertFalse(rules._land_decay([row(0, 7), row(1, 6)], 6, True))

    def test_1984_confirmed_drop_clock_and_rebound(self):
        history = [row(h, ft, CI=6.) for h, ft in enumerate((6., 5.9, 5.8, 6., 5.9, 5.8, 5.7, 4.))]
        # The first confirmed drop was at 06Z. A 0.2 rebound is still weakening.
        self.assertEqual(rules._water_ci(history, at(18), 4., "1984"), 6.)
        history.append(row(18, 4.1, CI=6.))
        self.assertEqual(rules._water_ci(history, at(19), 4.2, "1984"), 5.2)
        history.append(row(19, 4.2, CI=6.))
        self.assertEqual(rules._water_ci(history, at(20), 4.3, "1984"), 6.)
        # A confirmed rebound persists through a dip, without restarting the clock.
        for h, ft in enumerate((4.3, 4.2, 4.1), 20):
            self.assertEqual(rules._water_ci(history, at(h), ft, "1984"), 6.)
            history.append(row(h, ft, CI=6.))
        self.assertEqual(rules._water_ci(history, at(23), 4., "1984"), 5.)

    def test_initial_guess_suspect_only_at_sea(self):
        history = [row(0, 5), row(18, 5)]
        data = dict(utc=at(24).isoformat(), CF=3., center=LAND, center_source="initial_guess",
                    structure=dict(mg_frac=.9, core_p10_c=-80))
        land = rules.analyze(history, data)
        self.assertTrue(land["dt_clear"])
        self.assertEqual(land["ft_source"], "短窗 DT")
        suspect = "无物理定心且深对流维持，DT 存疑回退"
        self.assertNotIn(suspect, land["triggers"])
        for inputs in (dict(data, center=SEA), dict(data, no_land_rule=True)):
            result = rules.analyze(history, inputs)
            self.assertFalse(result["dt_clear"])
            self.assertIn(suspect, result["triggers"])
            self.assertEqual(result["ft_source"], "遮蔽保持")

    def test_koba_landfall_and_existing_ci_gap(self):
        for rule in ("beven", "1984"):
            with self.subTest(rule=rule):
                for earlier in (5, 6):
                    history = [row(0, earlier), row(3, 6, CI=6)]
                    self.assertEqual(rules.intensity(history, at(6), 5, rule, on_land=True), 5)
                    self.assertEqual(rules.intensity(history, at(6), 5, rule, on_land=True,
                                                     land_rule=False), 6)
                history = [row(0, 6), row(3, 5.5, CI=6)]
                self.assertEqual(rules.intensity(history, at(6), 5, rule, on_land=True), 5.5)
                self.assertEqual(rules.intensity(history, at(6), 5.5, rule, on_land=True), 6)

    def test_koba_reentry_until_first_sea_rebound(self):
        for rule, expected in (("beven", [5, 5, 4.5, 6, 5.5]), ("1984", [5, 5, 4.5, 5, 5])):
            history = [row(0, 6)]
            for h, ft in enumerate((5, 5, 4.5, 5, 4.5), 1):
                history.append(analyze(history, h, ft, LAND if h == 1 else SEA,
                                       ci_rule=rule, allow_ri=True))
            self.assertEqual([r["CI"] for r in history[1:]], expected)
        # A rebound while still on land does not end decay.
        history = [row(0, 6), row(1, 5, LAND, CI=5), row(2, 5.5, LAND, CI=5.5)]
        self.assertEqual(rules.intensity(history, at(3), 5, "beven"), 5)
        self.assertEqual(rules.intensity(history, at(3), 5, "beven", land_rule=False), 6)

    def test_additive_right_endpoint_clock(self):
        history = [row(-6, 6, seeded=True), row(0, 6), row(3, 6, seeded=True),
                   row(5, 5, LAND), row(9, 5), row(12.5, 4.5, LAND)]

        def hours(a, b):
            return rules.land_hours([r for r in history if rules.instant(r["utc"]) < at(b)],
                                    at(b), b <= 5 or b > 9, at(a))

        self.assertEqual(hours(-12, 15), 11)
        self.assertEqual(hours(2.5, 15), 8.5)
        for split in (3, 5, 7, 9, 12.5, 14):
            self.assertEqual(hours(2.5, 15), hours(2.5, split) + hours(split, 15))
        self.assertEqual(rules.land_hours(history, at(15), True, at(0), land_rule=False), 0)
        self.assertEqual(rules.land_hours(history[:1], at(0), True, at(-6)), 0)
        self.assertEqual(rules.land_hours(history, at(15), False, at(13)), 0)

    def test_asymmetric_limits_and_ri(self):
        self.assertEqual(rules.LAND_ALPHA, 1.5)
        history = [row(0, 6)]
        for hour in (.5, 4.5, 6, 9, 12, 18):
            with self.subTest(hour=hour):
                land = analyze(history, hour, 1)
                water = analyze(history, hour, 1, SEA)
                self.assertAlmostEqual(water["FT_cont"] - land["FT_cont"], 1.5 * hour / 12)
                self.assertEqual(land["CI"], 6 if hour == .5 else land["FT"])
                self.assertEqual(analyze(history, hour, 8)["FT_cont"],
                                 analyze(history, hour, 8, SEA)["FT_cont"])
        result = analyze(history, 6, 1, allow_ri=True)
        self.assertEqual(result["FT"], 1.)
        self.assertIn("RI 突破 规则 8", result["triggers"][-1])

    def test_sea_exit_keeps_elapsed_land_hours(self):
        for minutes in (10, 60, 180, 360):
            history = [row(0, 7)]
            checkpoints = []
            for minute in range(minutes, 1441, minutes):
                center = LAND if minute <= 720 else SEA
                history.append(analyze(history, minute/60, 1, center))
                if minute % 360 == 0:
                    checkpoints.append(history[-1]["FT_cont"])
            for actual, expected in zip(checkpoints, [5.5, 4, 3.5, 3]):
                self.assertAlmostEqual(actual, expected)

    def test_no_forced_rebound_after_exemption(self):
        history = [row(0, 7), row(6, 5.5, LAND), row(12, 4, LAND), row(18, 3.5)]
        for center in (SEA, LAND):
            self.assertEqual(analyze(history, 24, 3.5, center)["FT"], 3.5)
        self.assertEqual(analyze(history, 24, 4, SEA)["FT"], 4)

    def test_disabled_rule_matches_water_without_mask(self):
        history = [row(0, 6), row(6, 5.5, LAND), row(9, 5)]
        water = [dict(r, center=SEA) for r in history]
        with patch.object(landmask, "is_land", side_effect=AssertionError("mask read")):
            disabled = analyze(history, 15, 1, no_land_rule=True)
        baseline = analyze(water, 15, 1, SEA)
        self.assertEqual(disabled, dict(baseline, center=LAND, inputs=disabled["inputs"]))
        self.assertEqual(disabled["FT_cont"], 5.5 - 9/8)


class LandArchive(unittest.TestCase):
    def test_cli_backfill_and_replay(self):
        def frame(h):
            return dict(utc=at(h).isoformat(), center=LAND, pattern="shear", CF=2., png="mock.png"), None

        for disabled in (False, True):
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "X.json"
                path.write_text(json.dumps([row(0, 6, CI=6)]), encoding="utf-8")
                argv = ["dt", "--storm", "X", "--catchup", "--utc", at(12).isoformat(),
                        "--center", "16", "121"]
                if disabled:
                    argv.append("--no-land-rule")
                with (patch.object(sys, "argv", argv), patch.object(sys, "stdout", StringIO()),
                      patch.object(rules, "RECORDS", Path(folder)), patch.object(dt.plot, "render"),
                      patch.object(dt, "PLOTS", Path(folder) / "出图"),
                      patch.object(dt, "measure", return_value=frame(12)),
                      patch.object(dt, "measure_replay", return_value=frame(6))):
                    dt.main()
                saved = json.loads(path.read_bytes())
                self.assertEqual(len(saved), 3)
                self.assertTrue(saved[1]["backfilled"])
                self.assertEqual([r["FT"] for r in saved], [6, 5.2, 4.5] if disabled else [6, 4.5, 3])
                expected_keys = set("utc center pattern ft_source ccc_source CF BF DT dt_clear ccc "
                                    "FT_cont FT CI ci_rule wind_1min_kt wind_jma_10min_kt "
                                    "mslp_koba_hpa triggers inputs bulletin".split())
                for r in saved[1:]:
                    self.assertEqual(set(r) - {"backfilled"}, expected_keys)
                    self.assertIs(r["inputs"].get("no_land_rule", False), disabled)
                rules.record("X", saved[1]["inputs"], directory=Path(folder))
                self.assertEqual(json.loads(path.read_bytes()), saved)


if __name__ == "__main__":
    unittest.main()
