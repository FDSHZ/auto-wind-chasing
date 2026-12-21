from datetime import UTC, datetime, timedelta
import unittest

from 云图制图 import cloud_specs as s


class SpecsTests(unittest.TestCase):
    def test_kinds(self):
        specs = s.parse_specs("bd, OTT，vis, evis， PVIS, pvisb, awv")
        self.assertEqual([p.width_km for p in specs], [800, 800, 500, 500, 800, 800, 1600])
        self.assertEqual([p.bands for p in specs],
                         [(13,), (13,), (3,), (3,), (7,13,15), (7,13,15), (8,9,10)])

    def test_widths(self):
        values = s.parse_specs(["VIS 400，BD:e", "OTT w", "AWV:wide", "PVIS 全景", "VIS:100", "BD 2400"])
        self.assertEqual([p.width_km for p in values], [400, 300, 1800, 1800, 1800, 100, 2400])

    def test_invalid(self):
        for text in ("", "BD:", "???", "AWV 99", "VIS:2401", "BD 300.5", "OTT wide x",
                     "BD 0", "BD,,VIS", "BD::400", "套图 -100", "PVISb 500km"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                s.parse_specs(text)

    def test_adaptive(self):
        self.assertEqual([p.kind for p in s.parse_specs("ALL", 85)], ["BD", "OTT", "VIS", "EVIS", "AWV"])
        self.assertEqual([p.kind for p in s.parse_specs("套图", 85.01)], ["BD", "OTT", "PVIS", "AWV"])
        preset = s.parse_specs("all:500")
        self.assertIsInstance(preset[0], s.Preset)
        self.assertEqual([p.width_km for p in s.expand_presets(preset, 90)], [500, 500, 500, 1600])
        self.assertEqual([p.width_km for p in s.parse_specs("套图 e", 50)], [300]*4 + [1600])
        self.assertEqual({b for p in s.parse_specs("all", 15) for b in p.bands}, {3,8,9,10,13})

    def test_twilight(self):
        for kind in ("VIS", "EVIS", "PVIS", "PVISB"):
            for z in (80, 83, 85):
                self.assertIsNone(s.skip_reason(kind, z))
            if kind.startswith("P"):
                self.assertIn("B07", s.skip_reason(kind, 79.999))
            else:
                self.assertIn("夜间", s.skip_reason(kind, 85.001))

    def test_ranges(self):
        start = datetime(2026,10,29,15,tzinfo=UTC)
        for sep in ("~", ".."):
            result = s.expand_times(f"2026-10-29T15:00Z{sep}2026-10-29T15:08Z@2.5m")
            self.assertEqual(result, [start + timedelta(seconds=i*150) for i in range(4)])
        for step, n in (("10m",37), ("30m",13), ("1h",7), ("3h",3), ("6h",2)):
            self.assertEqual(len(s.expand_times("2026-10-29T15:00Z~2026-10-29T21:00Z@"+step)), n)
        self.assertEqual(s.expand_times("2026-10-29T23:02:30+08:00"), [start+timedelta(seconds=150)])
        self.assertEqual(s.expand_times("latest", now=start+timedelta(seconds=179)),
                         [start+timedelta(seconds=150)])

    def test_half_minute_slots(self):
        start = datetime(2026, 10, 29, 3, tzinfo=UTC)
        for step, seconds in (("30s", 30), ("0.5m", 30), ("1m", 60), ("2m", 120),
                              ("2.5m", 150), ("10m", 600), ("15m", 900)):
            with self.subTest(step=step):
                self.assertEqual(s.expand_times("2026-10-29T03:00Z~03:30Z@"+step),
                                 [start + timedelta(seconds=i) for i in range(0, 1801, seconds)])
        now = start + timedelta(seconds=219)
        for slot, expected in ((150, 150), (120, 120), (30, 210)):
            self.assertEqual(s.expand_times("latest", now=now, latest_seconds=slot),
                             [start+timedelta(seconds=expected)])

    def test_invalid_ranges(self):
        for step in ("", "@1.1m", "@0h", "@-1h", "@2.51m", "@1s"):
            with self.assertRaises(ValueError):
                s.expand_times("2026-10-29~2026-10-30"+step)
        with self.assertRaises(ValueError):
            s.expand_times("2026-10-30..2026-10-29@1h")
