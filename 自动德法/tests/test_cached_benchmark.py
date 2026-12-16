"""Offline B13 regression cases. No imagery or track files are stored in Git."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import ascat_nrt as ascat
import dvorak_dt as dt
import center_fix
import dvorak_rules as rules
import hsd_inputs as hsd

CACHE = BASE / "缓存"
KONG_REY = [(16.6, 131.5), (16.8, 129.8), (16.9, 128.6),
            (17.3, 127.5), (18.2, 126.2), (18.9, 125.1)]
START = rules.instant("2024-10-27T12:00Z")
SEGMENTS = {"20210417_1800": (4, 5), "20240903_0600": (3, 4), "20240905_1800": (2, 3),
            "20240906_0000": (2, 3), "20240913_1800": (3,),
            "20241027_1200": (4,), "20241028_0000": (4,), "20241028_1200": (4,),
            "20241029_0000": (4,), "20241029_1200": (3, 4), "20241030_0000": (3, 4)}
VIS_CASES = [("2024-09-06T00:00Z", (35.9, 147.8), "day_b04", 4),
             ("2024-09-05T18:00Z", (34.7, 146.2), "night_b07_b13", 7)]


def required(path):
    if not path.is_file():
        raise unittest.SkipTest(f"缺少缓存 {path.name}")
    return path


def local_orbits():
    orbits = []
    for stamp in ("20241027_1206", "20241027_2357", "20241028_0051"):
        path = next((CACHE / "ascat").glob(f"ascat_{stamp}00_*.zip"), None)
        if path is None:
            raise unittest.SkipTest(f"缺少 ASCAT {stamp}")
        start = datetime.strptime(stamp, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
        orbits.append((path.stem, (start + timedelta(minutes=51), start,
                                   start + timedelta(minutes=102))))
    return orbits


class CachedBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Overlap independent bzip2 reads with measurement of earlier frames.
        pool = ThreadPoolExecutor(max_workers=4)
        cls.addClassCleanup(pool.shutdown)
        cls.frames = {}
        for stamp, segments in SEGMENTS.items():
            now = datetime.strptime(stamp, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            for seg in segments:
                path = CACHE / Path(hsd.segment_url(now, 13, seg)).name
                if path.is_file():
                    cls.frames[path] = pool.submit(hsd.read_hsd, path)
        for utc, _, _, band in VIS_CASES:
            now = rules.instant(utc)
            for minutes in (20, 10, 0):
                slot = now - timedelta(minutes=minutes)
                for b in (band, 13):
                    path = CACHE / Path(hsd.segment_url(slot, b, 2)).name
                    if path.is_file() and path not in cls.frames:
                        cls.frames[path] = pool.submit(hsd.read_hsd, path)
        cls.addClassCleanup(cls.frames.clear)

    def setUp(self):
        self._read_hsd = hsd.read_hsd
        self._vis_fix = center_fix.vis_fix
        for target in ("socket.socket.connect", "urllib.request.urlopen", "hsd_inputs.fetch",
                       "ascat_nrt.request", "center_fix.microwave_fix", "center_fix.vis_fix"):
            self.enterContext(patch(target, side_effect=AssertionError(target)))
        self.enterContext(patch.object(hsd, "read_hsd",
                                       lambda path: self.frames[path].result() if path in self.frames else self._read_hsd(path)))

    def measure(self, now, center, history=None, seed=None, *, pattern="auto", vis_fix=False):
        paths = [required(CACHE / Path(hsd.segment_url(now, 13, seg)).name)
                 for seg in SEGMENTS[now.strftime("%Y%m%d_%H%M")]]
        tracking = history is not None
        args = argparse.Namespace(utc=now.isoformat(), center=center, local=paths, cache=CACHE,
                                  pattern=pattern, no_auto_eye=False, search=45, output=None,
                                  storm="T2421" if tracking else None, seed=seed, no_panel=True,
                                  ascat_fix=tracking, ascat_hours=5., vis_fix=vis_fix)
        with patch.object(center_fix, "fix_history", return_value=history):
            return dt.measure(args, argparse.ArgumentParser())[0]

    def test_surigae(self):
        report = self.measure(rules.instant("2021-04-17T18:00Z"), (12.7, 128.3))
        self.assertEqual((report["center_source"], report["pattern"], report["CF"]),
                         ("ir_eye", "eye", 7.5))

    def test_early_shear_and_curved_band(self):
        for utc, center in [("2024-09-03T06:00Z", (18.6, 119.0)),
                            ("2024-09-13T18:00Z", (24.2, 134.8))]:
            with self.subTest(utc=utc):
                report = self.measure(rules.instant(utc), center)
                self.assertEqual(report["pattern"], "shear")
                self.assertIsNotNone(report["CF"])
        curved = self.measure(rules.instant("2024-09-13T18:00Z"), (25.0, 133.1), pattern="curved")
        self.assertEqual(curved["pattern"], "curved_band")
        self.assertGreaterEqual(curved["wraps"], .20)
        self.assertIsNotNone(curved["CF"])

    def test_vis_cloud_motion_day_and_night(self):
        with (patch.object(center_fix, "vis_fix", self._vis_fix),
              patch.object(hsd, "fetch", lambda url, cache, **_: required(Path(cache) / Path(url).name))):
            for utc, center, mode, _ in VIS_CASES:
                with self.subTest(mode=mode):
                    report = self.measure(rules.instant(utc), center, vis_fix=True)
                    self.assertEqual(report["center_source"], "vis_cloud_motion")
                    self.assertTrue(report["vis_fix"]["used"])
                    self.assertEqual(report["vis_fix"]["mode"], mode)

    def test_kong_rey(self):
        orbits = local_orbits()

        def candidates(now, center, hours):
            return [(key, times) for key, times in orbits
                    if max(times[1]-now, now-times[2]) <= hours*rules.HOUR]

        self.enterContext(patch.object(ascat, "credentials", return_value=("offline", "offline")))
        self.enterContext(patch.object(ascat, "authorize", return_value=None))
        self.enterContext(patch.object(ascat, "candidates", candidates))
        self.enterContext(patch.object(ascat, "download", lambda key, token:
                                       ascat.unpack((CACHE / "ascat" / (key+".zip")).read_bytes())))
        seed = [2.5, 3.]
        history = rules.seed_history(START, rules.expand_seed(seed))
        for index, center in enumerate(KONG_REY):
            now = START + 12*index*rules.HOUR
            report = self.measure(now, center, history, seed if not index else None)
            history.append(rules.analyze(history, dt.frame_inputs(report)))
        rows = history[-6:]
        self.assertEqual([row["inputs"]["center_source"] for row in rows[:2]], ["ascat_llcc"]*2)
        drop = rows[3]
        self.assertEqual(drop["inputs"]["center_source"], "initial_guess")
        self.assertFalse(drop["dt_clear"])
        self.assertIn("初选 MET", drop["triggers"])
        self.assertEqual((drop["trend"], drop["MET"], drop["FT"]), ("S", 5., 5.))
        self.assertEqual([(r["pattern"], r["FT"]) for r in rows[-2:]], [("eye", 5.5), ("eye", 6.)])
