from argparse import Namespace
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import center_fix
import dvorak_plot as plot
import hsd_inputs as hsd
import dvorak_rules as rules
import zhuifeng


SLOT = rules.instant("2025-10-14T06:00Z")


def at(hours):
    return rules.stamp((SLOT + rules.HOUR*hours).isoformat())


class Archive(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plots = self.root / "出图"
        self.enterContext(patch.object(rules, "RECORDS", self.root))
        self.enterContext(patch.object(dt, "PLOTS", self.plots))
        self.render = self.enterContext(patch.object(plot, "render"))
        self.fix = dict(source="JTWC", id="29W", name="CHAMPI", utc=at(3), center=[15, 140])
        self.feed = self.enterContext(patch.object(hsd, "active_storms",
                                                   return_value=dict(status="ok", storms=[self.fix])))
        self.path = self.root / "X.json"
        self.md = self.root / "X_报文.md"

    def cli(self, *flags):
        out = StringIO()
        with patch.object(sys, "argv", ["dt", *flags]), redirect_stdout(out), redirect_stderr(StringIO()):
            dt.main()
        return json.loads(out.getvalue())

    def menu(self, choice=""):
        with patch("builtins.input", side_effect=["1", "X", choice]), redirect_stdout(StringIO()):
            return dt.interactive_args("1")

    def save(self, *rows):
        self.path.write_text(json.dumps(rows), encoding="utf-8")

    def test_ids(self):
        for source, code, name, expected in [
                ("JMA", "2630", "CHAMPI", "2630-Champi"),
                ("JMA", "30", "CHAMPI", "2530-Champi"),
                ("JMA", "TD01", "", "JMA-2025-TD01"),
                ("JTWC", "WP292026", "CHAMPI", "202629W-Champi"),
                ("JTWC", "29W", "CHAMPI", "202529W-Champi"),
                ("JTWC", "96W", "INVEST", "202596W"),
                ("JTWC", "SH072027", "YANI", "202707S-Yani"),
                ("JTWC", "07S", "YANI", "202507S-Yani")]:
            fix = dict(self.fix, source=source, id=code, name=name)
            self.assertEqual(dt.active_storm_id(fix), expected)
        for stem in ("SH072027-Yani", "202707SH", "202707S-Old"):
            path = self.root / (stem + ".json")
            path.touch()
            self.assertEqual(dt.active_storm_id(dict(self.fix, id="SH072027", name="")), stem)
            path.unlink()
        (self.root / "WP292026-CHAMPI.json").touch()
        self.assertEqual(dt.active_storm_id(dict(self.fix, source="JMA", id="2630")), "WP292026-CHAMPI")

    def test_no_prefix_aliases(self):
        for source, code, expected in [("JMA", "2630", "2630"), ("JTWC", "29W", "202529W")]:
            (self.root / f"{source}-2025-{code}.json").touch()
            (self.root / f"{source}-2025-{code}-Champi.json").touch()
            fix = dict(self.fix, source=source, id=code)
            self.assertEqual(dt.active_storm_id(fix), expected + "-Champi")

    @unittest.skipUnless(shutil.which("zsh"), "需要 zsh")
    def test_empty_launcher(self):
        # No interpreter or data directories next to the isolated launcher.
        launcher = self.root / "自动德法.command"
        shutil.copyfile(Path(dt.__file__).with_name(launcher.name), launcher)
        result = subprocess.run(["zsh", str(launcher)], input="\n", text=True,
                                capture_output=True, timeout=5, check=True)
        self.assertIn("直接回车退出", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(list(self.root.iterdir()), [launcher])
        self.assertIsNone(dt.interactive_args(""))

    def test_menu(self):
        for choice, minutes in [("w", "30"), ("W 10", "10"), ("w 60", "60")]:
            options = self.menu(choice+" --vis-fix")
            self.assertEqual(options[options.index("--watch")+1], minutes)
            self.assertEqual(options[options.index("--center-utc")+1], at(3))
            self.assertIn("--vis-fix", options)
        for gap, enabled in [(7.5, False), (8, True), (48, True), (49, False)]:
            self.save(dict(utc=at(3-gap), center=[15, 140]), dict(utc=at(0), seeded=True))
            options = self.menu()
            self.assertIn("--track", options)
            self.assertEqual(options[options.index("--center-utc")+1], at(3))
            self.assertEqual("--catchup" in options, enabled)
            self.assertNotIn("--catchup", self.menu("--no-catchup"))
            self.assertNotIn("--catchup", self.menu("--init"))
            self.assertIn("--live", self.menu("L"))
        for offset in (-.5, 0, .5, -2/3, 2/3, 1.5):
            self.save(dict(utc=at(offset), center=[15, 140]))
            self.assertIn("--track", self.menu())
            with redirect_stderr(StringIO()):
                self.assertEqual(self.menu("s") is None, abs(offset) <= .5)
            options = self.menu("R")
            self.assertEqual(options[options.index("--utc")+1], at(0))
            self.assertNotIn("--auto-fix", options)

    def test_archive_fix_options(self):
        for option, outer, enabled in [("", [], True), ("--auto-fix", [], True), ("s", [], False),
                                       ("", ["--auto-fix"], True), ("l --no-auto-fix", [], False),
                                       ("--no-auto-fix", [], False), ("--mw-fix", [], False),
                                       ("w --vis-fix", [], False), ("w", [], True)]:
            with (patch("builtins.input", side_effect=["1", "X", option]),
                  patch.object(hsd, "download", return_value=(SLOT, ["frame"])),
                  patch.object(dt, "measure", side_effect=RuntimeError("stop")) as measure,
                  self.assertRaisesRegex(RuntimeError, "stop")):
                self.cli("--interactive", "1", *outer)
            self.assertEqual(measure.call_args.args[0].auto_fix, enabled)

    def guesses(self, storm, official=True, start=-18):
        args = Namespace(storm=storm, official=official, band=13, cache=None, history_file=None,
                         ci_rule=None, dry_run=True)
        rows = [dict(utc=at(start), center=[10, 130])]
        def frame(options, parser):
            return dict(utc=options.utc, center=options.center, pattern="curved", CF=3.), None

        out = StringIO()
        with (patch.object(rules, "load_history", return_value=(None, rows)),
              patch.object(dt, "measure", side_effect=frame), redirect_stderr(out), redirect_stdout(out)):
            fills, _ = dt.catchup(args, None, dict(utc=at(0), center=[16, 142]))
        self.assertEqual(out.getvalue(), "")
        return [fill["center"] for fill in fills]

    def test_official_points(self):
        points = [dict(utc=at(-12.25), lat=11, lon=131), dict(utc=at(-12), lat=12, lon=132),
                  dict(utc=at(-5.5), lat=13, lon=133)]
        for token in ("2630", "202629W", "SH072027"):
            with patch.object(hsd, "online_track", return_value=dict(points=points)) as fetch:
                self.assertEqual(self.guesses(token + "-Test"), [[12, 132], [13, 133]])
                fetch.assert_called_once_with(hsd.normalize_storm_number(token))

    def test_track_fallback(self):
        expected = [dt.interpolate_center([10, 130], [16, 142], f) for f in (1/3, 2/3)]
        with patch.object(hsd, "online_track") as fetch:
            fetch.side_effect = [OSError(), dt.HTTPException(), ValueError(),
                                 dict(points=[dict(utc=at(-5.4), lat=11, lon=132)])]
            for _ in range(4):
                self.assertEqual(self.guesses("2630-Test"), expected)
            self.assertEqual(fetch.call_count, 4)
        with patch.object(hsd, "online_track") as fetch, chdir(self.root):
            self.assertEqual(self.guesses("2630-Test", official=False), expected)
            self.assertEqual(self.guesses("2630-Test", start=-6), [])
            self.assertEqual(self.guesses("JMA-TD01"), expected)
            (self.root / "2630").touch()
            self.assertEqual(self.guesses("2630-Test"), expected)
            fetch.assert_not_called()

    def test_official_fallback_and_catchup(self):
        self.save(dict(utc=at(-12), center=[14, 140], FT=3., CI=3.))
        calls = []

        def measure(args, parser):
            calls.append(args.utc)
            if args.utc in (at(0), at(-6)):
                raise HTTPError("", 404, "", {}, None)
            return dict(utc=args.utc, center=args.center, pattern="curved", CF=3., png="test.png"), None

        with patch.object(dt, "measure", side_effect=measure), patch("builtins.input", side_effect=["1", "X", "s"]):
            report = self.cli("--interactive", "1")
        self.assertEqual(calls, [at(0), at(-1/6), at(-6), at(-6-1/6)])
        self.assertEqual(report["backfilled"], [at(-6)])
        self.assertEqual(Path(report["png"]), self.plots / "X/X_20251014_0600_B13_BD.png")
        rows = rules.load_history("X")[1]
        self.assertEqual([r["utc"] for r in rows], [at(-12), at(-6), at(0)])
        self.assertEqual(rows[-1]["inputs"]["image_utc"], at(-1/6))

    def scans(self, *hours):
        times = iter(hours)

        def download(utc, band, segments, cache):
            self.assertEqual(band, 13)
            when = next(times) if utc == "latest" else (rules.instant(utc)-SLOT)/rules.HOUR
            if isinstance(when, Exception):
                raise when
            return SLOT+when*rules.HOUR, ["frame"]

        self.enterContext(patch.object(hsd, "required_segments", return_value=[4]))
        self.enterContext(patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)))
        self.enterContext(patch.object(hsd, "sample", return_value=np.zeros((5, 5))))
        self.enterContext(patch.object(dt, "find_eye", return_value=[]))
        self.enterContext(patch.object(dt, "eye", return_value=None))
        self.enterContext(patch.object(dt, "classify", side_effect=lambda *a: dict(pattern="curved", CF=3.)))
        self.enterContext(patch.object(dt, "structure", return_value=None))
        return self.enterContext(patch.object(hsd, "download", side_effect=download))

    def test_track_center_and_timeline(self):
        self.path = self.root / "202529W.json"
        self.scans(4, 5, 6)
        for local, explicit, origin, hours in [
                (2, 1, [15, 140], 1), (4, 1, [15, 135], 1), (4, 5, [15, 142], 1)]:
            self.save(dict(utc=at(local-6), center=[15, 125], FT=3., CI=3.),
                      dict(utc=at(local), center=[15, 135], FT=3., CI=3.))
            result = self.cli("--track", "--storm", "202529W", "--no-auto-fix",
                              "--center", "15", "142", "--center-utc", at(explicit))
            x, y = hsd.local_xy(*result["input_center"], *origin)
            self.assertGreater(x, 0)
            self.assertAlmostEqual(np.hypot(x, y), hours*65)
            path = self.plots / "202529W/202529W_强度曲线.png"
            self.assertEqual(result["timeline_png"], str(path))
            self.assertTrue(path.is_file())
        self.assertEqual(Path(result["png"]), self.plots / "202529W/202529W_20251014_1200_B13_BD.png")

    def test_track_duplicate_skips_measurement(self):
        self.scans(1, 1)
        flags = ["--track", "--storm", "X", "--center", "15", "140", "--center-utc", at(0)]
        self.save(dict(utc=at(1), seeded=True, FT=3.))
        self.assertNotIn("timeline_png", self.cli(*flags, "--no-auto-fix"))
        before = self.path.read_bytes()
        with (patch.object(dt, "measure") as measure, patch.object(center_fix, "ascat_fix") as ascat,
              patch.object(center_fix, "microwave_fix") as mw, patch.object(center_fix, "vis_fix") as vis):
            self.assertEqual(self.cli(*flags), dict(storm="X", utc=at(1), skipped=True))
            for method in (measure, ascat, mw, vis):
                method.assert_not_called()
        self.assertEqual(before, self.path.read_bytes())

    def test_track_catchup_uses_actual_image_time(self):
        self.scans(7.5, 8, 8, 8, 49)
        for flags, fills in [([], []), ([], [at(6)]), (["--no-catchup"], []), (["--init"], []), ([], [])]:
            self.save(dict(utc=at(0), center=[15, 140], FT=3., CI=3.))
            result = self.cli("--track", "--storm", "X", "--no-auto-fix", *flags)
            self.assertEqual(result.get("backfilled", []), fills)
            self.assertEqual([r["utc"] for r in rules.load_history("X")[1]][1:-1], fills)

    def test_track_rechecks_history_after_download(self):
        def download(*args):
            self.save(dict(utc=at(0), center=[15, 140], FT=3., CI=3.))
            return SLOT, ["frame"]

        with (patch.object(hsd, "download", side_effect=download), patch.object(dt, "measure") as measure):
            result = self.cli("--track", "--storm", "X", "--center", "15", "140", "--center-utc", at(-1))
        self.assertTrue(result["skipped"])
        measure.assert_not_called()

    def test_watch_wait_refresh_and_interrupt(self):
        self.save(dict(utc=at(-6), center=[15, 130], FT=3., CI=3.),
                  dict(utc=at(0), center=[15, 140], FT=3., CI=3.))
        download = self.scans(1/6, 1/3, FileNotFoundError(), 1/3, .5, .5, 1)
        self.feed.side_effect = [OSError(), ValueError(), {}, dict(storms=[]), OSError(),
                                 dict(storms=[]), dict(storms=[dict(self.fix, id="X", utc=at(1))])]
        out, err = StringIO(), StringIO()
        argv = ["dt", "--watch", "--storm", "X", "--preview", "--no-auto-fix"]
        with (patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err),
              patch.object(dt.time, "sleep", side_effect=[None]*6+[KeyboardInterrupt()]) as sleep,
              patch.object(dt, "open_preview") as preview):
            self.assertEqual(dt.main(), 0)
        self.assertEqual((self.feed.call_count, download.call_count, sleep.call_count), (7, 7, 7))
        preview.assert_not_called()
        reports = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["utc"] for r in reports], [at(.5), at(1)])
        self.assertAlmostEqual(np.hypot(*hsd.local_xy(*reports[0]["input_center"], 15, 140)), 32.5)
        self.assertEqual(reports[1]["input_center"], self.fix["center"])
        self.assertIn("已归档 2 帧", err.getvalue())
        self.assertEqual(self.render.call_count, 2)

    def test_launcher_waits_for_watch_on_interrupt(self):
        with patch.object(subprocess, "Popen") as launch:
            child = launch.return_value.__enter__.return_value
            child.wait.side_effect = [KeyboardInterrupt(), 0]
            self.assertEqual(zhuifeng.run_dvorak(Namespace(auto_fix=None, no_preview=False), "1"), 0)
            self.assertEqual(child.wait.call_count, 2)

    def test_watch_first_scan_and_custom_id(self):
        self.scans(3, 3, 3+1/6)
        self.feed.side_effect = [dict(status="ok", storms=[self.fix]), OSError(), {},
                                 dict(storms=[dict(self.fix, utc=at(3+1/6), center=[16, 140])])]
        pause = Mock()
        loop = dt.watch
        with (patch("builtins.input", side_effect=["1", "X", "w 10 --no-auto-fix --init"]),
              patch.object(dt, "watch", side_effect=lambda *a: loop(*a, sleep=pause, max_cycles=3)),
              patch.object(sys, "argv", ["dt", "--interactive", "1", "--preview"]),
              patch.object(dt, "open_preview") as preview, redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            self.assertEqual(dt.main(), 0)
        preview.assert_not_called()
        self.assertEqual(pause.call_count, 2)
        rows = rules.load_history("X")[1]
        self.assertEqual([r["center"] for r in rows], [[15, 140], [16, 140]])
        self.assertEqual([r["inputs"]["init"] for r in rows], [True, False])

    def test_track_watch_validation(self):
        for mode in ("--track", "--watch"):
            with self.assertRaises(SystemExit):
                self.cli(mode)
            for flags in (["--replay", "2630"], ["--local", "file"], ["--live"], ["--rename", "X", "Y"],
                          ["--timeline", "X"], ["--dry-run"], ["--history-file", "file"], ["--band", "7"]):
                with self.assertRaises(SystemExit):
                    self.cli(mode, "--storm", "X", *flags)
        for invalid in ("0", "-10", "15", "1.5", "--track"):
            with self.assertRaises(SystemExit):
                self.cli("--watch", invalid, "--storm", "X")
        self.feed.assert_not_called()

    def test_live(self):
        self.save(dict(utc=at(-6), center=[15, 130], FT=3., CI=3.),
                  dict(utc=at(0), center=[15, 140], FT=3., CI=3.))
        self.md.write_bytes(b"unchanged")
        before = self.path.read_bytes(), self.md.read_bytes()
        with (patch.object(hsd, "download", return_value=(rules.instant(at(2)), ["image"])) as download,
              patch.object(hsd, "read_hsd", return_value=({"band_num": 13}, None)),
              patch.object(hsd, "sample", return_value=np.zeros((5, 5))),
              patch.object(dt, "find_eye", return_value=[]),
              patch.object(dt, "eye", return_value=None),
              patch.object(dt, "classify", return_value=dict(pattern="curved", CF=3.)),
              patch.object(dt, "structure", return_value=None),
              patch.object(rules, "_atomic_write") as write):
            report = self.cli("--live", "--storm", "X", "--utc", at(-6), "--no-auto-fix")
            self.assertEqual(download.call_args_list[0].args[0], "latest")
            self.assertEqual(Path(report["png"]), self.plots / "X" / "X_latest_B13_BD.png")
            self.assertAlmostEqual(np.hypot(*hsd.local_xy(*report["input_center"], 15, 140)), 130)
            self.assertIn("CI", report)
            output = self.root / "custom.png"
            report = self.cli("--live", "--storm", "X", "--center", "15", "140",
                              "--center-utc", at(1), "--output", str(output), "--no-auto-fix")
            self.assertAlmostEqual(np.hypot(*hsd.local_xy(*report["input_center"], 15, 140)), 65)
            self.assertEqual(Path(report["png"]), output)
            write.assert_not_called()
        self.assertEqual(before, (self.path.read_bytes(), self.md.read_bytes()))

    def test_rename(self):
        self.save(dict(seeded=True, FT=2.), dict(utc=at(0), FT=3., CI=3., mslp_koba_hpa=990,
                                                bulletin="SATFIX X test"))
        self.md.write_bytes(b"old")
        src = self.plots / "X"
        src.mkdir(parents=True)
        (src / "X_image.png").write_bytes(b"pixels")
        (src / "X_强度曲线.png").write_bytes(b"curve")
        (src / "notes").touch()
        with patch.object(rules, "_atomic_write", side_effect=OSError), self.assertRaises(OSError):
            dt.rename_storm("X", "Y")
        self.assertTrue((src / "X_image.png").exists())
        self.assertEqual((src / "X_强度曲线.png").read_bytes(), b"curve")
        with patch("builtins.input", side_effect=["X", "Y"]):
            summary = self.cli("--interactive", "4")
        self.assertEqual(summary, dict(old_storm="X", new_storm="Y", records_updated=1, renamed_files=2))
        self.assertFalse(any(p.exists() for p in (src, self.md, self.path)))
        self.assertEqual((self.plots / "Y/Y_image.png").read_bytes(), b"pixels")
        self.assertEqual((self.plots / "Y/Y_强度曲线.png").read_bytes(), b"curve")
        self.assertTrue((self.plots / "Y/notes").exists())
        rows = rules.load_history("Y")[1]
        self.assertEqual(rows[0], dict(seeded=True, FT=2.))
        self.assertEqual(rows[1]["bulletin"], "SATFIX Y test")
        self.assertEqual((self.root / "Y_报文.md").read_text(encoding="utf-8"), rules._timeline("Y", rows))
        self.render.assert_not_called()

    def test_rename_conflicts(self):
        self.save()
        for bad in ("X", "../x", ""):
            with self.assertRaises(ValueError):
                dt.rename_storm("X", bad)
        (self.root / "A.json").touch()
        (self.plots / "B").mkdir(parents=True)
        (self.root / "C_报文.md").touch()
        for name in "ABC":
            with self.assertRaises(FileExistsError):
                self.cli("--rename", "X", name)
        self.assertTrue(self.path.exists())

    def test_exclusions(self):
        for mode in (["--rename", "X", "Y"], ["--live", "--storm", "X"]):
            for flags in (["--replay", "2630"], ["--catchup"], ["--local", "file"],
                          ["--interactive", "1"]):
                with self.assertRaises(SystemExit):
                    self.cli(*mode, *flags)
        for args in ([], ["--storm", "X", "--init"], ["--rename", "X", "Y"]):
            with self.assertRaises(SystemExit):
                self.cli("--live", *args)
        self.save()
        alias = self.root / "alias.png"
        alias.hardlink_to(self.path)
        for output in (self.path, self.md, alias):
            with self.assertRaises(SystemExit):
                self.cli("--live", "--storm", "X", "--center", "15", "140", "--output", str(output))
