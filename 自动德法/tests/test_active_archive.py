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
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_plot as plot
import hsd_inputs as hsd
import dvorak_rules as rules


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
        self.enterContext(patch.object(hsd, "active_storms",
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
        for gap, enabled in [(7.5, False), (8, True), (48, True), (49, False)]:
            self.save(dict(utc=at(-gap), center=[15, 140]), dict(utc=at(0), seeded=True))
            options = self.menu()
            self.assertEqual(options[options.index("--utc")+1], at(0))
            self.assertEqual("--catchup" in options, enabled)
            self.assertNotIn("--catchup", self.menu("--no-catchup"))
            self.assertIn("--live", self.menu("L"))
        self.save(dict(utc=at(-1.5), center=[15, 140]))
        self.assertIn("--live", self.menu())
        self.assertIn("--auto-fix", self.menu())
        self.assertNotIn("--live", self.menu("R"))
        self.assertNotIn("--auto-fix", self.menu("R"))

    def test_archive_fix_options(self):
        for option, outer, enabled in [("", [], False), ("--auto-fix", [], True),
                                       ("", ["--auto-fix"], True), ("l --no-auto-fix", [], False)]:
            with (patch("builtins.input", side_effect=["1", "X", option]),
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

        with patch.object(dt, "measure", side_effect=measure), patch("builtins.input", side_effect=["1", "X", ""]):
            report = self.cli("--interactive", "1")
        self.assertEqual(calls, [at(0), at(-1/6), at(-6), at(-6-1/6)])
        self.assertEqual(report["backfilled"], [at(-6)])
        rows = rules.load_history("X")[1]
        self.assertEqual([r["utc"] for r in rows], [at(-12), at(-6), at(0)])
        self.assertEqual(rows[-1]["inputs"]["image_utc"], at(-1/6))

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
