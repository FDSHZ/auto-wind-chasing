from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import zhuifeng as launcher
import zhuifeng_common as desktop


class Desktop(unittest.TestCase):
    def test_windows_drag(self):
        text = r'"C:\台风 资料\一.DAT" D:\轨道\二.DAT.bz2 "\\host\共享 目录\三.DAT"'
        self.assertEqual(desktop.split_dragged_paths(text, "nt"),
                         [r"C:\台风 资料\一.DAT", r"D:\轨道\二.DAT.bz2", r"\\host\共享 目录\三.DAT"])
        with self.assertRaises(ValueError):
            desktop.split_dragged_paths(r'"C:\未结束', "nt")

    def test_posix_drag(self):
        text = r'''~/a\ b.h5 "目录 1/双引号" '目录 2/单引号' '''
        self.assertEqual(desktop.split_dragged_paths(text, "posix"),
                         [os.path.expanduser("~/a b.h5"), "目录 1/双引号", "目录 2/单引号"])

    def test_preview(self):
        path = Path("中文 图.png")
        for platform, viewer in (("darwin", "/usr/bin/open"), ("linux", "xdg-open"), ("win32", None)):
            with (self.subTest(platform=platform), patch.object(sys, "platform", platform),
                  patch.object(os, "startfile", create=True) as start, patch.object(subprocess, "run") as run):
                desktop.open_preview(path)
                if viewer:
                    run.assert_called_once_with([viewer, str(path)], check=True)
                    start.assert_not_called()
                    run.side_effect = subprocess.CalledProcessError(1, viewer)
                else:
                    start.assert_called_once_with(str(path))
                    run.assert_not_called()
                    start.side_effect = OSError()
                with redirect_stderr(StringIO()) as errors:
                    desktop.open_preview(path)
                self.assertIn(str(path), errors.getvalue())

    def test_font_override_and_fallback(self):
        with (patch.dict(os.environ, ZHUIFENG_FONT="我的字体.ttf", WINDIR=r"D:\Win"),
              patch.object(sys, "platform", "win32"), patch("PIL.ImageFont.truetype") as load):
            load.side_effect = [OSError(), "loaded"]
            self.assertEqual(desktop.font(14, True), "loaded")
            self.assertEqual([c.args[0] for c in load.call_args_list],
                             ["我的字体.ttf", r"D:\Win\Fonts\msyhbd.ttc"])
            self.assertEqual([name for name, _ in desktop.font_candidates()][1:4],
                             [r"D:\Win\Fonts\msyh.ttc", r"D:\Win\Fonts\msyhbd.ttc", r"D:\Win\Fonts\simhei.ttf"])
        with patch.object(sys, "platform", "linux"):
            names = dict(desktop.font_candidates())
            self.assertIn("NotoSansCJK-Regular.ttc", names)
            self.assertIn("wqy-zenhei.ttc", names)
        with patch.object(sys, "platform", "darwin"):
            self.assertIn("/System/Library/Fonts/PingFang.ttc", dict(desktop.font_candidates()))


class Menu(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(launcher, "MICROWAVE", self.folder))
        self.enterContext(patch.object(sys.stdin, "isatty", return_value=False))
        self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.preview = self.enterContext(patch.object(launcher, "open_preview"))
        self.run = self.enterContext(patch.object(subprocess, "run"))
        self.run.return_value.returncode = 0
        self.rendered = self.folder / "出图" / "rendered.png"
        self.run.return_value.stdout = json.dumps(dict(output_png=str(self.rendered)))

    def invoke(self, answers, *flags, status=0):
        with patch("builtins.input", side_effect=answers):
            self.assertEqual(launcher.main(list(flags)), status, self.errors.getvalue())
        return self.run.call_args.args[0] if self.run.called else []

    def test_missing_dependency_before_interaction(self):
        for module, package in (("numpy", "numpy"), ("PIL.Image", "Pillow"), ("h5py", "h5py")):
            with self.subTest(package=package), patch.dict(sys.modules, {module: None}):
                self.invoke([], status=1)
                self.assertIn(package, self.errors.getvalue())
                self.assertIn("pip install -r requirements.txt", self.errors.getvalue())
                self.assertNotIn("Traceback", self.errors.getvalue())
        with (patch.dict(sys.modules, {"numpy": None}),
              patch.object(sys.stdin, "isatty", return_value=True),
              patch("builtins.input", return_value="") as wait):
            self.assertEqual(launcher.main([]), 1)
            wait.assert_called_once_with("\n按回车结束…")
        self.run.assert_not_called()

    def test_empty_and_dvorak(self):
        self.invoke([""])
        self.invoke([""], "--dvorak")
        self.run.assert_not_called()
        cmd = self.invoke(["1", "3"], "--no-preview", "--no-auto-fix")
        self.assertEqual(cmd[2:], ["--no-auto-fix", "--print-bulletin", "--interactive", "3"])
        self.assertFalse((self.folder / "出图").exists())

    def test_both_demos(self):
        cmd = self.invoke(["2", ""])
        self.assertIn(str(launcher.SAMPLE), cmd)
        self.assertIn("native", cmd)
        self.assertIn("PCT", cmd)
        self.assertIn("93", cmd)
        self.assertNotIn("--auto-center", cmd)
        self.assertEqual(cmd[-2:], ["--out-dir", str(self.folder / "出图")])
        self.preview.assert_called_once_with(self.rendered)
        self.preview.reset_mock()
        cmd = self.invoke(["2"], "--microwave", "--no-preview")
        self.assertIn("comparison", cmd)
        self.assertIn("220", cmd)
        self.assertEqual(cmd[cmd.index("--range")+1:cmd.index("--layout")], ["125", "265"])
        self.preview.assert_not_called()
        cmd = self.invoke([], "--microwave", "--demo", "--comparison")
        self.assertIn("comparison", cmd)
        self.assertIn("-6.16", cmd)

    def test_storm_selection(self):
        row = dict(source="JTWC", id="12W", name="测试", utc="00Z", center=[-12, 153.2])
        self.run.side_effect = [
            subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(status="ok", storms=[row]))),
            subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(output_png=str(self.rendered)))),
        ]
        cmd = self.invoke(["1", "1", "", ""], "--microwave", "--sensor", "GMI")
        self.assertEqual(self.run.call_args_list[0].args[0][-1], "--list-storms")
        self.assertEqual(cmd[2:15], ["--nrt", "--sensor", "GMI", "--center", "-12", "153.2",
                                     "--storm-name", "12W 测试", "--band", "89", "--width-km", "120", "--auto-center"])
        self.assertNotIn("--channel", cmd)
        self.assertEqual(cmd[-2:], ["--out-dir", str(self.folder / "出图")])
        self.preview.assert_called_once_with(self.rendered)

    def test_no_storm_or_bad_index(self):
        row = dict(source="JMA", id="12", name="A", utc="00Z", center=[10, 130])
        for storms, choice in (([], ""), ([row], "0"), ([row], "x")):
            self.run.reset_mock()
            self.run.side_effect = None
            self.run.return_value.stdout = json.dumps(dict(status="ok", storms=storms))
            self.invoke(["1", choice], "--microwave", status=1)
            self.run.assert_called_once()
        self.preview.assert_not_called()

    def test_manual(self):
        cmd = self.invoke(["3", "-12 150", "", "", ""], "--microwave", "--no-auto-center")
        self.assertEqual(cmd[cmd.index("--width-km")+1], "120")
        self.assertIn("latest", cmd)
        self.assertNotIn("--auto-center", cmd)
        self.assertNotIn("--storm-name", cmd)
        self.assertEqual(cmd[-2:], ["--out-dir", str(self.folder / "出图")])
        cmd = self.invoke(["3", "15 135 2026-01-26T02:44Z", "91", "240", "In-fa"],
                          "--microwave", "--no-auto-center", "--auto-center")
        self.assertIn("2026-01-26T02:44Z", cmd)
        self.assertIn("--auto-center", cmd)
        self.assertEqual(cmd[cmd.index("--width-km")+1], "240")
        self.assertEqual(cmd[cmd.index("--storm-name")+1], "In-fa")

    def test_inline_and_separate_widths(self):
        path = self.folder / "宽图.h5"
        path.touch()
        for choice, extra, band, channel, width, flag in (
            ("89 / 91", [" w "], "89", None, "1000", "--smooth"),
            ("89 H", ["240"], "89", "H", "240", None),
            ("89H w", [], "89", "H", "1000", "--smooth"),
            ("91 V WIDE", [], "89", "V", "1000", "--smooth"),
            ("89 1000p", [], "89", None, "1000", "--no-smooth"),
            ("PCT 240S", [], "89", "PCT", "240", "--smooth"),
            ("37H 800", [], "37", "H", "800", None),
            ("37color", [""], "37", "COLOR", "500", None),
            ("37c", ["wide"], "37", "COLOR", "1000", "--smooth"),
            ("37c 500p", [], "37", "COLOR", "500", "--no-smooth"),
            ("37c w", [], "37", "COLOR", "1000", "--smooth"),
            ("37 color", ["600"], "37", "COLOR", "600", None),
            ("36RGB 全景", [], "37", "COLOR", "1000", "--smooth"),
            ("10 600", [], "10", "H", "600", None),
        ):
            with self.subTest(choice=choice):
                cmd = self.invoke(["3", "10 130", choice, *extra, "风暴"], "--microwave")
                self.assertEqual(cmd[cmd.index("--band")+1], band)
                self.assertEqual(cmd[cmd.index("--channel")+1] if "--channel" in cmd else None, channel)
                self.assertEqual(cmd[cmd.index("--width-km")+1], width)
                self.assertEqual(cmd[cmd.index("--storm-name")+1], "风暴")
                for opt in ("--smooth", "--no-smooth"):
                    self.assertEqual(opt in cmd, flag == opt)
        for answers, width, flag in (
            (["89H 全景"], "1000", "--smooth"),
            (["PCT", "", "240s"], "240", "--smooth"),
            (["91V 1000p"], "1000", "--no-smooth"),
            (["37H 800"], "800", None),
            (["37 color 500p"], "500", "--no-smooth"),
            (["36c", "w"], "1000", "--smooth"),
            (["89H 240", "2"], "240", None),
        ):
            cmd = self.invoke([str(path), "", *answers, "", "风暴"], "--microwave")
            self.assertEqual(cmd[cmd.index("--width-km")+1], width)
            self.assertEqual(cmd[cmd.index("--storm-name")+1], "风暴")
            if flag:
                self.assertIn(flag, cmd)

    def test_invalid_widths_and_styles(self):
        for raw in ("0", "-120", "0s", "NaN", "inf", "abc"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "正数"):
                launcher.microwave_width(89, 120, raw=raw)
        for band in (10, 37, 89):
            for raw in ("w", "全景", "240s", "1000p"):
                with self.subTest(band=band, raw=raw), self.assertRaisesRegex(ValueError, "单幅"):
                    launcher.microwave_width(band, 120, allow_smooth=band != 89, raw=raw)
        path = self.folder / "四联.h5"
        path.touch()
        cmd = self.invoke([str(path), "", "89H w", "", ""], "--microwave")
        self.assertEqual((cmd[cmd.index("--layout")+1], cmd[cmd.index("--width-km")+1]), ("native", "1000"))
        self.assertIn("--smooth", cmd)
        self.run.reset_mock()
        self.invoke([str(path), "", "89H", "2", "w"], "--microwave", status=1)
        self.run.assert_not_called()
        self.assertIn("四联", self.errors.getvalue())

    def test_local(self):
        path = self.folder / "一个 文件.h5"
        path.touch()
        for suffix in ("固定", "lock"):
            cmd = self.invoke([f'"{path}"', "", "", "2", "", "", f"-12 130 {suffix}", "观测"],
                              "--microwave")
            self.assertEqual(cmd[2:13], [str(path.resolve()), "--sensor", "auto", "--width-km", "220",
                                         "--channel", "H", "--storm-name", "观测", "--center", "-12"])
            self.assertIn("comparison", cmd)
            self.assertNotIn("--auto-center", cmd)
            self.assertNotIn("--label", cmd)
        cmd = self.invoke([str(path), "", "", "v", "140", ""], "--microwave", "--sensor", "F18",
                          "--center", "12", "-130")
        for value in ("native", "F18", "V", "140", "-130", "--auto-center"):
            self.assertIn(value, cmd)
        self.assertNotIn("--storm-name", cmd)
        self.assertNotIn("--label", cmd)

    def test_low_band_menus(self):
        path = self.folder / "观测.h5"
        path.touch()
        row = dict(source="JMA", id="12", name="A", utc="00Z", center=[10, 130])
        colors = ("37color", "37 c", "37rgb", "36COLOR", "36c")
        for choice in ("10", "10H", "10.65", "10.7", "10.85h", "36", "36H", "36.5", "36.64", "36.75H", "37", "37 h", *colors):
            band, width = ("10", "600") if choice.startswith("10") else ("37", "500")
            channel = "COLOR" if choice in colors else "H"
            for answers in ([str(path), "", choice, "", "", ""], ["1", "1", choice, ""],
                            ["3", "10 130", choice, "", ""]):
                with self.subTest(answers=answers):
                    if answers[0] == "1":
                        self.run.side_effect = [
                            subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(status="ok", storms=[row]))),
                            subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(output_png=str(self.rendered)))),
                        ]
                    else:
                        self.run.side_effect = None
                        self.run.return_value.stdout = json.dumps(dict(output_png=str(self.rendered)))
                    cmd = self.invoke(answers, "--microwave", "--comparison")
                    self.assertIn("--auto-center", cmd)
                    self.assertEqual(cmd[-2:], ["--out-dir", str(self.folder / "出图")])
                    for flag, value in (("--band", band), ("--layout", "native"), ("--channel", channel)):
                        self.assertEqual(cmd[cmd.index(flag)+1], value)
                    self.assertEqual(cmd[cmd.index("--width-km")+1], width)

        for bad in ("37V", "37PCT", "10v", "10 pct", "36.75V", "10.85PCT"):
            with self.subTest(bad=bad):
                self.run.side_effect = None
                self.run.reset_mock()
                self.invoke(["3", "10 130", bad], "--microwave", status=1)
                self.assertIn("仅支持 H 极化", self.errors.getvalue())
                self.run.assert_not_called()

    def test_high_band_polarization_menus(self):
        path = self.folder / "高频.h5"
        path.touch()
        row = dict(source="JTWC", id="12W", name="A", utc="00Z", center=[10, 130])
        cases = (
            ("89H", "H"), ("91 h", "H"), ("89/91H", "H"), ("h", "H"),
            ("89V", "V"), ("91V", "V"), ("89/91 v", "V"), ("V", "V"),
            ("89PCT", "PCT"), ("91 pct", "PCT"), ("89/91PCT", "PCT"), ("pct", "PCT"),
        )
        for choice, channel in cases:
            with self.subTest(choice=choice):
                self.run.side_effect = [
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(status="ok", storms=[row]))),
                    subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(output_png=str(self.rendered)))),
                ]
                cmd1 = self.invoke(["1", "1", choice, "w"], "--microwave")
                self.assertEqual(cmd1[cmd1.index("--width-km")+1], "1000")
                self.assertIn("--smooth", cmd1)
                self.assertEqual(cmd1[cmd1.index("--band")+1], "89")
                self.assertEqual(cmd1[cmd1.index("--channel")+1], channel)

                self.run.side_effect = None
                self.run.return_value.stdout = json.dumps(dict(output_png=str(self.rendered)))
                cmd3 = self.invoke(["3", "10 130", choice, "", ""], "--microwave")
                self.assertEqual(cmd3[cmd3.index("--band")+1], "89")
                self.assertEqual(cmd3[cmd3.index("--channel")+1], channel)

        # Local drag with explicit high-band polarization keeps layout & width prompts, skips channel prompt.
        for choice, layout_ans, layout, width, channel in (
            ("89H", "", "native", "100", "H"),
            ("91V", "2", "comparison", "220", "V"),
            ("PCT", "", "native", "100", "PCT"),
        ):
            with self.subTest(local_choice=choice, layout=layout):
                self.run.side_effect = None
                self.run.return_value.stdout = json.dumps(dict(output_png=str(self.rendered)))
                cmd = self.invoke([str(path), "", choice, layout_ans, "", "", ""], "--microwave")
                self.assertEqual(cmd[cmd.index("--layout")+1], layout)
                self.assertEqual(cmd[cmd.index("--width-km")+1], width)
                self.assertEqual(cmd[cmd.index("--channel")+1], channel)
                self.assertNotIn("--band", cmd)
        for reply, channel in (("89h", "H"), ("91 v", "V"), ("89/91PCT", "PCT")):
            with self.subTest(local_reply=reply):
                self.run.side_effect = None
                self.run.return_value.stdout = json.dumps(dict(output_png=str(self.rendered)))
                cmd = self.invoke([str(path), "", "", "", reply, "", "", ""], "--microwave")
                self.assertEqual(cmd[cmd.index("--channel")+1], channel)
        for bad in ("37H", "invalid", "89"):
            with self.subTest(bad_channel=bad):
                self.run.reset_mock()
                self.invoke([str(path), "", "", "", bad], "--microwave", status=1)
                self.run.assert_not_called()
                self.assertIn("通道请选择 H、V 或 PCT。", self.errors.getvalue())

    def listing(self, count=3, source="NOAA TC PRIMED"):
        start, end = "2024-10-29T00:00:00Z", "2024-10-30T00:00:00Z"
        rows = [dict(utc=start, sensor="gmi", name=f"{i}.nc", source=source) for i in range(1, count+1)]
        data = dict(storm="Test", start=start, end=end, overpasses=rows, track={"storm": "Test"})
        return subprocess.CompletedProcess([], 0, json.dumps(data))

    def test_multi_specs_online_and_preset_widths(self):
        for raw, eye in ((" ALL ", "120"), ("套图", "120"), ("all 240", "240"), ("套图 240", "240")):
            cmd = self.invoke(["3", "12 130", raw, ""], "--microwave", "--comparison")
            self.assertEqual(cmd[cmd.index("--specs")+1:cmd.index("--auto-center")], [
                f"89PCT:{eye}", f"89H:{eye}", "89PCT:1000s", "89H:1000s", "37COLOR:500", "10H:600"])
            self.assertEqual(cmd[cmd.index("--anchor-band")+1], "89")
            self.assertIn("native", cmd)
        cmd = self.invoke(["3", "12 130", "89H 240，PCT w, 89/91, 37c 600, 10H", ""], "--microwave")
        self.assertEqual(cmd[cmd.index("--specs")+1:cmd.index("--auto-center")],
                         ["89H:240", "89PCT:1000s", "89PCT:120", "37COLOR:600", "10H:600"])
        self.assertEqual(cmd[cmd.index("--anchor-band")+1], "10")
        self.run.reset_mock()
        for raw in ("all 0", "套图 nan", "all inf", "套图 1401", "all 240p", "89, 10H w", "89H,,37c"):
            self.invoke(["3", "12 130", raw], "--microwave", status=1)
        self.run.assert_not_called()

    def test_ranges_dedup_and_confirmation(self):
        for raw, expected in (("1-2", [1, 2]), ("1, 3", [1, 3]), ("3，1-2, 1", [1, 2, 3]),
                              ("ALL", [1, 2, 3]), ("全部", [1, 2, 3])):
            self.assertEqual(launcher.overpass_indices(raw, 3), expected)
        for raw in ("0", "1,4", "2-1", "1-", "1,,2"):
            with self.assertRaises(ValueError):
                launcher.overpass_indices(raw, 3)
        self.run.return_value.stdout = self.listing(7, "PPS Research").stdout
        with patch("builtins.input", side_effect=["4", "2420", "", "all", ""]) as ask:
            self.assertEqual(launcher.main(["--microwave"]), 0)
            self.assertIn("y/N", ask.call_args.args[0])
        self.run.assert_called_once()
        rows = json.loads(self.run.return_value.stdout)["overpasses"]
        with patch("builtins.input", return_value="Y") as ask:
            self.assertEqual(len(launcher.selected_overpasses(rows, "all")), 7)
            ask.assert_called_once()
        with patch.object(Path, "is_file", side_effect=[True] + [False]*6), patch("builtins.input") as ask:
            self.assertEqual(len(launcher.selected_overpasses(rows, "all")), 7)
            self.assertEqual(len(launcher.selected_overpasses(json.loads(self.listing(7).stdout)["overpasses"], "all")), 7)
            ask.assert_not_called()

    def test_multiple_orbits_continue_without_preview(self):
        out_a = self.folder / "出图" / "Test" / "20241029_1200Z" / "a.png"
        out_b = self.folder / "出图" / "Test" / "20241029_1800Z" / "b.png"
        self.run.side_effect = [
            self.listing(),
            subprocess.CompletedProcess([], 0, json.dumps(dict(output_png=str(out_a)))),
            subprocess.CompletedProcess([], 1),
            subprocess.CompletedProcess([], 0, json.dumps(dict(output_png=str(out_b)))),
        ]
        with redirect_stdout(StringIO()) as body:
            self.invoke(["4", "2420", "", "3,1-2", "89H w"], "--microwave")
        self.assertIn("[1/3] 正在处理", body.getvalue())
        self.assertIn("[3/3] 正在处理", body.getvalue())
        self.assertIn(f"成功 2 张，跳过 1 项，保存目录 {self.folder / '出图' / 'Test'}", body.getvalue())
        self.assertIn("[跳过 2/3]", self.errors.getvalue())
        commands = [c.args[0] for c in self.run.call_args_list[1:]]
        self.assertEqual([c[c.index("--overpass")+1] for c in commands], ["1.nc", "2.nc", "3.nc"])
        self.preview.assert_not_called()

    def test_same_orbit_summary_directory_stays_on_timestamp_subdir(self):
        orbit_dir = self.folder / "出图" / "Test" / "20241029_1200Z"
        self.run.return_value.stdout = json.dumps(dict(
            outputs=[], output_pngs=[str(orbit_dir / "a.png"), str(orbit_dir / "a_全景.png")], skipped=[]))
        with redirect_stdout(StringIO()) as body:
            self.invoke(["3", "10 130", "89H, 89H w", ""], "--microwave")
        self.assertIn(f"成功 2 张，跳过 0 项，保存目录 {orbit_dir}", body.getvalue())

    def test_drag_many_once_and_preview_by_final_count(self):
        paths = [self.folder/"A 1.h5", self.folder/"B 2.h5"]
        entry = " ".join(f'"{p}"' for p in paths)
        paths[0].touch()
        self.invoke([entry], "--microwave", status=1)
        self.run.assert_not_called()
        paths[1].touch()
        self.invoke([entry, "", "套图", "12 130 固定", "A"], "--microwave")
        self.assertEqual(self.run.call_count, 2)
        for path, call in zip(paths, self.run.call_args_list):
            cmd = call.args[0]
            self.assertEqual(cmd[2], str(path.resolve()))
            self.assertIn("89PCT:100", cmd)
            self.assertNotIn("--auto-center", cmd)
            self.assertIn("native", cmd)
        self.preview.assert_not_called()
        self.run.side_effect = [OSError("broken"), self.run.return_value]
        self.invoke([entry, "", "89,37c", "", ""], "--microwave")
        self.assertIn("[跳过 1/2]", self.errors.getvalue())
        self.preview.assert_called_once_with(self.rendered)

    def test_same_orbit_preview_count(self):
        for count in (2, 1):
            self.run.return_value.stdout = json.dumps(dict(outputs=[], output_pngs=["one", "two"][:count],
                                                           skipped=[{"spec": "10H"}]))
            self.invoke(["3", "10 130", "89H, 37c, 10H", ""], "--microwave")
            self.assertEqual(self.preview.call_count, int(count == 1))

    def test_tty_history_reuses_listing_and_track(self):
        ok = self.run.return_value
        self.run.side_effect = [self.listing(), ok, ok, ok]
        answers = ["4", "2420", "", "", "", "0", "", "1", "89H w", "2", "37c 500",
                   "2024-10-29T01:00Z", "all", "B", ""]
        with (patch.object(sys.stdin, "isatty", return_value=True),
              patch("builtins.input", side_effect=answers) as ask):
            self.assertEqual(launcher.main(["--microwave"]), 0)
            self.assertIn("直接回车或输入 q 退出", ask.call_args.args[0])
        self.assertEqual(sum("--list-overpasses" in c.args[0] for c in self.run.call_args_list), 1)
        self.assertEqual(self.run.call_count, 4)
        for call in self.run.call_args_list[1:]:
            self.assertIn("--track-stdin", call.args[0])
            self.assertEqual(json.loads(call.kwargs["input"]), {"storm": "Test"})
        self.assertIn("过境序号", self.errors.getvalue())

    def test_tty_quit_and_demo_rounds(self):
        with patch.object(sys.stdin, "isatty", return_value=True):
            self.invoke(["q"], "--microwave")
            self.run.assert_not_called()
            self.invoke(["", "2", "D", "Q"], "--microwave")
            self.assertEqual([c.args[0][c.args[0].index("--layout")+1] for c in self.run.call_args_list],
                             ["native", "comparison", "native"])
            self.run.side_effect = [self.listing()]
            self.invoke(["4", "2420", "", "Q"], "--microwave")
            self.invoke([EOFError()], "--microwave")

    def test_failures_skip_preview(self):
        self.invoke(["3", "12"], "--microwave", status=1)
        self.invoke(["missing.h5"], "--microwave", status=1)
        self.run.assert_not_called()
        self.run.return_value.returncode = 2
        self.invoke([], "--microwave", "--demo", status=2)
        self.preview.assert_not_called()


class Shell(unittest.TestCase):
    @unittest.skipUnless(shutil.which("zsh"), "需要 zsh")
    def test_lookup_and_forwarding(self):
        folder = Path(self.enterContext(TemporaryDirectory())).resolve() / "路径 空格"
        env = dict(os.environ, PATH=str(folder), VIRTUAL_ENV=str(folder / "virtual"),
                   CONDA_PREFIX=str(folder / "conda"), ZHUIFENG_PYTHON=str(folder / "override"))
        candidates = ["override", "virtual/bin/python", "conda/bin/python", "python3", "python"]
        for name in candidates:
            stub = folder / name
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.write_text('#!/bin/zsh\nprint -rl -- "$0" "$@"\n', encoding="utf-8")
            stub.chmod(0o755)
        shutil.copy2(ROOT / "自动追风.command", folder)
        for name in candidates:
            result = subprocess.run([str(folder / "自动追风.command"), "--sensor", "a b"], env=env,
                                    capture_output=True, encoding="utf-8", check=True)
            self.assertEqual(result.stdout.splitlines(), [str(folder / name), str(folder / "zhuifeng.py"),
                                                          "--sensor", "a b"])
            (folder / name).unlink()
        for module, flag in (("自动德法", "--dvorak"), ("微波制图", "--microwave")):
            result = subprocess.run([str(ROOT / module / (module + ".command")), "--no-preview"],
                                    env=dict(env, ZHUIFENG_PYTHON=sys.executable), input="\n" if flag == "--dvorak" else "",
                                    capture_output=True, encoding="utf-8", check=True)
            self.assertIn("直接回车退出" if flag == "--dvorak" else "89 / 91 GHz", result.stderr + result.stdout)

    def test_windows_lookup_order(self):
        script = (ROOT / "自动追风.bat").read_text(encoding="utf-8")
        keys = ["%ZHUIFENG_PYTHON%", "%VIRTUAL_ENV%", "%CONDA_PREFIX%", r"%~dp0.venv\Scripts\python.exe",
                "py -3", "python3.exe", " python.exe"]
        positions = [script.index(key) for key in keys]
        self.assertEqual(positions, sorted(positions))

    @unittest.skipUnless(os.name == "nt", "需要 Windows cmd")
    def test_windows_entry(self):
        result = subprocess.run(["cmd.exe", "/d", "/c", "自动追风.bat", "--dvorak"], cwd=ROOT,
                                env=dict(os.environ, ZHUIFENG_PYTHON=sys.executable), input="\n",
                                capture_output=True, encoding="utf-8", timeout=10, check=True)
        self.assertIn("直接回车退出", result.stderr)
