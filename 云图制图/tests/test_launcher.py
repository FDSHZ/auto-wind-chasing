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

import zhuifeng as launcher
from 云图制图 import cloud_h5 as h5, cloud_inputs as ci, cloud_specs
from 云图制图.tests.test_h5_satellites import agri, ami
from 云图制图.tests.test_inputs import DAY, OfflineTest


def reply(**data):
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(data, ensure_ascii=False))


class Menu(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=ci.ROOT)))
        self.enterContext(patch.object(launcher, "CLOUD", self.root))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.preview = self.enterContext(patch.object(launcher, "open_preview"))
        # 隔离依赖自检，避免首次加载 h5py 的系统探测也被计作制图调用。
        self.enterContext(patch.object(launcher, "import_module"))
        self.run = self.enterContext(patch.object(subprocess, "run"))
        self.folder = self.root / "出图" / "风暴"
        self.png = self.folder / "0600Z" / "BD.png"
        self.ok = reply(output_pngs=[str(self.png)], skipped=[])
        self.run.return_value = self.ok

    def invoke(self, answers, *flags, tty=False, status=0):
        with (patch.object(sys.stdin, "isatty", return_value=tty),
              patch("builtins.input", side_effect=answers) as ask):
            self.assertEqual(launcher.main(list(flags)), status, self.err.getvalue())
        self.prompts = [c.args[0] for c in ask.call_args_list]
        return self.run.call_args.args[0] if self.run.called else []

    def test_main_and_active(self):
        row = dict(source="JTWC", id="12W", name="风暴", utc="06Z", center=[12, 135])
        self.run.side_effect = [reply(status="ok", storms=[row]), self.ok]
        cmd = self.invoke(["3", "1", "1", ""])
        self.assertEqual(self.prompts[0], "1 自动德法 / 2 微波制图 / 3 云图制图 / 4 暖心测压（直接回车退出）：")
        self.assertIn("1 JTWC 12W 风暴 06Z 12 135", self.out.getvalue())
        self.assertEqual(self.run.call_args_list[0].args[0][1:],
                         [str(self.root / "cloud_hd.py"), "--sat", "himawari", "--list-storms"])
        self.assertEqual(cmd[cmd.index("--sat")+1], "himawari")
        self.assertEqual(cmd[cmd.index("--center")+1:cmd.index("--center")+3], ["12", "135"])
        self.assertEqual(cmd[cmd.index("--storm-name")+1], "12W 风暴")
        self.assertEqual(cmd[cmd.index("--specs")+1], "all")
        for flag in ("--json", "--no-preview", "latest"):
            self.assertIn(flag, cmd)
        self.preview.assert_called_once_with(self.png)
        self.assertIn(str(self.png), self.out.getvalue())

    def test_explicit_sat_active_and_render(self):
        row = dict(source="JTWC", id="01A", name="风暴", utc="06Z", center=[0, 52])
        for sat in ("gk2a", "auto"):
            self.run.reset_mock()
            self.run.side_effect = [reply(status="ok", storms=[row]), self.ok]
            self.invoke(["1", "1", "BD"], "--cloud", "--sat", sat)
            self.assertIn(f"当前在线卫星：{sat}", self.prompts[0])
            for call in self.run.call_args_list:
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("--sat")+1], sat)

    def test_switch_sat_in_session(self):
        answers = []
        for switch in ("S", "s", "s", "s gk2a", "S AUTO", "s himawari"):
            answers.extend([switch, "3", "12 135", "BD", ""])
        self.invoke([*answers, "q"], "--cloud", tty=True)
        cmds = [call.args[0] for call in self.run.call_args_list]
        self.assertEqual([cmd[cmd.index("--sat")+1] for cmd in cmds],
                         ["gk2a", "auto", "himawari"] * 2)
        self.assertIn("输入 s 切换在线卫星", self.prompts[0])
        self.assertIn("当前在线卫星：gk2a（GK-2A）", self.prompts[1])
        self.assertIn("已切换至 auto（自动择优）", self.out.getvalue())

    def test_manual_single_and_latest(self):
        stamp = "2026-10-29T06:00Z"
        cmd = self.invoke(["3", f"-12 135 {stamp}", "BD e，OTT wide, AWV 1600", "风暴"],
                          "--cloud", "--no-coast", "--no-target", "--no-preview")
        for word in ("-12", "135", stamp, "风暴", "--no-coast", "--no-target", "BD e，OTT wide, AWV 1600"):
            self.assertIn(word, cmd)
        self.preview.assert_not_called()
        cmd = self.invoke(["3", "12 135", "套图 400", ""], "--cloud")
        self.assertIn("latest", cmd)
        self.assertNotIn("--storm-name", cmd)

    def test_invalid_input_never_renders(self):
        self.invoke(["5"], status=1)
        self.assertIn("请选择 1、2、3 或 4。", self.err.getvalue())
        for answers in (["3", "12 135", "BD 99"], ["3", "12 135 2026-10-29T06:00Z~07:00Z@1.1m"],
                        [str(self.root / "missing.DAT")]):
            self.invoke(answers, "--cloud", status=1)
        self.run.assert_not_called()
        self.preview.assert_not_called()

    def test_range_and_uncached_threshold(self):
        span = "2026-10-29T06:00Z..18:00Z@1h"
        answers = ["3", "12 135 " + span, "BD", ""]
        self.invoke([*answers, ""], "--cloud")
        self.assertEqual(self.prompts[-1], "需拉取 13 个未缓存时次，继续？[y/N] ")
        self.assertIn("取消", self.out.getvalue())
        self.run.assert_not_called()
        self.assertIn(span, self.invoke([*answers, "Y"], "--cloud"))
        cache = self.root / "缓存"
        cache.mkdir()
        (cache / ci.filename(cloud_specs.parse_utc("2026-10-29T06:00Z"), 13, "FLDK")).touch()
        self.assertIn(span, self.invoke(answers, "--cloud"))
        self.assertFalse(any("y/N" in prompt for prompt in self.prompts))

    def test_gk_two_minute_range_and_cache(self):
        span = "2026-10-29T03:00Z~03:24Z@2m"
        # 此图心只落在 GK-2A 圆盘内，不能沿用葵花的路径筛选。
        answers = ["3", "0 52 " + span, "BD", ""]
        flags = ("--cloud", "--sat", "gk2a")
        self.invoke([*answers, "n"], *flags)
        self.assertIn("@2m", self.prompts[1])
        self.assertEqual(self.prompts[-1], "需拉取 13 个未缓存时次，继续？[y/N] ")
        self.run.assert_not_called()
        cmd = self.invoke([*answers, "y"], *flags)
        self.assertEqual(cmd[cmd.index("--utc")+1], span)
        self.assertEqual(cmd[cmd.index("--sat")+1], "gk2a")
        cache = self.root / "缓存"
        cache.mkdir()
        (cache / h5.filename(DAY, "IR105", "FD")).touch()
        for sat in ("gk2a", "auto"):
            self.assertIn(span, self.invoke(answers, "--cloud", "--sat", sat))
            self.assertFalse(any("y/N" in prompt for prompt in self.prompts))

    def test_history_reuses_track_then_back(self):
        path = self.root / "本地 路径.txt"
        path.touch()
        start, end = "2026-10-29T06:00Z", "2026-10-29T18:00Z"
        track = dict(storm="风暴", points=[dict(utc=start, lat=12, lon=130), dict(utc=end, lat=15, lon=133)])
        info = reply(storm="风暴", start_utc=start, end_utc=end, disk_start_utc=start, disk_end_utc=end,
                     example_utc="2026-10-29T12:00Z", track=track)
        self.run.side_effect = [info, self.ok, self.ok]
        span = start + "~18:00Z@1h"
        self.invoke(["4", f'"{path}"', start, "BD", span, "all", "y", "B", ""],
                    "--cloud", "--sat", "auto", tty=True)
        inspect, single, batch = self.run.call_args_list
        self.assertEqual(inspect.args[0][2:], ["--sat", "auto", "--storm", str(path), "--inspect-track"])
        self.assertIn("@2m", self.prompts[2])
        self.assertIn("风暴  路径 UTC", self.out.getvalue())
        self.assertIn(f"卫星可视圆盘内可用 UTC {start} 至 {end}", self.out.getvalue())
        self.assertIn("2026-10-29T12:00Z", self.out.getvalue())
        for call, utc in ((single, start), (batch, span)):
            self.assertEqual(call.args[0][call.args[0].index("--sat")+1], "auto")
            self.assertIn("--track-stdin", call.args[0])
            self.assertIn(utc, call.args[0])
            self.assertNotIn("--storm", call.args[0])
            self.assertEqual(json.loads(call.kwargs["input"]), track)
        self.assertIn("直接回车或输入 q 退出", self.prompts[-1])
        self.run.side_effect = [info]
        self.invoke(["4", "2420", "q"], "--cloud", tty=True)
        self.assertIn("2420", self.run.call_args.args[0])

    def test_drag_files_or_directory(self):
        paths = [self.root / name for name in ("红外 分段.DAT.bz2", "可见光.DAT", "韩国 云图.nc",
                                               "风云.HDF", "快扫.NC", "风云.hdf")]
        for p in paths:
            p.touch()
        for group in ([paths[0]], paths[:2], [paths[2]], [paths[3]], paths, [self.root]):
            self.run.reset_mock()
            entry = " ".join(f'"{p}"' for p in group)
            cmd = self.invoke([entry, "VIS 500, BD", "12 135", "风暴"], "--cloud")
            self.assertEqual(self.run.call_count, 1)
            self.assertEqual(cmd[2:2+len(group)], list(map(str, group)))
            self.assertNotIn("--utc", cmd)
            self.assertIn("风暴", cmd)

    def test_summary_suppresses_preview(self):
        other = self.folder / "0700Z" / "BD.png"
        for outputs, skipped, parent in (([self.png, other], [], self.folder), ([self.png], ["跳过"], self.png.parent)):
            self.run.return_value = reply(output_pngs=list(map(str, outputs)), skipped=skipped)
            self.invoke(["3", "12 135 2026-10-29T06:00Z~07:00Z@30m", "", ""], "--cloud")
            self.assertIn(f"成功 {len(outputs)} 张，跳过 {len(skipped)} 项，保存目录 {parent}", self.out.getvalue())
        self.preview.assert_not_called()

    def test_error_then_quit(self):
        self.run.return_value = subprocess.CompletedProcess([], 1, json.dumps(dict(error="下载失败")))
        self.invoke(["3", "12 135", "", "", "Q"], "--cloud", tty=True)
        self.assertIn("下载失败", self.err.getvalue())
        self.preview.assert_not_called()


class LocalIntegration(OfflineTest):
    def test_local_ami_and_agri_subprocess(self):
        output = self.root / "本地 出图"
        command = [sys.executable, str(ci.ROOT / "cloud_hd.py"), "--out-dir", str(output)]
        options = launcher.argparse.Namespace(no_target=False, no_coast=True, no_preview=True)
        for path, center, sat in ((ami(self.root), "0 128.2", "GK2A"),
                                  (agri(self.root), "0 104.7", "FY4A")):
            with self.subTest(sat=sat), redirect_stdout(StringIO()), \
                 patch("builtins.input", side_effect=["BD 100", center, "风暴"]):
                self.assertEqual(launcher.cloud_round(command, options, f'"{path}"'), 0)
                self.assertTrue((output / f"风暴/20261029_0300Z/风暴_20261029_0300Z_BD_{sat}_特写.png").is_file())

    def test_local_subprocess(self):
        source = self.root / "本地 分段"
        source.mkdir()
        file = self.write(ci.filename(DAY, 13, "FLDK"), band=13)
        file.rename(source / file.name)
        output = self.root / "测试 出图"
        command = [sys.executable, str(ci.ROOT / "cloud_hd.py"), "--out-dir", str(output)]
        options = launcher.argparse.Namespace(no_target=False, no_coast=True, no_preview=False)
        with (patch("builtins.input", side_effect=["BD 100，VIS 100", "0 140.7", "风暴"]),
              patch.object(launcher, "open_preview") as preview, redirect_stdout(StringIO()) as body):
            self.assertEqual(launcher.cloud_round(command, options, f'"{source}"'), 0)
        self.assertTrue((output / "风暴/20261029_0300Z/风暴_20261029_0300Z_BD_H09_特写.png").is_file())
        self.assertIn("成功 1 张，跳过 1 项", body.getvalue())
        preview.assert_not_called()


class Shell(unittest.TestCase):
    @unittest.skipUnless(shutil.which("zsh"), "需要 zsh")
    def test_cloud_forwarding(self):
        script = ci.ROOT / "云图制图.command"
        self.assertTrue(os.access(script, os.X_OK))
        folder = Path(self.enterContext(TemporaryDirectory(dir=ci.ROOT)))
        stub = folder / "测试 解释器"
        stub.write_text('#!/bin/zsh\nprint -rl -- "$@"\n', encoding="utf-8")
        stub.chmod(0o755)
        result = subprocess.run([str(script), "--no-preview", "a b"], capture_output=True, check=True,
                                env=dict(os.environ, ZHUIFENG_PYTHON=str(stub)), encoding="utf-8")
        self.assertEqual(result.stdout.splitlines(), [str(launcher.ROOT / "zhuifeng.py"), "--cloud",
                                                      "--no-preview", "a b"])
