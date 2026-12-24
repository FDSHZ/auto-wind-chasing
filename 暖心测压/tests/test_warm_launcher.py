from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import zhuifeng as z
from 暖心测压 import wc_inputs as w
from 暖心测压.tests.test_bridge import models


def result(**data):
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(data))


class Menu(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=w.ROOT)))
        self.enterContext(patch.object(z, "WARM_CORE", self.folder))
        self.enterContext(patch.object(z, "import_module"))
        self.run = self.enterContext(patch.object(subprocess, "run", return_value=result()))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.track = dict(storm="风暴", points=[
            dict(utc=f"2024-08-01T0{h}:00Z", lat=0, lon=140) for h in (3, 6)])
        self.info = result(**w.inspect_track(self.track))

    def ready(self, *, legacy=False):
        path = self.folder / "权重"
        path.mkdir(exist_ok=True)
        models(path, "lat" if legacy else "m2", legacy=legacy)

    def invoke(self, answers, *flags, status=0, tty=False):
        with (patch.object(sys.stdin, "isatty", return_value=tty),
              patch("builtins.input", side_effect=answers) as ask):
            self.assertEqual(z.main(list(flags)), status, self.err.getvalue())
        self.prompts = [call.args[0] for call in ask.call_args_list]
        return self.run.call_args.args[0] if self.run.called else []

    def test_init_and_missing(self):
        self.invoke([], "--warm-core", "--offline", status=1)
        self.assertIn("--init-weights", self.err.getvalue())
        self.invoke(["4", "n"])
        self.assertIn("weights-v2", self.prompts[-1])
        self.assertIn("--from-dir", self.prompts[-1])
        self.run.assert_not_called()
        cmd = self.invoke(["", "q"], "--warm-core")
        self.assertIn("--init-weights", cmd)
        self.assertEqual(cmd[cmd.index("--model-set")+1], "m2")
        cmd = self.invoke([], "--warm-core", "--init-weights", "--offline", "--model-set", "v1")
        for arg in ("--offline", "--init-weights", "v1"):
            self.assertIn(arg, cmd)

    def test_from_dir_and_prompts(self):
        folder = str(self.folder / "离线 权重")
        for kind in ("m2", "m3"):
            cmd = self.invoke([], "--warm-core", "--model-set", kind, "--init-weights",
                              "--offline", "--from-dir", folder)
            self.assertEqual(cmd[cmd.index("--from-dir")+1], folder)
            self.assertIn(kind, cmd)
            self.assertIn("--offline", cmd)
            self.assertIn("--init-weights", cmd)
        self.run.reset_mock()
        self.invoke([], "--warm-core", "--from-dir", folder, status=1)
        for kind in ("v1", "lat"):
            self.invoke(["n"], "--warm-core", "--model-set", kind)
            self.assertIn("160 MB", self.prompts[-1])
            self.assertEqual("派生" in self.prompts[-1], kind == "lat")
        self.run.assert_not_called()

    def test_legacy_rebuild_and_force(self):
        self.ready(legacy=True)
        self.invoke([], "--warm-core", "--model-set", "lat", "--offline", status=1)
        self.assertIn("--init-weights --force", self.err.getvalue())
        self.run.assert_not_called()
        self.invoke(["n"], "--warm-core", "--model-set", "lat")
        self.assertIn("旧版", self.prompts[-1])
        self.run.assert_not_called()
        cmd = self.invoke(["y", "q"], "--warm-core", "--model-set", "lat")
        self.assertIn("--init-weights", cmd)
        self.run.reset_mock()
        cmd = self.invoke([], "--warm-core", "--init-weights", "--offline", "--force")
        for arg in ("--init-weights", "--offline", "--force"):
            self.assertIn(arg, cmd)
        self.invoke([], "--warm-core", "--force", status=1)

    def test_active(self):
        self.ready()
        row = dict(source="JTWC", id="01W", name="甲", utc="2024-08-01T06:00Z", center=[12, 130])
        self.run.side_effect = [result(status="ok", storms=[row]), result()]
        cmd = self.invoke(["4", "1", "1", "1010", "y"])
        self.assertIn("--list-storms", self.run.call_args_list[0].args[0])
        self.assertEqual(json.loads(cmd[cmd.index("--active-storm")+1]), row)
        self.assertEqual(cmd[cmd.index("--model-set")+1], "m2")
        for arg in ("--center", "12", "130", "01W 甲", "latest", "--poci", "1010.0", "--csv", "--preview"):
            self.assertIn(arg, cmd)
        self.run.side_effect = [result(status="ok", storms=[row]), result()]
        cmd_no_prev = self.invoke(["4", "1", "1", "", "n"], "--no-preview")
        self.assertNotIn("--preview", cmd_no_prev)

    def test_manual_dragged_and_track(self):
        self.ready()
        cmd = self.invoke(["3", "10 130", ""], "--warm-core", "--poci", "1000", "--no-target")
        self.assertIn("--no-target", cmd)
        self.assertIn("latest", cmd)
        self.assertNotIn("--active-storm", cmd)
        spec = "2024-08-01T01:00Z,0,140;2024-08-01T06:00Z,5,141"
        cmd = self.invoke(["3", spec, "", "", ""], "--warm-core")
        self.assertIn("--track", cmd)
        self.assertIn(spec, cmd)
        path = self.folder / "含 空格.DAT"
        path.touch()
        cmd = self.invoke([f'"{path}" "{self.folder}"', "0 140", "", "", ""], "--warm-core")
        self.assertIn("--offline", cmd)
        self.assertNotIn("--utc", cmd)
        self.assertIn(str(path), cmd)
        self.assertIn(str(self.folder), cmd)

    def test_history_threshold_and_loop(self):
        self.ready()
        times = "2024-08-01T03:00Z~05:00Z@10m"
        self.run.side_effect = [self.info, result()]
        with patch.object(w, "is_slot_cached", return_value=False) as cached:
            cmd = self.invoke(["4", "202401", times, "n", times, "y", "", "", "b", "q"],
                              "--warm-core", tty=True)
            self.assertEqual(cached.call_count, 26)
        self.assertEqual(self.prompts.count("需拉取 13 个未缓存时次，继续？[y/N] "), 2)
        self.assertEqual(self.run.call_count, 2)
        self.assertIn("--inspect-track", self.run.call_args_list[0].args[0])
        self.assertIn("--track-stdin", cmd)
        self.assertNotIn("--active-storm", cmd)
        self.assertEqual(json.loads(self.run.call_args.kwargs["input"]), self.track)
        self.assertIn("圆盘内可用", self.out.getvalue())
        self.run.side_effect = [self.info, result()]
        with patch.object(w, "is_slot_cached", side_effect=[True] + [False]*12):
            self.invoke(["4", "202401", times, "", "", "q"], "--warm-core", tty=True)
        self.assertFalse(any("需拉取" in s for s in self.prompts))

    def test_forwarding(self):
        path = w.ROOT / "暖心测压.command"
        self.assertTrue(os.access(path, os.X_OK))
        self.assertEqual(path.read_text(encoding="utf8").splitlines(),
                         ["#!/bin/zsh", 'exec "${0:A:h:h}/自动追风.command" --warm-core "$@"'])
