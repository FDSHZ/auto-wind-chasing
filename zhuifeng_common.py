"""Desktop integration shared by the launcher and the three module scripts."""
import os
from pathlib import PureWindowsPath
import shlex
import subprocess
import sys
import threading
import time


class DownloadProgress:
    """同批文件共用一行进度，只统计本次传输的字节。"""
    def __init__(self, total):
        self.total = total
        self.done = self.size = 0
        self.started = self.last = time.monotonic()
        self.tty = sys.stderr.isatty()
        self.visible = False
        self.lock = threading.Lock()

    def update(self, size=0, *, completed=False, final=False):
        if not self.tty:
            return
        with self.lock:
            self.size += size
            self.done += completed
            now = time.monotonic()
            if not final and now - self.last < 0.25:
                return
            speed = self.size / 1024 / max(now - self.started, 0.001)
            print(f"\r  并发下载：已完成 {self.done}/{self.total} 个文件  "
                  f"累计 {self.size/1048576:.1f} MB  {speed:.0f} KB/s",
                  end="\n" if final else "", file=sys.stderr, flush=True)
            self.last = now
            self.visible = not final

    def message(self, text):
        with self.lock:
            if self.visible:
                print(file=sys.stderr)
                self.visible = False
            print(text, file=sys.stderr, flush=True)


def split_dragged_paths(text, platform=None):
    """Keep Windows separators literal, including the leading pair in UNC paths."""
    if (platform or os.name) not in ("nt", "win32"):
        return [os.path.expanduser(word) for word in shlex.split(text)]

    paths = []
    word = []
    quoted = False
    for char in text:
        if char == '"':
            quoted = not quoted
        elif char.isspace() and not quoted:
            if word:
                paths.append("".join(word))
                word.clear()
        else:
            word.append(char)
    if quoted:
        raise ValueError("路径缺少结束双引号。")
    if word:
        paths.append("".join(word))
    return [os.path.expanduser(path) for path in paths]


def open_preview(path):
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        else:
            viewer = "/usr/bin/open" if sys.platform == "darwin" else "xdg-open"
            subprocess.run([viewer, str(path)], check=True)
    except (OSError, subprocess.SubprocessError):
        print(f"无法打开预览，图片已保存到 {path}", file=sys.stderr)


def font_candidates(bold=False):
    override = os.environ.get("ZHUIFENG_FONT")
    if override:
        yield os.path.expanduser(override), 0
    if sys.platform == "darwin":
        for weight in (("Medium", "Light") if bold else ("Light", "Medium")):
            yield f"/System/Library/Fonts/STHeiti {weight}.ttc", 1
        yield "/System/Library/Fonts/PingFang.ttc", 0
    elif sys.platform == "win32":
        folder = PureWindowsPath(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        names = ("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc", "msyhbd.ttc")
        for name in (*names, "simhei.ttf"):
            yield str(folder / name), 0
    # Pillow searches system font directories for bare filenames.
    for weight in (("Bold", "Regular") if bold else ("Regular", "Bold")):
        yield f"NotoSansCJK-{weight}.ttc", 2  # Simplified Chinese in the Noto collection
        yield f"NotoSansCJKsc-{weight}.otf", 0
    yield "wqy-zenhei.ttc", 0
    yield "wqy-microhei.ttc", 0
    yield "DejaVuSans.ttf", 0


def font(size, bold=False):
    from PIL import ImageFont

    for name, index in font_candidates(bold):
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
