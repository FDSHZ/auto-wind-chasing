"""Desktop integration shared by the launcher and the three module scripts."""
import os
from pathlib import PureWindowsPath
import shlex
import subprocess
import sys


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
