"""追风交互入口。使用当前 Python 启动两个独立的诊断程序。"""
import argparse
from datetime import datetime
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from zhuifeng_common import open_preview, split_dragged_paths

ROOT = Path(__file__).resolve().parent
MICROWAVE = ROOT / "微波制图"
SAMPLE = MICROWAVE / "示例数据" / "AMSR2_海上对流_20260126T0244Z_89GHz.h5"


def run_dvorak(options, entry):
    args = [sys.executable, str(ROOT / "自动德法" / "dvorak_dt.py")]
    if options.auto_fix is not None:
        args.append("--auto-fix" if options.auto_fix else "--no-auto-fix")
    if not options.no_preview:
        args.append("--preview")
    args.extend(["--print-bulletin", "--interactive", entry])
    if entry == "1":
        # Both processes receive Ctrl+C. Let the foreground watch print its
        # archive count and exit instead of killing it in subprocess.run().
        with subprocess.Popen(args) as process:
            try:
                return process.wait()
            except KeyboardInterrupt:
                return process.wait()
    return subprocess.run(args).returncode


def storm_args(command):
    print("正在查询 JMA / JTWC / NHC…", flush=True)
    # Windows pipes can otherwise encode JSON using the local code page.
    result = subprocess.run([*command, "--list-storms"], check=True, stdout=subprocess.PIPE,
                            encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    data = json.loads(result.stdout)
    print(data["status"])
    rows = data["storms"]
    if not rows:
        raise ValueError("请试用选项 3 手填经纬度。")
    for i, row in enumerate(rows, 1):
        print(i, row["source"], row["id"], row["name"], row["utc"], *row["center"])
    choice = input("请选择序号并回车：").strip()
    if not choice.isdecimal() or not 1 <= int(choice) <= len(rows):
        raise ValueError("序号无效。")
    row = rows[int(choice) - 1]
    return ["--center", *map(str, row["center"]), "--storm-name", f"{row['id']} {row['name']}"]


def manual_args():
    fields = input("纬度 经度 [UTC]，例如 -12.5 150.2 2026-01-26T02:44Z（省略时间取最新）：").split()
    if len(fields) not in (2, 3):
        raise ValueError("请依次填写纬度、经度和可选的 UTC 时间。")
    return ["--center", *fields[:2], "--utc", fields[2] if len(fields) == 3 else "latest"]


def microwave_band(options):
    raw = input("波段 89/91（默认，可填 89H / 89V / PCT）、37、37color / 37c 或 10 GHz，可连填宽度如 37c 500p：")
    width = None
    # Keep 89 / 91 and separated polarization names together before splitting off a width.
    raw = re.sub(r"\s*/\s*", "/", raw)
    parts = raw.rsplit(maxsplit=1)
    if len(parts) == 2 and parts[1].upper() not in ("H", "V", "PCT", "COLOR", "C", "RGB"):
        raw, width = parts
    choice = "".join(raw.split()).upper()
    if choice in ("", "89", "91", "89/91"):
        return 89, None, width
    high = re.fullmatch(r"(?:89|91|89/91)?(H|V|PCT)", choice)
    if high:
        return 89, high[1], width
    low = re.fullmatch(r"(\d+(?:\.\d+)?)(H|V|PCT|COLOR|C|RGB)?", choice)
    if low:
        freq, pol = low.groups()
        if freq in ("36", "36.5", "36.64", "36.75", "37", "37.0"):
            band = 37
        elif freq in ("10", "10.65", "10.7", "10.85"):
            band = 10
        else:
            band = None
        if band is not None:
            color = band == 37 and pol in ("COLOR", "C", "RGB")
            if pol not in (None, "H") and not color:
                raise ValueError("10 GHz 仅支持 H 极化，37 GHz 仅支持 H 极化或 37COLOR。")
            options.comparison = False
            return band, "COLOR" if color else "H", width
    raise ValueError("请选择 89/91（可选 H / V / PCT）、37、37color 或 10 GHz。")


def microwave_width(band, default_width, *, channel=None, allow_smooth=True, raw=None):
    color = band == 37 and channel == "COLOR"
    allow_smooth = allow_smooth and (band in (89, 91) or color)
    if raw is None:
        if color:
            raw = input("画面宽度 km（回车默认 500 平滑合成，填 w 画 1000 全景，加 p 如 500p 切像素风格）：")
        elif allow_smooth:
            raw = input(f"画面宽度 km（回车默认 {default_width} 眼墙细看；填 w 或 1000 画平滑全景，也可填任意宽度如 240）：")
        else:
            raw = input(f"画面宽度 km（回车默认 {default_width}）：")
    value = "".join(raw.split()).lower() or str(default_width)
    if value in ("w", "wide", "全景"):
        value = "1000s"
    flags = []
    if value.endswith(("s", "p")):
        if not allow_smooth:
            raise ValueError("w / 全景及 s、p 后缀仅支持 89/91 GHz 单幅图和 37COLOR，10H、37H 或四联请填数字宽度。")
        flags.append("--smooth" if value.endswith("s") else "--no-smooth")
        value = value[:-1]
    try:
        width = float(value)
    except ValueError:
        raise ValueError("画面宽度须为正数，单位 km。") from None
    if not math.isfinite(width) or width <= 0:
        raise ValueError("画面宽度须为正数，单位 km。")
    return ["--width-km", value, *flags]


def online_microwave_args(options):
    band, channel, raw = microwave_band(options)
    args = ["--band", str(band)]
    if channel is not None:
        args.extend(["--channel", channel])
    default = {89: 120, 37: 500, 10: 600}[band]
    return args + microwave_width(band, default, channel=channel, allow_smooth=not options.comparison, raw=raw)


def historical_args(command, options):
    value = input("JMA / JTWC / NHC 编号或本地路径文件：").strip()
    if not Path(value).expanduser().is_file():
        parts = split_dragged_paths(value)
        if len(parts) != 1:
            raise ValueError("请输入一个气旋编号或路径文件。")
        value = parts[0]
    print("正在查询路径与可用过境…", flush=True)
    args = ["--storm", value, "--sensor", options.sensor]
    result = subprocess.run([*command, *args, "--list-overpasses"], check=True, stdout=subprocess.PIPE,
                            encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    data = json.loads(result.stdout)
    print(f"{data['storm']}  路径 UTC {data['start']} 至 {data['end']}")
    start, end = (datetime.fromisoformat(data[key]) for key in ("start", "end"))
    example_utc = (start + (end-start)/2).strftime("%Y-%m-%dT%H:%MZ")
    rows = data["overpasses"]
    if rows:
        if rows[0].get("source") == "NOAA TC PRIMED":
            notice = f"已列出 {len(rows)} 条 TC PRIMED 过境。"
        else:
            notice = (f"TC PRIMED 暂未收录该气旋，已检索到 {len(rows)} 条 NASA PPS 候选过境"
                      "（AMSR3/MWI 未入公开索引，可直接填 UTC 检索）。")
        utc = input(f"{notice}输入目标 UTC（如 {example_utc}），或直接回车按序号选择：").strip()
        if not utc:
            for i, row in enumerate(rows, 1):
                print(i, row["utc"], row["sensor"].upper(), row["name"])
            choice = input("请选择过境序号：").strip()
            if not choice.isdecimal() or not 1 <= int(choice) <= len(rows):
                raise ValueError("过境序号无效。")
            row = rows[int(choice)-1]
            utc = row["utc"]
            args.extend(["--overpass", row["name"]])
    else:
        utc = input(f"未预列出公开过境索引，请填写目标 UTC 以直接检索 NASA PPS 历史归档（例如 {example_utc}）：").strip()
        if not utc:
            raise ValueError("必须填写目标 UTC。")
    args.extend(["--utc", utc, "--storm-name", data["storm"]])
    args.extend(online_microwave_args(options))
    return args


def local_args(entry, options):
    path = Path(os.path.expanduser(entry))
    if not path.is_file():
        paths = split_dragged_paths(entry)
        if len(paths) != 1 or not Path(paths[0]).is_file():
            raise ValueError("请拖入一个可读取的微波数据文件。")
        path = Path(paths[0])
    sensor = options.sensor
    if sensor == "auto":
        sensor = input("仪器（回车自动，也可填 AMSR2、AMSR3、GMI、F16、F17、F18 或 MWI）：").strip() or "auto"
    band, channel, raw = microwave_band(options)
    if band == 89:
        style = "".join(raw.split()).lower() if raw is not None else ""
        single_style = style in ("w", "wide", "全景") or style.endswith(("s", "p"))
        if not options.comparison and not single_style:
            options.comparison = input("版式（回车用单幅图，输入 2 用四联诊断图）：").strip() == "2"
        default_channel, width = ("H", 220) if options.comparison else ("PCT", 100)
        if channel is None:
            reply = input(f"通道 H、V 或 PCT（回车默认 {default_channel}）：")
            norm = "".join(re.sub(r"\s*/\s*", "/", reply).split()).upper()
            if not norm:
                channel = default_channel
            else:
                match = re.fullmatch(r"(?:89|91|89/91)?(H|V|PCT)", norm)
                if not match:
                    raise ValueError("通道请选择 H、V 或 PCT。")
                channel = match[1]
    else:
        width = 600 if band == 10 else 500
    width_args = microwave_width(band, width, channel=channel, allow_smooth=not options.comparison, raw=raw)
    center = options.center
    if not center:
        if options.auto_center:
            print("回车优先使用文件内置中心，无内置中心则整轨搜索台风并精确定心。"
                  "输入纬度 经度可在附近自动吸附微波中心。\n末尾加「固定」或 lock 可锁定坐标，例如 12.5 130.2 固定。")
        else:
            print("自动定心已关闭。回车使用文件内置中心，无内置中心则使用扫描带中部。")
        center = input("裁图中心（纬度 经度，南纬、西经用负数）：").split()
        if len(center) == 3 and center[-1] in ("固定", "lock"):
            center.pop()
            options.auto_center = False
        if center and len(center) != 2:
            raise ValueError("请填写纬度和经度，坐标后只能追加「固定」或 lock。")
    storm_name = input("气旋名称（可直接回车跳过）：").strip()
    args = [str(path.resolve()), "--sensor", sensor, *width_args, "--channel", channel]
    if storm_name:
        args.extend(["--storm-name", storm_name])
    if band != 89:
        args.extend(["--band", str(band)])
    if center:
        args.extend(["--center", *center])
    return args


def run_microwave(options):
    command = [sys.executable, str(MICROWAVE / "microwave_hd.py")]
    entry = "" if options.demo else input(
        "\n89 / 91 GHz、37 GHz 与 10 GHz 微波制图\n"
        "1 选择全球活跃气旋，3 手填经纬度，自动下载最近微波过境。\n"
        "4 输入历史台风编号或路径文件，自动下载历史微波过境。\n"
        "回车运行单幅色块示例，输入 2 运行四联诊断示例。\n"
        "也可以拖入 .nc、.h5、.h5.gz、.npz 或 NOAA CLASS .NS 文件，再按回车。\n文件或选项："
    ).strip()
    if entry in ("1", "3"):
        args = ["--nrt", "--sensor", options.sensor]
        args.extend(storm_args(command) if entry == "1" else manual_args())
        args.extend(online_microwave_args(options))
        if entry == "3":
            storm_name = input("气旋名称（可直接回车跳过）：").strip()
            if storm_name:
                args.extend(["--storm-name", storm_name])
    elif entry == "4":
        args = historical_args(command, options)
    elif entry in ("", "2"):
        options.comparison = options.comparison or entry == "2"
        args = [str(SAMPLE), "--center", "-6.16", "-21.80", "--label",
                "热带大西洋  /  2026-01-26 约 02:44 UTC"]
        if options.comparison:
            args.extend(["--width-km", "220", "--channel", "H", "--range", "125", "265"])
        else:
            args.extend(["--width-km", "93", "--channel", "PCT"])
    else:
        args = local_args(entry, options)
    if entry not in ("", "2") and options.auto_center:
        args.append("--auto-center")
    layout, name = ("comparison", "四联诊断") if options.comparison else ("native", "单幅")
    out_dir = MICROWAVE / "出图"
    print(f"\n正在生成{name}图…", flush=True)
    result = subprocess.run(
        [*command, *args, "--layout", layout, "--zh", "--out-dir", str(out_dir)],
        stdout=subprocess.PIPE, encoding="utf-8",
        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if result.returncode:
        print("出图失败。请根据上面的提示核对文件和扫描范围。", file=sys.stderr)
        return result.returncode
    output = Path(json.loads(result.stdout)["output_png"])
    print(f"\n已保存到：{output}")
    if not options.no_preview:
        open_preview(output)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dvorak", dest="mode", action="store_const", const="1", help="自动德法")
    modes.add_argument("--microwave", dest="mode", action="store_const", const="2", help="微波制图")
    parser.add_argument("--no-preview", action="store_true", help="保存后不打开图片")
    parser.add_argument("--auto-fix", action=argparse.BooleanOptionalAction, help="德法自动定心")
    mw = parser.add_argument_group("微波制图")
    mw.add_argument("--demo", action="store_true", help="直接绘制随附的 AMSR2 示例")
    mw.add_argument("--auto-center", action=argparse.BooleanOptionalAction, default=True)
    mw.add_argument("--comparison", action="store_true", help="四联诊断图")
    mw.add_argument("--sensor", default="auto", help="仪器类型")
    mw.add_argument("--center", nargs=2, metavar=("LAT", "LON"), help="本地文件裁图中心")
    options = parser.parse_args(argv)
    status = None
    for module, package in (("numpy", "numpy"), ("PIL.Image", "Pillow"), ("h5py", "h5py")):
        try:
            import_module(module)
        except (ImportError, OSError):
            print(f"无法加载 {package}，请在项目根目录运行 pip install -r requirements.txt 后重试。",
                  file=sys.stderr)
            status = 1
            break
    if status is None:
        try:
            mode = options.mode or input("1 自动德法 / 2 微波制图（直接回车退出）：").strip()
            if not mode:
                return 0
            if mode == "1":
                print("1 查询活跃风暴，2 指定历史单帧，3 历史台风全自动复盘，4 风暴档案改名，直接回车退出\n"
                      "也可拖入葵花 .DAT / .DAT.bz2 分段或单个网格红外 .nc / .h5 / .npz 文件", file=sys.stderr)
                entry = input().strip()
                if not entry:
                    return 0
                status = run_dvorak(options, entry)
            elif mode == "2":
                status = run_microwave(options)
            else:
                raise ValueError("请选择 1 或 2。")
        except EOFError:
            return 0
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(exc, file=sys.stderr)
            status = 1
    if sys.stdin.isatty():
        try:
            input("\n按回车结束…")
        except EOFError:
            pass
    return status


if __name__ == "__main__":
    sys.exit(main())
