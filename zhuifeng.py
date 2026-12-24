"""追风交互入口。使用当前 Python 启动自动德法、微波制图、云图制图或暖心测压。"""
import argparse
from datetime import datetime
from importlib import import_module
import json
from copy import copy
import os
from pathlib import Path
import re
import subprocess
import sys

from zhuifeng_common import open_preview, split_dragged_paths
from 云图制图 import cloud_specs
from 微波制图.mw_specs import is_preset, parse_band, parse_specs, parse_width

ROOT = Path(__file__).resolve().parent
MICROWAVE = ROOT / "微波制图"
CLOUD = ROOT / "云图制图"
WARM_CORE = ROOT / "暖心测压"
CLOUD_SATS = {"himawari": "葵花 8/9", "gk2a": "GK-2A", "auto": "自动择优"}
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


def select_storm(command, *, with_meta=False):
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
    selected = list(map(str, row["center"])), f"{row['id']} {row['name']}"
    return (*selected, row) if with_meta else selected


def storm_args(command):
    center, name = select_storm(command)
    return ["--center", *center, "--storm-name", name]


def manual_args():
    fields = input("纬度 经度 [UTC]，例如 -12.5 150.2 2026-01-26T02:44Z（省略时间取最新）：").split()
    if len(fields) not in (2, 3):
        raise ValueError("请依次填写纬度、经度和可选的 UTC 时间。")
    return ["--center", *fields[:2], "--utc", fields[2] if len(fields) == 3 else "latest"]


def microwave_band(options, *, online):
    raw = input("波段 89/91（默认，可填 89H / 89V / PCT）、37、37c 或 10 GHz，"
                "多图用逗号分隔如 89H w, 37c，或填 all / 套图 240：")
    items = re.split("[,，]", raw)
    if len(items) > 1 or is_preset(raw):
        specs, anchor = parse_specs(items, online=online)
        options.comparison = False
        options.spec_count = len(specs)
        return ["--anchor-band", str(anchor), "--specs", *map(str, specs)]
    band, channel, width = parse_band(raw)
    if band != 89:
        options.comparison = False
    return band, channel, width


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
    value, style = parse_width(raw, default_width, allow_smooth)
    flags = {"s": ["--smooth"], "p": ["--no-smooth"], "": []}
    return ["--width-km", value, *flags[style]]


def online_microwave_args(options):
    selection = microwave_band(options, online=True)
    if isinstance(selection, list):
        return selection
    band, channel, raw = selection
    args = ["--band", str(band)]
    if channel is not None:
        args.extend(["--channel", channel])
    default = {89: 120, 37: 500, 10: 600}[band]
    return args + microwave_width(band, default, channel=channel, allow_smooth=not options.comparison, raw=raw)


def overpass_indices(choice, count):
    if choice.strip().lower() in ("all", "全部"):
        return list(range(1, count + 1))
    indices = set()
    for part in re.split("[,，]", choice):
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part.strip())
        if not match:
            raise ValueError("过境序号无效。")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= count:
            raise ValueError(f"过境序号须在 1–{count} 之间，范围须从小到大。")
        indices.update(range(start, end + 1))
    return sorted(indices)


def selected_overpasses(rows, choice):
    selected = [rows[i-1] for i in overpass_indices(choice, len(rows))]
    if len(selected) > 6:
        uncached = sum(row.get("source") != "NOAA TC PRIMED"
                       and not (MICROWAVE / "缓存" / row["name"]).is_file() for row in selected)
        if uncached > 6 and input(f"需下载 {uncached} 条未缓存 PPS 整轨，继续？[y/N] ").strip().lower() != "y":
            print("已取消本轮。")
            return []
    return [["--overpass", row["name"], "--utc", row["utc"]] for row in selected]


def prefetch_tc_primed(rows, selections, cache=None):
    cache = MICROWAVE / "缓存" if cache is None else Path(cache)
    public = {(row["name"], row["utc"]) for row in rows if row.get("source") == "NOAA TC PRIMED"}
    names = list(dict.fromkeys(name for _, name, _, utc in selections
                               if (name, utc) in public and not (cache / name).is_file()))
    if len(names) < 2:
        return
    sys.path.insert(0, str(ROOT / "微波制图"))
    try:
        import mw_archive
    finally:
        sys.path.pop(0)
    mw_archive.prefetch_crops(names, cache=cache, max_workers=4)


def storm_or_track():
    value = input("JMA / JTWC / NHC 编号或本地路径文件：").strip()
    if not Path(value).expanduser().is_file():
        parts = split_dragged_paths(value)
        if len(parts) != 1:
            raise ValueError("请输入一个气旋编号或路径文件。")
        value = parts[0]
    return value


def historical_session(command, options, continuous):
    value = storm_or_track()
    print("正在查询路径与可用过境…", flush=True)
    args = ["--storm", value, "--sensor", options.sensor]
    result = subprocess.run([*command, *args, "--with-track", "--list-overpasses"], check=True, stdout=subprocess.PIPE,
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
        prompt = f"{notice}输入目标 UTC（如 {example_utc}），或直接回车按序号选择："
    else:
        prompt = f"未预列出公开过境索引，请填写目标 UTC 以直接检索 NASA PPS 历史归档（例如 {example_utc}）："
    if continuous:
        prompt = prompt[:-1] + (" 也可直接填序号，" if rows else " ") + "b 返回，q 退出："
    while True:
        try:
            value = input(prompt).strip()
            if rows and not value:
                for i, row in enumerate(rows, 1):
                    print(i, row["utc"], row["sensor"].upper(), row["name"])
                value = input("请选择过境序号（如 1, 3-5 或 all / 全部）：").strip()
                if not value and continuous:
                    continue
                by_number = True
            else:
                by_number = continuous and rows and (
                    value.lower() in ("all", "全部") or re.fullmatch(r"[\d,，\s-]+", value)
                    and not re.fullmatch(r"\d{4}-?\d{2}-?\d{2}", value))
            if value.lower() in ("b", "q"):
                return value.lower()
            if by_number:
                selections = selected_overpasses(rows, value)
                if not selections:
                    if continuous:
                        continue
                    return 0
            else:
                if not value:
                    raise ValueError("必须填写目标 UTC。")
                if continuous:
                    try:
                        datetime.fromisoformat(value.removesuffix("Z").removesuffix(" UTC"))
                    except ValueError:
                        raise ValueError("请填写有效的 UTC 或过境序号。") from None
                selections = [["--utc", value]]
            current = copy(options)
            settings = online_microwave_args(current)
            jobs = [[*args, *selection, "--storm-name", data["storm"], *settings] for selection in selections]
            if by_number:
                prefetch_tc_primed(rows, selections)
            status = render_jobs(command, jobs, current, track=data.get("track"))
            if not continuous:
                return status
        except ValueError as error:
            if not continuous:
                raise
            print(error, file=sys.stderr)


def local_settings(options):
    selection = microwave_band(options, online=False)
    if isinstance(selection, list):
        return selection
    band, channel, raw = selection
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
    args = [*width_args, "--channel", channel]
    if band != 89:
        args.extend(["--band", str(band)])
    return args


def local_args(entry, options):
    path = Path(entry).expanduser()
    paths = [path] if path.is_file() else [Path(p) for p in split_dragged_paths(entry)]
    if not paths or not all(p.is_file() for p in paths):
        raise ValueError("请拖入一个可读取的微波数据文件。" if len(paths) < 2 else "请检查所有拖入的文件路径。")
    sensor = options.sensor
    if sensor == "auto":
        sensor = input("仪器（回车自动，也可填 AMSR2、AMSR3、GMI、F16、F17、F18 或 MWI）：").strip() or "auto"
    settings = local_settings(options)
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
    args = ["--sensor", sensor, *settings]
    if storm_name:
        args.extend(["--storm-name", storm_name])
    if center:
        args.extend(["--center", *center])
    return [[str(path.resolve()), *args] for path in paths]


def microwave_jobs(command, entry, options):
    if entry in ("1", "3"):
        args = ["--nrt", "--sensor", options.sensor]
        args.extend(storm_args(command) if entry == "1" else manual_args())
        args.extend(online_microwave_args(options))
        if entry == "3":
            storm_name = input("气旋名称（可直接回车跳过）：").strip()
            if storm_name:
                args.extend(["--storm-name", storm_name])
        return [args]
    if entry in ("", "2", "d"):
        options.auto_center = False
        options.comparison = entry == "2" or (not entry and options.comparison)
        args = [str(SAMPLE), "--center", "-6.16", "-21.80", "--label",
                "热带大西洋  /  2026-01-26 约 02:44 UTC"]
        if options.comparison:
            args.extend(["--width-km", "220", "--channel", "H", "--range", "125", "265"])
        else:
            args.extend(["--width-km", "93", "--channel", "PCT"])
        return [args]
    return local_args(entry, options)


def job_label(args):
    utc = args[args.index("--utc") + 1] if "--utc" in args and args.index("--utc") + 1 < len(args) else ""
    overpass = (args[args.index("--overpass") + 1]
                if "--overpass" in args and args.index("--overpass") + 1 < len(args) else "")
    if utc and overpass:
        return f"{utc} ({overpass})"
    if overpass or utc:
        return overpass or utc
    return Path(args[0]).name


def render_jobs(command, jobs, options, *, track=None):
    layout = "comparison" if options.comparison else "native"
    out_dir = MICROWAVE / "出图"
    flags = ["--auto-center"] if options.auto_center else []
    if track is not None:
        flags.append("--track-stdin")
    outputs = []
    skipped = 0
    status = 1
    print("\n正在生成微波图…", flush=True)
    requested = getattr(options, "spec_count", 1)
    for i, args in enumerate(jobs, 1):
        if len(jobs) > 1 or "--overpass" in args:
            print(f"[{i}/{len(jobs)}] 正在处理 {job_label(args)}…", flush=True)
        try:
            result = subprocess.run(
                [*command, *args, *flags, "--layout", layout, "--zh", "--out-dir", str(out_dir)],
                input=json.dumps(track) if track is not None else None,
                stdout=subprocess.PIPE, encoding="utf-8",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            if result.returncode:
                status = result.returncode
                skipped += requested
                print(f"[跳过 {i}/{len(jobs)}] 出图失败。请核对文件和扫描范围。", file=sys.stderr)
                continue
            data = json.loads(result.stdout)
            if "output_pngs" in data:
                outputs.extend(map(Path, data["output_pngs"]))
                skipped += len(data["skipped"])
            else:
                outputs.append(Path(data["output_png"]))
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            print(f"[跳过 {i}/{len(jobs)}] {error}", file=sys.stderr)
            skipped += requested
    if len(outputs) == 1:
        print(f"已保存到：{outputs[0]}")
        if not options.no_preview:
            open_preview(outputs[0])
    if len(outputs) != 1 or skipped:
        folder = Path(os.path.commonpath([p.parent for p in outputs])) if outputs else out_dir
        print(f"成功 {len(outputs)} 张，跳过 {skipped} 项，保存目录 {folder}")
    return 0 if outputs else status


def run_microwave(options):
    command = [sys.executable, str(MICROWAVE / "microwave_hd.py")]
    continuous = not options.demo and sys.stdin.isatty()
    first = True
    while True:
        hint = ("回车运行单幅色块示例，输入 q 退出" if first else
                "直接回车或输入 q 退出（输入 d 运行单幅示例）")
        entry = "" if options.demo else input(
            "\n89 / 91 GHz、37 GHz 与 10 GHz 微波制图\n"
            "1 选择全球活跃气旋，3 手填经纬度，自动下载最近微波过境。\n"
            "4 输入历史台风编号或路径文件，自动下载历史微波过境。\n"
            f"{hint}，输入 2 运行四联诊断示例。\n"
            "也可以拖入一个或多个 .nc、.h5、.h5.gz、.npz 或 NOAA CLASS .NS 文件，再按回车。\n文件或选项："
        ).strip()
        if entry.lower() == "q" or (not first and not entry):
            return 0
        first = False
        current = copy(options)
        try:
            if entry == "4":
                status = historical_session(command, current, continuous)
                if status == "q":
                    return 0
                if status == "b":
                    if continuous:
                        continue
                    return 0
            else:
                jobs = microwave_jobs(command, "d" if entry.lower() == "d" else entry, current)
                status = render_jobs(command, jobs, current)
            if not continuous:
                return status
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if not continuous:
                raise
            print(error, file=sys.stderr)


def cloud_settings():
    raw = input("云图规格（回车默认 all 昼夜自适应套图）\n"
                "BD / OTT / VIS / EVIS / PVIS / PVISB / AWV，可跟画幅 100–2400 km、e、w / wide / 全景，\n"
                "多图用中英文逗号分隔，如 BD e，VIS 500, AWV w，或填 all / 套图 [核心画幅]：").strip() or "all"
    return raw, cloud_specs.parse_specs(raw)


def cloud_request(command, *, track=None):
    result = subprocess.run(command, input=json.dumps(track) if track is not None else None,
                            stdout=subprocess.PIPE, encoding="utf-8",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if not result.stdout:
        raise ValueError(f"云图制图未返回结果（退出码 {result.returncode}）。")
    data = json.loads(result.stdout)
    if result.returncode or data.get("error"):
        raise ValueError(data.get("error") or "云图制图失败，请检查输入。")
    return data


def confirm_cloud_times(times, requested, center, track, options):
    if len(times) <= 12:
        return True
    from 云图制图 import cloud_hd, cloud_h5

    uncached = 0
    for t in times:
        try:
            point, bands, width = cloud_hd.scene_plan(center, track, requested, t, sat=options.sat)
            cached = cloud_h5.is_slot_cached(t, bands, CLOUD / "缓存", sat=options.sat,
                                             target=not options.no_target, center=point, width=width)
        except ValueError:
            # 不让单个越界时次阻断整轮，子进程会逐帧报告原因。
            continue
        if not cached:
            uncached += 1
    return uncached <= 12 or input(f"需拉取 {uncached} 个未缓存时次，继续？[y/N] ").strip().lower() == "y"


def render_cloud(command, options, *, utc=None, center=None, paths=(), track=None, name=None):
    times = cloud_specs.expand_times(utc) if utc else []
    raw, requested = cloud_settings()
    args = [*command, *paths, "--specs", raw, "--json", "--no-preview"]
    if paths:
        center = input("裁图中心（纬度 经度，南纬、西经用负数）：").split()
    if track is not None:
        args.append("--track-stdin")
    else:
        if len(center) != 2:
            raise ValueError("请填写纬度和经度。")
        args.extend(["--center", *center])
        try:
            center = tuple(map(float, center))
        except ValueError:
            raise ValueError("纬度和经度请填写数字。") from None
    if name is None:
        name = input("气旋名称（可直接回车跳过）：").strip()
    if name:
        args.extend(["--storm-name", name])
    if utc:
        if not confirm_cloud_times(times, requested, center, track, options):
            print("已取消本轮。")
            return 0
        args.extend(["--utc", utc])
    if options.no_coast:
        args.append("--no-coast")
    if options.no_target:
        args.append("--no-target")
    print("正在生成云图…", flush=True)
    data = cloud_request(args, track=track)
    outputs = [Path(p) for p in data["output_pngs"]]
    skipped = len(data["skipped"])
    if len(outputs) == 1 and not skipped:
        print(f"已保存到：{outputs[0]}")
        if not options.no_preview:
            open_preview(outputs[0])
    else:
        folder = Path(os.path.commonpath([p.parent for p in outputs])) if outputs else CLOUD / "出图"
        print(f"成功 {len(outputs)} 张，跳过 {skipped} 项，保存目录 {folder}")
    return 0 if outputs else 1


def cloud_history(command, options, continuous):
    value = storm_or_track()
    print("正在查询气旋路径…", flush=True)
    data = cloud_request([*command, "--storm", value, "--inspect-track"])
    print(f"{data['storm']}  路径 UTC {data['start_utc']} 至 {data['end_utc']}")
    if not data["disk_start_utc"]:
        raise ValueError("路径在所选卫星可视圆盘内没有可用时段。")
    print(f"卫星可视圆盘内可用 UTC {data['disk_start_utc']} 至 {data['disk_end_utc']}，"
          f"中点示例 {data['example_utc']}")
    prompt = ("目标 UTC 或 起~止@步长 / 起..止@步长（如 2026-10-29T06:00Z~18:00Z@1h，"
              "也可用 @30m、@10m、@2.5m、@2m）" + ("，b 返回，q 退出" if continuous else "") + "：")
    while True:
        utc = input(prompt).strip()
        if utc.lower() in ("b", "q"):
            return utc.lower()
        try:
            if not utc or utc.lower() == "latest":
                raise ValueError("请填写路径时段内的 UTC 或时间区间。")
            status = render_cloud(command, options, utc=utc, track=data["track"], name=data["storm"])
            if not continuous:
                return status
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if not continuous:
                raise
            print(error, file=sys.stderr)


def cloud_round(command, options, entry):
    if entry == "1":
        center, name = select_storm(command)
        return render_cloud(command, options, center=center, name=name, utc="latest")
    if entry == "3":
        fields = input("纬度 经度 [UTC 或 起~止@步长 / 起..止@步长]，例如 15 135 2026-10-29T06:00Z~08:00Z@10m"
                       "（也可用 @2m，省略时间取最新）：").split(maxsplit=2)
        if len(fields) < 2:
            raise ValueError("请依次填写纬度、经度和可选的 UTC 时间。")
        return render_cloud(command, options, center=fields[:2], utc=fields[2] if len(fields) == 3 else "latest")
    # 多个拖入路径拼在一起可能超过系统单个路径的长度限制。
    path = Path(entry).expanduser()
    try:
        single = entry and path.exists()
    except OSError:
        single = False
    paths = [path] if single else [Path(p) for p in split_dragged_paths(entry)]
    suffixes = (".dat", ".dat.bz2", ".nc", ".hdf")
    if not paths or not all(p.is_dir() or (p.is_file() and p.name.lower().endswith(suffixes))
                            for p in paths):
        raise ValueError("请检查拖入的 .DAT / .DAT.bz2 / .nc / .HDF 文件或目录是否存在。")
    return render_cloud(command, options, paths=[str(p.resolve()) for p in paths])


def run_cloud(options):
    modes = tuple(CLOUD_SATS)
    continuous = sys.stdin.isatty()
    first = True
    while True:
        hint = "输入 q 退出" if first else "直接回车或输入 q 退出"
        entry = input(f"\n云图制图　当前在线卫星：{options.sat}（{CLOUD_SATS[options.sat]}）\n"
                      "输入 s 切换在线卫星（himawari / gk2a / auto），也可输入 s gk2a 直接切换。\n"
                      "1 选择卫星可视圆盘内活跃气旋，3 手填经纬度和可选时间。\n"
                      "4 输入 JMA / JTWC / NHC 历史编号或路径文件。\n"
                      "也可拖入一个或多个 .DAT / .DAT.bz2 / .nc / .HDF 文件或文件夹。\n"
                      f"{hint}。文件或选项：").strip()
        if entry.lower() == "q" or (not first and not entry):
            return 0
        first = False
        try:
            parts = entry.lower().split(maxsplit=1)
            if parts and parts[0] == "s":
                mode = parts[1] if len(parts) == 2 else modes[(modes.index(options.sat)+1) % len(modes)]
                if mode not in CLOUD_SATS:
                    raise ValueError("在线卫星请选择 himawari、gk2a 或 auto。")
                options.sat = mode
                print(f"已切换至 {mode}（{CLOUD_SATS[mode]}）。")
                continue
            command = [sys.executable, str(CLOUD / "cloud_hd.py")]
            if entry in ("1", "3", "4"):
                command.extend(["--sat", options.sat])
            if entry == "4":
                status = cloud_history(command, options, continuous)
                if status == "q" or (status == "b" and not continuous):
                    return 0
            else:
                status = cloud_round(command, options, entry)
            if not continuous:
                return status
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if not continuous:
                raise
            print(error, file=sys.stderr)


def warm_measure(command, options, *, center=None, spec=None, track=None, name=None, utc=None,
                 paths=(), active=None):
    from 暖心测压 import wc_inputs as wi

    args = [*command, *paths]
    if paths and not options.offline:
        args.append("--offline")
    if track is not None:
        pts = wi.track_points_from_replay(track)
        args.append("--track-stdin")
    elif spec is not None:
        pts = wi.parse_track_arg(spec)
        args.extend(["--track", spec])
    else:
        wi.validate_latlon(*center)
        pts = None
        args.extend(["--center", *center])
        if active is not None:
            args.extend(["--active-storm", json.dumps(active)])
    if name:
        args.extend(["--storm-name", name])
    if utc:
        times = cloud_specs.expand_times(utc)
        if len(times) > 12 and not (paths or options.offline):
            count = sum(not wi.is_slot_cached(t, center, pts, WARM_CORE / "缓存",
                                              no_target=options.no_target) for t in times)
            if count > 12 and input(f"需拉取 {count} 个未缓存时次，继续？[y/N] ").strip().lower() != "y":
                print("已取消本轮。")
                return 0
        args.extend(["--utc", utc])
    poci = options.poci
    if poci is None:
        poci = input("POCI（hPa，回车仅测压差）：").strip()
    if poci != "":
        args.extend(["--poci", str(float(poci))])
    if input("归档 CSV？[y/N] ").strip().lower() == "y":
        args.append("--csv")
    if not options.no_preview:
        args.append("--preview")
    return subprocess.run(args, input=json.dumps(track) if track is not None else None,
                          encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8")).returncode


def warm_history(command, options, continuous):
    value = storm_or_track()
    result = subprocess.run([*command, "--storm", value, "--inspect-track"], stdout=subprocess.PIPE,
                            encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    data = json.loads(result.stdout)
    if result.returncode or data.get("error"):
        raise ValueError(data.get("error") or "路径查询失败。")
    print(f"{data['storm']}  路径 UTC {data['start_utc']} 至 {data['end_utc']}")
    if not data["disk_start_utc"]:
        raise ValueError("路径在葵花可视圆盘内没有可用时段。")
    print(f"葵花可视圆盘内可用 UTC {data['disk_start_utc']} 至 {data['disk_end_utc']}，"
          f"中点示例 {data['example_utc']}")
    while True:
        utc = input("目标 UTC 或 起~止@步长（@10m、@30m、@1h），b 返回，q 退出：").strip()
        if utc.lower() in ("b", "q"):
            return utc.lower()
        try:
            if not utc or utc.lower() == "latest":
                raise ValueError("请填写历史 UTC 或区间。")
            status = warm_measure(command, options, track=data["track"], name=data["storm"], utc=utc)
            if not continuous:
                return status
        except (ValueError, OSError) as exc:
            if not continuous:
                raise
            print(exc, file=sys.stderr)


def warm_manual(command, options, entry):
    paths = []
    if entry != "3":
        path = Path(entry).expanduser()
        try:
            single = path.exists()
        except OSError:
            single = False
        paths = [path] if single else [Path(p) for p in split_dragged_paths(entry)]
        if not paths or not all(p.is_dir() or (p.is_file() and p.name.lower().endswith((".dat", ".dat.bz2")))
                                for p in paths):
            raise ValueError("请拖入葵花 .DAT / .DAT.bz2 文件或目录。")
        paths = [str(p.resolve()) for p in paths]
    raw = input("纬度 经度 [UTC 或 起~止@步长]，或 UTC,lat,lon;UTC,lat,lon 路径：").strip()
    if "," in raw:
        utc = input("UTC 或区间（回车取末时次）：").strip()
        return warm_measure(command, options, spec=raw, utc=utc, paths=paths)
    parts = raw.split(maxsplit=2)
    if len(parts) < 2:
        raise ValueError("请填写纬度和经度。")
    utc = parts[2] if len(parts) == 3 else (input("UTC 或区间（回车取本地最新）：").strip() if paths else "latest")
    return warm_measure(command, options, center=parts[:2], utc=utc, paths=paths)


def run_warm_core(options):
    from 暖心测压.wc_weights import _valid_lat, select_models

    command = [sys.executable, str(WARM_CORE / "warm_core.py"), "--model-set", options.model_set]
    if options.offline:
        command.append("--offline")
    if options.no_target:
        command.append("--no-target")
    init = [*command, "--init-weights", *(["--force"] if options.force else [])]
    if options.from_dir is not None:
        if not options.init_weights:
            raise ValueError("--from-dir 仅用于 --init-weights")
        init.extend(["--from-dir", options.from_dir])
    if options.init_weights:
        return subprocess.run(init).returncode
    if options.force:
        raise ValueError("--force 仅用于 --init-weights")
    weights_dir = WARM_CORE / "权重"
    try:
        paths = select_models(options.model_set, weights_dir)
    except FileNotFoundError:
        if options.offline:
            raise
        if options.model_set in ("m2", "m3"):
            prompt = (f"首次使用需初始化 {options.model_set} 五折权重（约 205 MB）。"
                      "可用 --init-weights --from-dir PATH 本地导入。"
                      "现在查找本地权重，缺失时从 GitHub Release weights-v2 下载？[Y/n] ")
        else:
            action = "并派生 lat 有界纬度模型" if options.model_set == "lat" else ""
            prompt = f"现在下载约 160 MB 的 V1 基础权重（支持 hf-mirror 回退）{action}？[Y/n] "
        answer = input(prompt)
        if answer.strip().lower() not in ("", "y", "yes"):
            return 0
        status = subprocess.run(init).returncode
        if status:
            return status
    else:
        if options.model_set == "lat" and not all(_valid_lat(p) for p in paths):
            if options.offline:
                raise ValueError("lat 权重与有界纬度模型不匹配，请运行 --init-weights --force 重建有界纬度五折权重")
            answer = input("检测到旧版或失效的 lat 权重，现在重建有界纬度五折模型？[Y/n] ")
            if answer.strip().lower() not in ("", "y", "yes"):
                return 0
            status = subprocess.run(init).returncode
            if status:
                return status
    continuous = sys.stdin.isatty()
    while True:
        entry = input("\n暖心测压  1 葵花圆盘内活跃气旋，3 手填坐标或路径，4 历史编号或路径文件。\n"
                      "也可拖入 .DAT / .DAT.bz2 文件或目录，回车或 q 退出。文件或选项：").strip()
        if entry.lower() in ("", "q"):
            return 0
        try:
            if entry == "1":
                if options.offline:
                    raise ValueError("离线模式不能查询活跃风暴。")
                center, name, active = select_storm(command, with_meta=True)
                status = warm_measure(command, options, center=center, name=name, utc="latest", active=active)
            elif entry == "4":
                status = warm_history(command, options, continuous)
                if status == "q" or (status == "b" and not continuous):
                    return 0
            else:
                status = warm_manual(command, options, entry)
            if not continuous:
                return status
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            if not continuous:
                raise
            print(exc, file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dvorak", dest="mode", action="store_const", const="1", help="自动德法")
    modes.add_argument("--microwave", dest="mode", action="store_const", const="2", help="微波制图")
    modes.add_argument("--cloud", dest="mode", action="store_const", const="3", help="云图制图")
    modes.add_argument("--warm-core", dest="mode", action="store_const", const="4", help="暖心测压")
    parser.add_argument("--no-preview", action="store_true", help="保存后不打开图片")
    parser.add_argument("--auto-fix", action=argparse.BooleanOptionalAction, help="德法自动定心")
    mw = parser.add_argument_group("微波制图")
    mw.add_argument("--demo", action="store_true", help="直接绘制随附的 AMSR2 示例")
    mw.add_argument("--auto-center", action=argparse.BooleanOptionalAction, default=True)
    mw.add_argument("--comparison", action="store_true", help="四联诊断图")
    mw.add_argument("--sensor", default="auto", help="仪器类型")
    mw.add_argument("--center", nargs=2, metavar=("LAT", "LON"), help="本地文件裁图中心")
    cloud = parser.add_argument_group("云图制图")
    cloud.add_argument("--sat", choices=tuple(CLOUD_SATS), default="himawari", help="在线云图卫星")
    cloud.add_argument("--no-coast", action="store_true", help="不叠加海岸线")
    cloud.add_argument("--no-target", action="store_true", help="只使用全圆盘扫描")
    warm = parser.add_argument_group("暖心测压")
    warm.add_argument("--model-set", choices=("m2", "m3", "lat", "v1"), default="m2")
    warm.add_argument("--from-dir", help="初始化时从本地目录导入 m2 或 m3 五折权重")
    warm.add_argument("--offline", action="store_true", help="仅用本地权重和扫描")
    warm.add_argument("--poci", type=float, help="最外围闭合等压线气压 hPa")
    warm.add_argument("--init-weights", action="store_true", help="初始化五折权重后退出")
    warm.add_argument("--force", action="store_true", help="初始化时重新导入 Gen-2 权重或派生 lat")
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
            mode = options.mode or input("1 自动德法 / 2 微波制图 / 3 云图制图 / 4 暖心测压（直接回车退出）：").strip()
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
                return run_microwave(options)
            elif mode == "3":
                return run_cloud(options)
            elif mode == "4":
                return run_warm_core(options)
            else:
                raise ValueError("请选择 1、2、3 或 4。")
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
