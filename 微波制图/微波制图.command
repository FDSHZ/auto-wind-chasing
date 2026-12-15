#!/bin/zsh
set -eu
setopt EXTENDED_GLOB
root="${0:A:h}"
python="$root/.venv/bin/python"
run_demo=0
auto_center=1
skip_preview=0
layout=native
sensor=auto
center=()

while (( $# )); do
  case "$1" in
    --demo) run_demo=1 ;;
    --no-auto-center) auto_center=0 ;;
    --auto-center) auto_center=1 ;;
    --no-preview) skip_preview=1 ;;
    --comparison) layout=comparison ;;
    --sensor)
      (( $# >= 2 )) || { print -u2 '请在 --sensor 后填仪器类型。'; exit 2; }
      sensor="$2"
      shift
      ;;
    --center)
      (( $# >= 3 )) || { print -u2 '请在 --center 后依次填纬度和经度。'; exit 2; }
      center=(--center "$2" "$3")
      shift 2
      ;;
    *) print -u2 -r -- "无法识别的参数：$1"; exit 2 ;;
  esac
  shift
done

finish() {
  if [[ -t 0 ]]; then
    printf '\n按回车结束…'
    IFS= read -r _ || true
  fi
}

if [[ ! -x "$python" ]]; then
  print -u2 -r -- '找不到追风文件夹中的 Python 环境。请确认 .venv 文件夹仍在这里。'
  finish
  exit 1
fi

input=''
if (( ! run_demo )); then
  printf '\n输入 1 选择全球活跃气旋，输入 3 手填经纬度，自动下载最近微波过境。\n'
  printf '\n89 / 91 GHz 微波制图\n\n回车运行单幅色块示例，输入 2 运行四联诊断示例。\n也可以把自己的 .nc、.h5、.h5.gz、.npz 或 NOAA CLASS .NS 文件从 Finder 拖到这里，再按回车。\n\n文件或选项：'
  IFS= read -r input || exit 0
  input=${${input##[[:space:]]#}%%[[:space:]]#}
fi
if [[ "$input" == 2 ]]; then
  layout=comparison
  input=''
fi

mkdir -p -- "$root/出图"
timestamp=$(/bin/date '+%Y%m%d_%H%M%S')
if [[ "$input" == 1 || "$input" == 3 ]]; then
  args=(--nrt --sensor "$sensor")
  if [[ "$input" == 1 ]]; then
    printf '正在查询 JMA / JTWC…\n'
    storms=$("$python" "$root/microwave_hd.py" --list-storms)
    if ! selection=$("$python" -c '
import json, sys
data = json.loads(sys.argv[1])
print(data["status"], file=sys.stderr)
rows = data["storms"]
if not rows:
    sys.exit("请试用选项 3 手填经纬度。")
for i, row in enumerate(rows, 1):
    print(i, row["source"], row["id"], row["name"], row["utc"], *row["center"], file=sys.stderr)
print("请选择序号并回车：", end="", file=sys.stderr, flush=True)
choice = input().strip()
if not choice.isdecimal() or not 1 <= int(choice) <= len(rows):
    sys.exit("序号无效。")
row = rows[int(choice)-1]
print(*row["center"])
print(row["id"], row["name"])
' "$storms"); then
      finish
      exit 1
    fi
    coords=(${(f)selection})
    args+=(--center ${=coords[1]} --storm-name "$coords[2]")
  else
    printf '纬度 经度 [UTC]，例如 -12.5 150.2 2026-01-26T02:44Z（省略时间取最新）：'
    IFS=$' \t' read -r lat lon utc || exit 0
    args+=(--center "$lat" "$lon" --utc "${utc:-latest}")
  fi
elif [[ -z "$input" ]]; then
  label='热带大西洋  /  2026-01-26 约 02:44 UTC'
  args=("$root/示例数据/AMSR2_海上对流_20260126T0244Z_89GHz.h5" --center -6.16 -21.80 --label "$label")
  if [[ "$layout" == native ]]; then
    args+=(--width-km 93 --channel PCT)
  else
    args+=(--width-km 220 --channel H --range 125 265)
  fi
else
  if [[ ! -f "$input" ]]; then
    input="${(Q)input}"
  fi
  if [[ "$input" == '~/'* ]]; then
    input="$HOME/${input#\~/}"
  fi
  if [[ ! -f "$input" ]]; then
    print -u2 -r -- "找不到文件：$input"
    finish
    exit 1
  fi
  if [[ "$sensor" == auto ]]; then
    printf '仪器（回车自动，也可填 AMSR2、AMSR3、GMI、F16、F17、F18 或 MWI）：'
    IFS= read -r sensor || exit 0
    sensor="${sensor:-auto}"
  fi
  if [[ "$layout" == native ]]; then
    printf '版式（回车用单幅色块图，输入 2 用四联诊断图）：'
    IFS= read -r style || exit 0
    if [[ "$style" == 2 ]]; then
      layout=comparison
    fi
  fi
  default_channel=PCT
  default_width=100
  if [[ "$layout" == comparison ]]; then
    default_channel=H
    default_width=220
  fi
  printf '通道 H、V 或 PCT（回车默认 %s）：' "$default_channel"
  IFS= read -r channel || exit 0
  channel="${${channel:-$default_channel}:u}"
  printf '画面宽度，单位 km（回车默认 %s）：' "$default_width"
  IFS= read -r width || exit 0
  if (( ${#center[@]} == 0 )); then
    if (( auto_center )); then
      printf '回车优先使用文件内置中心，无内置中心则整轨搜索台风并精确定心。输入纬度 经度可在附近自动吸附微波中心。\n末尾加「固定」或 lock 可锁定坐标，例如 12.5 130.2 固定。\n'
    else
      printf '自动定心已关闭。回车使用文件内置中心，无内置中心则使用扫描带中部。\n'
    fi
    printf '裁图中心（纬度 经度，南纬、西经用负数）：'
    IFS=$' \t' read -r center_lat center_lon suffix || exit 0
    case "$suffix" in
      固定|lock) auto_center=0 ;;
      '') ;;
      *) print -u2 '坐标后只能追加「固定」或 lock。'; finish; exit 2 ;;
    esac
    if [[ -n "$center_lat" && -z "$center_lon" ]]; then
      print -u2 -r -- '裁图中心需要两个数字，例如 -9.45 -163.8。'
      finish
      exit 2
    fi
    if [[ -n "$center_lat" ]]; then
      center=(--center "$center_lat" "$center_lon")
    fi
  fi
  printf '图上的风暴名称或过境时刻（可直接回车）：'
  IFS= read -r label || exit 0
  args=("$input" --sensor "$sensor" --width-km "${width:-$default_width}"
        --channel "$channel" --label "$label" "${center[@]}")
fi

if [[ -n "$input" ]] && (( auto_center )); then
  args+=(--auto-center)
fi
if [[ "$layout" == native ]]; then
  name='单幅色块'
else
  name='四联诊断'
fi
output="$root/出图/微波_${name}_${timestamp}_${RANDOM}.png"
printf '\n正在生成%s图…\n' "$name"
if ! "$python" "$root/microwave_hd.py" "${args[@]}" --layout "$layout" --zh --out "$output"; then
  print -u2 -r -- '出图失败。请根据上面的提示核对文件和扫描范围。'
  finish
  exit 1
fi

printf '\n已保存到：%s\n' "$output"
if (( ! skip_preview )); then
  /usr/bin/open "$output" || print -u2 -r -- '图片已保存，可以从「出图」文件夹打开。'
fi
finish
