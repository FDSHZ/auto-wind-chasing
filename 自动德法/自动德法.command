#!/bin/zsh
set -eu
root="${0:A:h}"
python="$root/../微波制图/.venv/bin/python"
demo=0
fix=()
preview=(--preview)
for flag in "$@"; do
  case "$flag" in
    --auto-fix|--no-auto-fix) fix+=("$flag") ;;
    --demo) demo=1 ;;
    --no-preview) preview=() ;;
    *) print -u2 "未知选项 $flag"; exit 2 ;;
  esac
done

demo_file=""
cleanup() {
  local result=$?
  if [[ -n "$demo_file" ]]; then
    rm -f "$demo_file"
  fi
  if (( !demo )) && [[ -t 0 ]]; then
    print -u2 "按回车结束…"
    IFS= read -r reply || true
  fi
  return "$result"
}
trap cleanup EXIT

if (( !demo )); then
  print -u2 "回车运行舒力基示例，1 查询活跃风暴，2 指定历史单帧，3 历史台风全自动复盘，4 风暴档案改名"
  print -u2 "也可直接拖入同一时次的 .DAT 或 .DAT.bz2 文件"
  IFS= read -r entry
  if [[ -n "$entry" ]]; then
    "$python" "$root/dvorak_dt.py" "${fix[@]}" "${preview[@]}" --print-bulletin --interactive "$entry"
    exit 0
  fi
fi

if (( ! ${#fix[@]} )); then
  fix=(--auto-fix)
fi
demo_file=$(mktemp "$root/.demo.XXXXXXXX")
print -r -- '[
  {"utc":"2021-04-16T18:00Z","FT":6.0},
  {"utc":"2021-04-17T00:00Z","FT":6.5},
  {"utc":"2021-04-17T06:00Z","FT":6.5},
  {"utc":"2021-04-17T12:00Z","FT":7.0}
]' > "$demo_file"
"$python" "$root/dvorak_dt.py" "${fix[@]}" "${preview[@]}" \
  --print-bulletin --storm demo --utc 2021-04-17T18:00 --center 12.7 128.3 --trend D \
  --history-file "$demo_file" --dry-run \
  --output "$root/出图/测试/demo_20210417_1800_B13_BD.png"
