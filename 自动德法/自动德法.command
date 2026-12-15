#!/bin/zsh
set -eu
root="${0:A:h}"
python="$root/../微波制图/.venv/bin/python"
demo=0
fix=--auto-fix
preview=(--preview)
for flag in "$@"; do
  case "$flag" in
    --no-auto-fix) fix=--no-auto-fix ;;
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
    print "按回车结束…"
    IFS= read -r reply || true
  fi
  return "$result"
}
trap cleanup EXIT

if (( !demo )); then
  print "回车运行舒力基示例，1 查询活跃风暴，2 指定历史时次"
  print "也可直接拖入同一时次的 .DAT 或 .DAT.bz2 文件"
  IFS= read -r entry
  if [[ -n "$entry" ]]; then
    "$python" "$root/dvorak_dt.py" "$fix" "${preview[@]}" --interactive "$entry"
    exit 0
  fi
fi

demo_file=$(mktemp "$root/.demo.XXXXXXXX")
print -r -- '[
  {"utc":"2021-04-16T18:00Z","FT":6.0},
  {"utc":"2021-04-17T00:00Z","FT":6.5},
  {"utc":"2021-04-17T06:00Z","FT":6.5},
  {"utc":"2021-04-17T12:00Z","FT":7.0}
]' > "$demo_file"
"$python" "$root/dvorak_dt.py" "$fix" "${preview[@]}" \
  --storm demo --utc 2021-04-17T18:00 --center 12.7 128.3 --trend D \
  --history-file "$demo_file" --dry-run \
  --output "$root/出图/测试/demo_20210417_1800_B13_BD.png"
