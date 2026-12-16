#!/bin/zsh
set -eu
root="${0:A:h}"
python="$root/../微波制图/.venv/bin/python"
fix=()
preview=(--preview)
for flag in "$@"; do
  case "$flag" in
    --auto-fix|--no-auto-fix) fix+=("$flag") ;;
    --no-preview) preview=() ;;
    *) print -u2 "未知选项 $flag"; exit 2 ;;
  esac
done

print -u2 "1 查询活跃风暴，2 指定历史单帧，3 历史台风全自动复盘，4 风暴档案改名，直接回车退出"
print -u2 "也可直接拖入同一时次的 .DAT 或 .DAT.bz2 文件"
IFS= read -r entry || exit 0
[[ -n "$entry" ]] || exit 0

if [[ -t 0 ]]; then
  trap 'print -u2 "按回车结束…"; IFS= read -r reply || true' EXIT
fi
"$python" "$root/dvorak_dt.py" "${fix[@]}" "${preview[@]}" --print-bulletin --interactive "$entry"
