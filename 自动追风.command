#!/bin/zsh
set -eu
root="${0:A:h}"
if [[ -n ${ZHUIFENG_PYTHON:-} ]] && command -v "$ZHUIFENG_PYTHON" >/dev/null; then
  exec "$ZHUIFENG_PYTHON" "$root/zhuifeng.py" "$@"
fi
for prefix in "${VIRTUAL_ENV:-}" "${CONDA_PREFIX:-}" "$root/.venv"; do
  if [[ -n "$prefix" && -x "$prefix/bin/python" ]]; then
    exec "$prefix/bin/python" "$root/zhuifeng.py" "$@"
  fi
done
for interpreter in python3 python; do
  if command -v "$interpreter" >/dev/null; then
    exec "$interpreter" "$root/zhuifeng.py" "$@"
  fi
done
print -u2 '找不到 Python。请安装 Python 3 或设置 ZHUIFENG_PYTHON。'
exit 1
