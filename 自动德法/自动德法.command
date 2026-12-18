#!/bin/zsh
launcher="${0:A:h:h}/自动追风.command"
if [[ ! -f "$launcher" ]]; then
  print -u2 '找不到根目录启动器，请从完整的追风目录运行。直接回车退出'
  IFS= read -r entry || exit 0
  [[ -z "$entry" ]] && exit 0
  exit 1
fi
exec "$launcher" --dvorak "$@"
