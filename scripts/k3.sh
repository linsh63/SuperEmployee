#!/usr/bin/env bash
# One terminal: enter credentials once, then detach the whole experience stack.
set -euo pipefail
K3_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/home/linsih/.local/bin:$PATH"
K3_ACTION="${1:-start}"
case "$K3_ACTION" in
  start|restart) source "$K3_SCRIPT_ROOT/scripts/k3-experience-env.sh" ;;
  status|stop) ;;
  *) printf '用法：bash scripts/k3.sh [start|status|stop|restart]\n' >&2; exit 2 ;;
esac
exec /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B \
  "$K3_SCRIPT_ROOT/scripts/k3_stack.py" "$K3_ACTION"
