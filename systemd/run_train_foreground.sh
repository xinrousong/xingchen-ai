#!/usr/bin/env bash
# systemd 的前台包装：判断续训、拼参数，然后 exec 成训练进程本身。
#
# 为什么不让 service 直接写 --resume：
#   systemd 的 ExecStart 不支持条件判断，而"有没有 latest.pt"必须在启动时才知道。
#   用脚本判断完再 exec，PID 会直接变成训练进程，systemd 才能正确追踪和重启。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-python3}"
CFG="${CFG:-configs/mix-run.yaml}"
OUT_DIR="${OUT_DIR:-checkpoints-base-run}"

ARGS=(-u scripts/train.py --config "$CFG")
if [[ -f "$OUT_DIR/latest.pt" ]]; then
    ARGS+=(--resume "$OUT_DIR/latest.pt")
    echo "[run] 续训：$OUT_DIR/latest.pt" >&2
else
    echo "[run] 无存档点，从头开始" >&2
fi

exec "$PY" "${ARGS[@]}"
