#!/usr/bin/env bash
# 星辰 - 停止训练 / 看门狗 / 面板（只杀这三个，不动其它 python 进程）
#
# 与 Windows 版 halt_train.ps1 的差别：多一步 SIGKILL 兜底，
# 因为 Linux 上被挂起的进程收到 SIGTERM 也可能不退出（比如卡在 CUDA 调用里）。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PATTERNS=("python.*scripts/train\.py" "python.*scripts/temp_watch\.py" "python.*scripts/monitor\.py")
NAMES=("训练" "看门狗" "面板")

found=0
for i in "${!PATTERNS[@]}"; do
    pids="$(pgrep -f "${PATTERNS[$i]}" || true)"
    if [[ -n "$pids" ]]; then
        echo "停止${NAMES[$i]}：$(echo "$pids" | tr '\n' ' ')"
        kill $pids 2>/dev/null || true
        found=1
    fi
done

if [[ $found -eq 0 ]]; then
    echo "没有在跑的训练相关进程。"
    rm -f .train.pid .watchdog.pid .monitor.pid
    exit 0
fi

# 等 5 秒让进程自己收尾（会写最后一个 ckpt 的临时文件清理）
sleep 5

for i in "${!PATTERNS[@]}"; do
    pids="$(pgrep -f "${PATTERNS[$i]}" || true)"
    if [[ -n "$pids" ]]; then
        echo "强制结束${NAMES[$i]}：$(echo "$pids" | tr '\n' ' ')"
        kill -9 $pids 2>/dev/null || true
    fi
done

rm -f .train.pid .watchdog.pid .monitor.pid
echo "已停止。"
