#!/usr/bin/env bash
# 星辰 - 启动训练（自动续训：有 latest.pt 就接着跑，不清空日志）
#
# 与 Windows 版 launch_run.ps1 的差别：
#   1. 输出重定向到 train.out，不再依赖控制台 —— 从根上避免"点一下窗口训练就停"
#   2. 用 setsid 脱离终端，关掉 SSH 也不会被杀
#   3. 同时启动看门狗和面板
#
# 用法：
#   ./launch_run.sh                    # 默认 configs/mix-run.yaml
#   CFG=configs/mix-g05.yaml ./launch_run.sh
#   PY=/opt/conda/bin/python ./launch_run.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${PY:-python3}"
CFG="${CFG:-configs/mix-run.yaml}"
OUT_DIR="${OUT_DIR:-checkpoints-base-run}"
TRAIN_LOG="${TRAIN_LOG:-train.out}"
WATCH_LOG="${WATCH_LOG:-temp_watch.log}"
MON_LOG="${MON_LOG:-monitor.out}"

mkdir -p "$OUT_DIR"

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[FATAL] 找不到 Python：$PY（用 PY=/path/to/python 指定）"
    exit 2
fi

if pgrep -f "python.*scripts/train\.py" >/dev/null 2>&1; then
    echo "[跳过] 训练已在运行：$(pgrep -f 'python.*scripts/train\.py' | tr '\n' ' ')"
else
    LATEST="$OUT_DIR/latest.pt"
    RESUME_ARGS=()
    if [[ -f "$LATEST" ]]; then
        RESUME_ARGS=(--resume "$LATEST")
        echo "[续训] 检测到 $LATEST，从存档点接着跑（日志保留）"
    else
        echo "[新训] 未检测到 latest.pt，从头开始"
    fi

    echo "[启动] $CFG"
    # setsid：新会话，SSH 断开不影响；nohup 双保险
    setsid nohup "$PY" -u scripts/train.py --config "$CFG" "${RESUME_ARGS[@]}" \
        >> "$TRAIN_LOG" 2>&1 &
    echo $! > .train.pid
    echo "[PID ] $(cat .train.pid)，日志 $TRAIN_LOG"

    echo "[等待] 30 秒加载模型……"
    sleep 30
    if ! kill -0 "$(cat .train.pid)" 2>/dev/null; then
        echo "[FAIL] 训练进程已退出，看日志最后 20 行："
        tail -20 "$TRAIN_LOG"
        exit 1
    fi
fi

if ! pgrep -f "python.*scripts/temp_watch\.py" >/dev/null 2>&1; then
    setsid nohup "$PY" -u scripts/temp_watch.py >> "$WATCH_LOG" 2>&1 &
    echo $! > .watchdog.pid
    echo "[看门狗] 已启动（80C 暂停 / 90C 终止）"
else
    echo "[看门狗] 已在运行"
fi

if ! pgrep -f "python.*scripts/monitor\.py" >/dev/null 2>&1; then
    setsid nohup "$PY" -u scripts/monitor.py --log "$OUT_DIR/train_log.jsonl" >> "$MON_LOG" 2>&1 &
    echo $! > .monitor.pid
    echo "[面板] http://127.0.0.1:8765"
else
    echo "[面板] 已在运行"
fi

sleep 2
echo
echo "=== 状态 ==="
pgrep -af "python.*scripts/(train|temp_watch|monitor)\.py" || echo "（没有相关进程）"
echo
echo "看日志：tail -f $TRAIN_LOG"
echo "看进度：tail -f $OUT_DIR/train_log.jsonl"
