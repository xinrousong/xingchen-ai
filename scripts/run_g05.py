# -*- coding: utf-8 -*-
"""G0.5 一键流程：扩词表 → 重排 ckpt → 重编码 bin → 生成配置。

设计原则：**每一步都可单独执行、可跳过、可回滚**。默认不覆盖任何现有文件：
- 新词表写到 data/mix/tokenizer-v3-24576-v2rule.json
- 新 ckpt 写到 checkpoints-base-run/latest-v3.pt
- 新 bin 写到 data/mix-v3/
- 新配置写到 configs/mix-g05.yaml

用法
----
    # 先看计划（不动任何文件）
    python scripts/run_g05.py --dry-run

    # 依次执行全部步骤（G0 训完后）
    python scripts/run_g05.py

    # 只跑某一步
    python scripts/run_g05.py --only tokenizer
    python scripts/run_g05.py --only ckpt
    python scripts/run_g05.py --only bins
    python scripts/run_g05.py --only config

前置
----
G0 必须已经训完（train_log.jsonl 末尾出现 {"type":"done"}）。未完成时脚本会拒绝执行，
除非显式加 --allow-unfinished。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

TOK_OLD = ROOT / "data" / "mix" / "tokenizer.json"
TOK_NEW = ROOT / "data" / "mix" / "tokenizer-v3-24576-v2rule.json"
CKPT_OLD = ROOT / "checkpoints-base-run" / "latest.pt"
CKPT_NEW = ROOT / "checkpoints-base-run" / "latest-v3.pt"
BIN_DIR = ROOT / "data" / "mix-v3"
CFG_NEW = ROOT / "configs" / "mix-g05.yaml"
LOG = ROOT / "checkpoints-base-run" / "train_log.jsonl"
SPEC = ROOT / "data" / "mix-spec.json"
CORPUS_SAMPLE = ROOT / "data" / "mix" / "_g05_train_sample.txt"

CORPUS_PARTS = [
    ("../corpus-v2/corpus/pretrain_embed_zh.txt", 2_500_000),
    ("../corpus-v2/corpus/pretrain_book_zh.txt", 1_300_000),
    ("../corpus-v2/corpus/pretrain_en_edu_b13.txt", 3_100_000),
    ("../corpus-v2/corpus/pretrain_code.txt", 1_300_000),
    ("../corpus-v2/corpus/pretrain_math.txt", 500_000),
]


def run(cmd: list[str], desc: str) -> bool:
    print(f"\n=== {desc} ===")
    print("  " + " ".join(str(c) for c in cmd))
    rc = subprocess.call([str(c) for c in cmd], cwd=str(ROOT))
    if rc != 0:
        print(f"[FAIL] {desc} 返回 {rc}")
        return False
    return True


def g0_finished() -> tuple[bool, str]:
    if not LOG.exists():
        return False, "找不到 train_log.jsonl"
    last = ""
    with open(LOG, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                last = line
    try:
        rec = json.loads(last)
    except Exception:
        return False, "日志末行无法解析"
    if rec.get("type") == "done":
        return True, f"已完成 {rec.get('iters')} 步"
    return False, f"末条是 {rec.get('type')} iter={rec.get('iter')}，尚未完成"


def step_tokenizer() -> bool:
    if TOK_NEW.exists():
        print(f"[跳过] 词表已存在：{TOK_NEW.name}")
        return True
    if not CORPUS_SAMPLE.exists():
        print("[准备] 按配比拼接训练样本")
        with open(CORPUS_SAMPLE, "wb") as out:
            for rel, nbytes in CORPUS_PARTS:
                p = (ROOT / rel).resolve()
                if not p.exists():
                    print(f"[警告] 缺少语料 {p}，跳过")
                    continue
                with open(p, "rb") as f:
                    out.write(f.read(nbytes))
        print(f"      样本 {CORPUS_SAMPLE.stat().st_size/1e6:.1f} MB")
    return run([PY, "scripts/extend_tokenizer.py",
                "--tok", str(TOK_OLD),
                "--corpus", str(CORPUS_SAMPLE),
                "--train-mb", "10", "--add", "8192", "--piece-rule", "v2",
                "--out", str(TOK_NEW)], "扩词表（v2 规则 + 追加 8192 条）")


def step_ckpt() -> bool:
    if CKPT_NEW.exists():
        print(f"[跳过] 新 ckpt 已存在：{CKPT_NEW.name}")
        return True
    if not TOK_NEW.exists():
        print("[FAIL] 词表不存在，先跑 --only tokenizer")
        return False
    return run([PY, "scripts/remap_embedding.py",
                "--ckpt", str(CKPT_OLD),
                "--old-tok", str(TOK_OLD),
                "--new-tok", str(TOK_NEW),
                "--out", str(CKPT_NEW)], "重排 ckpt 的 embedding 与优化器状态")


def step_bins(workers: int) -> bool:
    if not TOK_NEW.exists():
        print("[FAIL] 词表不存在，先跑 --only tokenizer")
        return False
    return run([PY, "scripts/reencode_bins.py",
                "--spec", str(SPEC),
                "--tokenizer", str(TOK_NEW),
                "--out-dir", str(BIN_DIR),
                "--workers", str(workers)], "用新词表重编码全部 bin")


def step_config() -> bool:
    if not (BIN_DIR / "manifest.json").exists():
        print("[FAIL] 新 manifest 不存在，先跑 --only bins")
        return False
    man = json.loads((BIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    src = [s for s in man["sources"]]
    lines = [
        "# G0.5：扩词表后的适应阶段（由 scripts/run_g05.py 生成）",
        "# 词表 24,576 + v2 预切分；从 G0 的 ckpt 重排后继续训，让新 merge 的 embedding 适应。",
        "",
        "name: xingchen-base-g05",
        "",
        "model:",
        "  vocab_size: 24576",
        "  dim: 768",
        "  n_layers: 10",
        "  n_heads: 12",
        "  ffn: moe",
        "  first_k_dense: 1",
        "  dense_intermediate: 1920",
        "  tie_embeddings: true",
        "  mla:",
        "    q_lora_rank: 512",
        "    kv_lora_rank: 256",
        "    qk_nope_head_dim: 64",
        "    qk_rope_head_dim: 32",
        "    v_head_dim: 64",
        "  moe:",
        "    n_routed: 12",
        "    n_shared: 2",
        "    top_k: 4",
        "    expert_dim: 384",
        "    balance_gamma: 0.001",
        "  mtp:",
        "    enabled: true",
        "    loss_weight: 0.3",
        "  hc:",
        "    enabled: true",
        "    n_streams: 2",
        "    sinkhorn_iters: 6",
        "    alpha_init: 0.01",
        "",
        "train:",
        "  seq_len: 512",
        "  batch_size: 8",
        "  grad_accum: 1",
        "  max_iters: 61000          # 约 2.5 亿 token，只做适应不做重学",
        "  lr: 0.0001                # 比 G0 低，避免冲掉已学内容",
        "  min_lr: 0.00001",
        "  warmup_iters: 1000",
        "  weight_decay: 0.1",
        "  grad_clip: 1.0",
        "  eval_interval: 2000",
        "  ckpt_interval: 4000",
        "  keep_ckpts: 3",
        "  log_interval: 10",
        "  sample_interval: 10000",
        "  amp: bf16",
        "  grad_checkpoint: true",
        "  ce_chunk: 256",
        "  out_dir: checkpoints-base-g05",
        "",
        "data:",
        f"  tokenizer_path: {man['tokenizer']['path']}",
        f"  val_bin: {src[0]['val_bin']}",
        "  sources:",
    ]
    for s in src:
        lines.append(f"  - path: {s['train_bin']}")
        lines.append(f"    weight: {s['weight']:.4f}")
    lines.append("  val_sources:")
    for s in src:
        lines.append(f"  - path: {s['val_bin']}")
        lines.append(f"    name: {s['name']}")
    CFG_NEW.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[配置] 已写入 {CFG_NEW.relative_to(ROOT)}")
    print(f"       模型 172.7M / 每步 {512*8} token / 61,000 步 ≈ 2.5 亿 token")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["tokenizer", "ckpt", "bins", "config"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-unfinished", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ok, msg = g0_finished()
    print(f"[G0 状态] {msg}")
    if not ok and not args.allow_unfinished and not args.dry_run:
        print("\n[拒绝执行] G0 还没训完。扩词表会让当前 bin 与 ckpt 的词表不一致。")
        print("           确认要提前做，加 --allow-unfinished；只想看计划用 --dry-run。")
        return 2

    plan = [
        ("tokenizer", "扩词表 16,384 → 24,576（v2 规则）", step_tokenizer),
        ("ckpt", "重排 ckpt：embedding + 优化器状态", step_ckpt),
        ("bins", "重编码全部 bin 到 data/mix-v3", lambda: step_bins(args.workers)),
        ("config", "生成 configs/mix-g05.yaml", step_config),
    ]

    if args.dry_run:
        print("\n=== 计划 ===")
        for key, desc, _ in plan:
            mark = "（跳过：已完成）" if key == "tokenizer" and TOK_NEW.exists() else ""
            print(f"  [{key:<9}] {desc}{mark}")
        print("\n执行顺序有依赖：tokenizer → ckpt → bins → config")
        return 0

    for key, desc, fn in plan:
        if args.only and args.only != key:
            continue
        if not fn():
            print(f"\n[中止] 步骤 {key} 失败，后续步骤未执行。")
            return 1

    print("\n" + "=" * 60)
    print("G0.5 准备完成。接下来：")
    print(f"  1. 确认 {CFG_NEW.name} 里的 data 段路径正确")
    print("  2. 启动续训（会自动带 --resume）：")
    print(f"     {PY} -u scripts/train.py --config configs/mix-g05.yaml \\")
    print(f"         --resume checkpoints-base-run/latest-v3.pt")
    print("  3. 前 100 步看 loss：应接近 G0 结束时水平（3~4），不是 10.7")
    print("  4. 训练稳定后再删 data/mix/*.bin 释放磁盘")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
