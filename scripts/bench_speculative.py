# -*- coding: utf-8 -*-
"""M2 基准：MTP 投机解码的接受率与加速比。

M2 的目标是"生成提速 2×"，验收看三件事：
1. **正确性**：贪心（temperature=0）下，投机输出必须与普通 generate 逐 token 一致
2. **接受率**：草稿被主模型接受的比例，决定加速上限（理论加速 = 1 + 接受率）
3. **实际加速**：墙钟耗时对比，受 MTP 前向开销影响，通常低于理论上限

用法：
    python scripts/bench_speculative.py --ckpt checkpoints-base-sft-np/latest.pt --max_new 128
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xingchen import XingChen, generate, load_config  # noqa: E402
from xingchen.generation import generate_speculative  # noqa: E402
from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402

PROMPTS = [
    "问：你好\n答：",
    "问：什么是水\n答：",
    "问：中国的首都是哪里\n答：",
    "问：写一句描写春天的话\n答：",
    "问：1+1等于几\n答：",
    "问：太阳为什么从东边升起\n答：",
    "问： Python 里怎么读取文件\n答：",
    "问：解释一下什么是光合作用\n答：",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "mix-run.yaml"))
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=2, help="每个 prompt 重复几次取中位数")
    ap.add_argument("--warmup", type=int, default=2, help="预热轮数（不计入统计）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = load_config(args.config)
    cfg.model.vocab_size = ck["config"]["model"]["vocab_size"]
    model = XingChen(cfg.model).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = ByteBPETokenizer.load(ck["tokenizer_path"])
    print(f"ckpt iter {ck.get('iter')} | {device} | vocab {tok.vocab_size:,}")

    if not hasattr(model, "mtp_forward") or model.mtp is None:
        print("[FATAL] 这个 ckpt 没有 MTP 分支，无法投机解码")
        return 2
    print(f"MTP 已启用：loss_weight={cfg.model.mtp.loss_weight}\n")

    # 预热
    ids0 = tok.encode(PROMPTS[0])
    with torch.no_grad():
        for _ in range(args.warmup):
            generate(model, ids0, max_new_tokens=16, temperature=0.0,
                     repetition_penalty=1.0, no_repeat_ngram_size=0, eos_id=tok.eos_id)
            generate_speculative(model, ids0, max_new_tokens=16, temperature=0.0, eos_id=tok.eos_id)

    rows = []
    diverged: list[int] = []
    all_drafts = all_accepted = 0
    t_base_all: list[float] = []
    t_spec_all: list[float] = []

    for pi, prompt in enumerate(PROMPTS):
        ids = tok.encode(prompt, add_bos=True)
        tb: list[float] = []
        ts: list[float] = []
        out_base = out_spec = None
        stats = None

        for _ in range(args.repeat):
            # 必须关掉重复惩罚和 n-gram 禁用：generate_speculative 没有这两个功能，
            # 不关的话两边输出的 token 选择规则都不一样，既无法比正确性，也会虚高加速比。
            t0 = time.perf_counter()
            with torch.no_grad():
                out_base = generate(model, ids, max_new_tokens=args.max_new,
                                    temperature=0.0, repetition_penalty=1.0,
                                    no_repeat_ngram_size=0, eos_id=tok.eos_id)
            tb.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            with torch.no_grad():
                out_spec, stats = generate_speculative(
                    model, ids, max_new_tokens=args.max_new,
                    temperature=0.0, eos_id=tok.eos_id)
            ts.append(time.perf_counter() - t0)

        a_ids, b_ids = list(out_base), list(out_spec)
        n_min = min(len(a_ids), len(b_ids))
        diverge = next((i for i in range(n_min) if a_ids[i] != b_ids[i]), None)
        prefix_same = diverge is None
        same = (a_ids == b_ids)
        n_new = len(a_ids) - len(ids)
        acc_rate = stats["accepted"] / max(1, stats["drafts"])
        all_drafts += stats["drafts"]
        all_accepted += stats["accepted"]
        tb_ms = statistics.median(tb) * 1000
        ts_ms = statistics.median(ts) * 1000
        speed = tb_ms / ts_ms
        t_base_all.append(tb_ms)
        t_spec_all.append(ts_ms)
        if same:
            verdict = "✓ 完全一致"
        elif prefix_same:
            verdict = f"前缀同，长度差 {len(a_ids)-len(b_ids):+d}"
        else:
            verdict = f"✗ 第{diverge}位分叉"
        rows.append((pi, n_new, verdict, acc_rate, tb_ms, ts_ms, speed))
        diverged.append(0 if prefix_same else 1)

    print(f"{'#':>2} {'新token':>7} {'对比':>18} {'接受率':>7} {'普通ms':>8} {'投机ms':>8} {'加速':>6}")
    for pi, n, verdict, acc, tb, ts, sp in rows:
        print(f"{pi:>2} {n:>7} {verdict:>18} {acc:>6.1%} "
              f"{tb:>8.0f} {ts:>8.0f} {sp:>5.2f}x")

    total_acc = all_accepted / max(1, all_drafts)
    avg_speed = statistics.median(t_base_all) / statistics.median(t_spec_all)
    n_same = len(rows) - sum(diverged)
    print()
    print(f"总计：{len(rows)} 个 prompt，输出一致 {n_same}/{len(rows)}")
    print(f"  草稿 {all_drafts:,} 个，接受 {all_accepted:,} 个 → 接受率 {total_acc:.1%}")
    print(f"  理论加速上限 1+接受率 = {1+total_acc:.2f}x")
    print(f"  实测中位加速 = {avg_speed:.2f}x")
    print()
    if n_same < len(rows):
        print("  ⚠️ 有输出不一致，投机解码不能启用（贪心必须逐 token 相同）")
    elif avg_speed >= 1.5:
        print("  ✅ 达到 M2 的一半以上，可以接入 chat.py")
    elif avg_speed >= 1.2:
        print("  ⚠️ 有加速但不足 1.5x，建议先看接受率是否可提升")
    else:
        print("  ❌ 加速不明显，MTP 分支可能没训好，不值得启用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
