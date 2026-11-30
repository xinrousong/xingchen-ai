# -*- coding: utf-8 -*-
"""把 SFT 的 jsonl 编成 train_sft.py 需要的 tokens.bin + mask.bin。

为什么要单独写
--------------
现有的 `prepare_sft.py` 走的是另一套数据（拉 alpaca-zh + writings/qa），
而 M1.5 要用的是 `corpus-v2/corpus/sft_mix_b11.jsonl`（11,983 条，数学验证 + 代码 QA 的合并集），
且那批数据 10-29 编码时用的是**旧词表**（sha 8d602275），和当前 base 的新词表不匹配，不能直接拿来用。

mask 的约定（来自 prepare_sft.py）
----------------------------------
- 提示部分（"问：…答："）mask=0，不参与损失
- 回答部分 mask=1，末尾补 eos，参与损失

用法
----
    # 编码全部，并切 2% 做验证
    python scripts/build_sft_bin.py \
        --input ../corpus-v2/corpus/sft_mix_b11.jsonl \
        --tokenizer data/mix/tokenizer.json \
        --out_dir data/sft --val_ratio 0.02
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_sft import make_example  # noqa: E402
from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402


def load_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        if p.is_dir():
            files = sorted(p.glob("*.jsonl"))
        else:
            files = [p]
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="jsonl 文件或目录")
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "mix" / "tokenizer.json"))
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--val_ratio", type=float, default=0.02)
    ap.add_argument("--min_answer_tokens", type=int, default=4,
                    help="回答太短的样本丢掉（避免空答）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    paths = [Path(p) if Path(p).is_absolute() else (ROOT / p) for p in args.input]
    rows = load_rows(paths)
    print(f"[1/4] 读到 {len(rows):,} 条样本（{len(paths)} 个输入）")
    if not rows:
        print("[FATAL] 没有样本")
        return 2

    tok_path = Path(args.tokenizer)
    tok = ByteBPETokenizer.load(str(tok_path))
    print(f"[2/4] 词表 {tok.vocab_size:,}（规则 {tok.piece_rule}）")

    tok_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    used = skipped = 0
    for row in rows:
        q, a = make_example(row.get("instruction", ""), row.get("input", ""),
                            row.get("output", ""))
        if not q.strip() or not a.strip():
            skipped += 1
            continue
        q_ids = np.asarray(tok.encode(q), dtype=np.uint32)
        a_ids = np.asarray(tok.encode(a, add_eos=True), dtype=np.uint32)
        if len(a_ids) < args.min_answer_tokens:
            skipped += 1
            continue
        tok_parts.append(q_ids)
        tok_parts.append(a_ids)
        mask_parts.append(np.zeros(len(q_ids), dtype=np.uint8))
        mask_parts.append(np.ones(len(a_ids), dtype=np.uint8))
        used += 1

    tokens = np.concatenate(tok_parts)
    mask = np.concatenate(mask_parts)
    print(f"[3/4] 编码 {used:,} 条（跳过 {skipped:,}），token 流 {len(tokens):,}，"
          f"回答占比 {mask.mean()*100:.1f}%")

    if args.dry_run:
        print("[4/4] dry-run，未写文件")
        return 0

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_val = int(len(tokens) * args.val_ratio)
    if n_val > 512:
        train_tok, val_tok = tokens[:-n_val], tokens[-n_val:]
        train_mask, val_mask = mask[:-n_val], mask[-n_val:]
        np.asarray(val_tok, dtype=np.uint32).tofile(out / "val_tokens.bin")
        np.asarray(val_mask, dtype=np.uint8).tofile(out / "val_mask.bin")
        print(f"      验证集 {len(val_tok):,} token -> val_tokens.bin")
    else:
        train_tok, train_mask = tokens, mask

    np.asarray(train_tok, dtype=np.uint32).tofile(out / "tokens.bin")
    np.asarray(train_mask, dtype=np.uint8).tofile(out / "mask.bin")
    shutil.copy(tok_path, out / "tokenizer.json")
    print(f"[4/4] 已写入 {out}")
    print(f"      tokens.bin {len(train_tok):,} token / mask.bin")
    print(f"      tokenizer.json <- {tok_path.name}")
    print()
    print("下一步：")
    print("  python -u scripts/train_sft.py --init checkpoints-base-run/latest.pt \\")
    print("      --data_dir data/sft --batch_size 2 --max_iters 9000 \\")
    print("      --out_dir checkpoints-base-sft --device cuda")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
