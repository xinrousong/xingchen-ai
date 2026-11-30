# -*- coding: utf-8 -*-
"""对比两种预分词规则下的词表质量（B 方案对照实验）。

旧规则（当前 tokenizer.py）：
    [\\u4e00-...]{1,6} | [a-zA-Z]+ | [0-9]+ | \\s+ | .
    问题 1：空格是独立 piece，英文每个词之间多一个 token（实测占英文 token 的 39.6%）
    问题 2：数字整串切分，"2024" 变成 ["20","24"]，数位不对齐
    问题 3：中文上限 6 字，42% 的片段卡在上限被截断

新规则（本脚本）：
    [ ]*中文{1,8} | [ ]*[a-zA-Z]+ | [ ]*[0-9] | \\r?\\n | [ ]+ | .
    改进 1：空格附着在词首（GPT-2 风格），" the" 是一个 piece
    改进 2：数字逐位切分，利于算术
    改进 3：中文放宽到 8 字

用法：
    python scripts/exp_tokenizer_v2.py --corpus <按配比拼接的语料> \
        --train-chars 1200000 --vocab 32768
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xingchen.tokenizer as tk  # noqa: E402
from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402

PIECE_RE_V2 = re.compile(
    r"[ ]*[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{1,8}"
    r"|[ ]*[a-zA-Z]+"
    r"|[ ]*[0-9]"
    r"|\r?\n"
    r"|[ ]+"
    r"|."
)

_CORPUS = ROOT.parent / "corpus-v2" / "corpus"
TEST_CASES = [
    (str(_CORPUS / "pretrain_book_zh.txt"), "中文书籍"),
    (str(_CORPUS / "pretrain_embed_zh.txt"), "中文网页"),
    (str(_CORPUS / "pretrain_en_edu_b13.txt"), "英文"),
    (str(_CORPUS / "pretrain_math.txt"), "数学"),
    (str(_CORPUS / "pretrain_code.txt"), "代码"),
]


def score(tok: ByteBPETokenizer, label: str) -> tuple[int, float]:
    total, one, n = 0, 0, 0
    for p, name in TEST_CASES:
        text = open(p, "rb").read(400000).decode("utf-8", errors="ignore")
        ids = tok.encode(text)
        total += len(ids)
        one += sum(1 for i in ids if len(tok._id_to_bytes[i]) == 1)
        n += len(ids)
    return total, one / n * 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--train-chars", type=int, default=1_200_000)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--out", default=None, help="保存新词表的路径（可选）")
    args = ap.parse_args()

    text = open(args.corpus, "r", encoding="utf-8", errors="ignore").read()
    print(f"训练语料 {len(text):,} 字符，目标词表 {args.vocab:,}")

    old = ByteBPETokenizer.load(str(ROOT / "data/mix/tokenizer.json"))
    old_total, old_one = score(old, "旧")
    print(f"旧词表基线：合计 {old_total:,} token，单字节碎片 {old_one:.1f}%")

    print("用新预分词规则训练……")
    t0 = time.time()
    new = ByteBPETokenizer(vocab_size=args.vocab, piece_rule="v2")
    new.train(text, verbose=False, max_chars=args.train_chars)
    print(f"训练完成，{len(new.merges):,} 条 merge，耗时 {time.time()-t0:.0f}s")

    print()
    print(f"{'语料':<10}{'旧token':>9}{'新token':>9}{'节省':>8}{'新碎片':>8}")
    new_total = 0
    for p, label in TEST_CASES:
        t = open(p, "rb").read(400000).decode("utf-8", errors="ignore")
        a, b = old.encode(t), new.encode(t)
        new_total += len(b)
        frag = sum(1 for i in b if len(new._id_to_bytes[i]) == 1) / len(b) * 100
        print(f"{label:<10}{len(a):>9,}{len(b):>9,}{(1-len(b)/len(a))*100:>7.1f}%{frag:>7.1f}%")

    print()
    print(f"合计：{old_total:,} → {new_total:,}，节省 {(1-new_total/old_total)*100:.1f}%")
    n_total, n_one = score(new, "新")
    print(f"整体单字节碎片：{old_one:.1f}% → {n_one:.1f}%")

    print()
    print("=== 数字与英文切分对比 ===")
    for s in ["2024", "the quick brown fox", "    def forward(self):"]:
        print(f"  {s!r}")
        print(f"    旧: {[old.decode([i]) for i in old.encode(s)]}")
        print(f"    新: {[new.decode([i]) for i in new.encode(s)]}")

    if args.out:
        new.save(args.out)
        print(f"\n已保存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
