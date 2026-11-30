# -*- coding: utf-8 -*-
"""扩词表：在现有 BPE 词表末尾**追加** merge，不重训、不改变旧 token 的 id。

原理
----
BPE 的 merge 按 rank 顺序应用，rank 越小优先级越高。新 merge 追加到末尾（rank 更大），
旧 token 的切分结果完全不变，新 merge 只处理旧词表合并不掉的碎片。
因此旧 embedding 的 0 ~ 256+n_old_merges 行可以原样保留。

代价
----
1. specials 的 id 会从 256+n_old_merges 顺延到末尾，旧 ckpt 必须用 remap_embedding.py 重排
2. 同样的文本会产出不同的 token 序列，旧的 bin 必须用新词表重新编码

用法
----
    # 1) 扩词表（会备份旧文件）
    python scripts/extend_tokenizer.py \
        --tok data/mix/tokenizer.json \
        --corpus ../corpus-v2/corpus/pretrain_embed_zh.txt \
                 ../corpus-v2/corpus/pretrain_book_zh.txt \
                 ../corpus-v2/corpus/pretrain_en_edu_b13.txt \
                 ../corpus-v2/corpus/pretrain_math.txt \
                 ../corpus-v2/corpus/pretrain_code.txt \
        --train-mb 2 --add 8192 \
        --out data/mix/tokenizer-v2-24576.json

    # 2) 重排旧 ckpt 的 embedding
    python scripts/remap_embedding.py \
        --ckpt checkpoints-base-run/latest.pt \
        --old-tok data/mix/tokenizer.json \
        --new-tok data/mix/tokenizer-v2-24576.json \
        --out checkpoints-base-run/latest-v2.pt
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xingchen.tokenizer import ByteBPETokenizer, PIECE_RULES  # noqa: E402


def read_text(path: Path, mb: float) -> str:
    raw = open(path, "rb").read(int(mb * 1024 * 1024))
    return raw.decode("utf-8", errors="ignore")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=str(ROOT / "data/mix/tokenizer.json"))
    ap.add_argument("--corpus", nargs="+", required=True, help="用于统计相邻对的文本文件")
    ap.add_argument("--train-mb", type=float, default=2.0, help="每个语料文件读多少 MB")
    ap.add_argument("--add", type=int, default=8192, help="追加多少条 merge")
    ap.add_argument("--min-count", type=int, default=2, help="候选对的最低出现次数")
    ap.add_argument("--out", required=True, help="新 tokenizer 输出路径")
    ap.add_argument("--piece-rule", default=None, choices=["v1", "v2"],
                    help="预切分规则。默认沿用旧词表的规则；v2 会把空格附着到词首、数字逐位、中文放宽到 8 字。"
                         "改成 v2 后旧 bin 必须重新编码，但旧 token 的 id 与 embedding 仍可保留。")
    ap.add_argument("--dry-run", action="store_true", help="只统计和报告，不写文件")
    args = ap.parse_args()

    tok_path = Path(args.tok)
    if not tok_path.exists():
        print(f"[FATAL] 找不到 tokenizer：{tok_path}")
        return 2
    tok = ByteBPETokenizer.load(str(tok_path))
    old_vocab, old_merges = tok.vocab_size, len(tok.merges)
    old_token_end = 256 + old_merges
    old_rule = tok.piece_rule
    if args.piece_rule and args.piece_rule != old_rule:
        tok.piece_rule = args.piece_rule
        tok._piece_re = PIECE_RULES[args.piece_rule]
        print(f"[0/5] 预切分规则 {old_rule} -> {args.piece_rule}（统计和编码都按新规则）")
    print(f"[1/5] 旧词表 {old_vocab:,}：字节 256 + merges {old_merges:,} + specials {old_vocab - old_token_end}"
          f"（规则 {tok.piece_rule}）")

    print("[2/5] 统计相邻 token 对（含 specials 的对会被排除）")
    cnt: Counter = Counter()
    for p in args.corpus:
        path = Path(p)
        if not path.exists():
            print(f"  [警告] 跳过不存在的文件：{path}")
            continue
        text = read_text(path, args.train_mb)
        ids = tok.encode(text)
        for a, b in zip(ids, ids[1:]):
            if a < old_token_end and b < old_token_end:
                cnt[(a, b)] += 1
        print(f"  {path.name:<44} {len(ids):>10,} token，累计不同对 {len(cnt):,}")
    if not cnt:
        print("[FATAL] 没有统计到任何相邻对，检查语料是否为空")
        return 2

    print("[3/5] 挑选候选 merge")
    existing = set(tok.merges)
    candidates = [(pair, c) for pair, c in cnt.most_common() if pair not in existing and c >= args.min_count]
    take = min(args.add, len(candidates))
    if take < args.add:
        print(f"  [警告] 只有 {take:,} 条满足条件（要求 {args.add:,}），将追加 {take:,} 条")
    new_merges = [pair for pair, _ in candidates[:take]]
    print(f"  候选 {len(candidates):,} 条，追加 {len(new_merges):,} 条")
    print(f"  最高频次 {candidates[0][1]:,}，最低入选频次 {candidates[take-1][1]:,}")

    new_vocab = old_vocab + len(new_merges)
    new_token_end = 256 + old_merges + len(new_merges)
    print("[4/5] 新布局")
    print(f"  旧 token   [0, {old_token_end:,})")
    print(f"  新 token   [{old_token_end:,}, {new_token_end:,})")
    print(f"  specials   [{new_token_end:,}, {new_vocab:,})")
    print(f"  词表 {old_vocab:,} -> {new_vocab:,}（+{len(new_merges):,}）")

    if args.dry_run:
        print("[5/5] dry-run，未写文件")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[FATAL] 输出已存在，拒绝覆盖：{out}")
        return 2

    backup = tok_path.with_name(f"{tok_path.stem}-v1-{old_vocab}.json")
    if not backup.exists():
        shutil.copy2(tok_path, backup)
        print(f"[5/5] 已备份旧词表 -> {backup.name}")

    tok.merges = list(tok.merges) + new_merges
    tok.vocab_size = new_vocab
    tok._rebuild_tables()
    tok.save(str(out))

    new_sha = sha256_of(out)
    print(f"  已写入 {out}")
    print(f"  新 sha256 {new_sha[:16]}...")
    print(f"  specials  {tok.specials}")
    print()
    print("下一步：用 remap_embedding.py 重排旧 ckpt 的 embedding，")
    print("        再用新词表重新编码全部训练 bin（旧 bin 作废）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
