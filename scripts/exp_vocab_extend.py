# -*- coding: utf-8 -*-
"""增量扩词表实验：验证"在旧词表末尾追加 N 条 merge"能省多少 token。

为什么是"追加"而不是"重训"：
    BPE 的 merge 按 rank 顺序应用，rank 越小优先级越高。把新 merge 追加到末尾
    （rank 更大），旧 token 的切分结果完全不变，新 merge 只处理旧词表合并不了的碎片。
    因此旧 token 的 id 语义不变，旧 embedding 可以保留——这是唯一"不丢权重"的扩词表方式。

代价：
    1. specials 的 id 会从 16381~16383 顺延到 16381+N~16383+N，必须重排 embedding 的这几行
    2. 同样的文本编码结果会变，旧的 bin 必须用新词表重新编码

用法：
    python scripts/exp_vocab_extend.py \
        --train ../corpus-v2/corpus/pretrain_embed_zh.txt ../corpus-v2/corpus/pretrain_code.txt \
        --test  ../corpus-v2/corpus/pretrain_book_zh.txt \
        --add 4096
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402


def read_text(path: str, mb: float) -> str:
    raw = open(path, "rb").read(int(mb * 1024 * 1024))
    return raw.decode("utf-8", errors="ignore")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="用于统计相邻对的文本")
    ap.add_argument("--test", nargs="+", required=True, help="用于对比压缩率的文本")
    ap.add_argument("--train-mb", type=float, default=1.0, help="每个训练文件读多少 MB")
    ap.add_argument("--test-mb", type=float, default=1.0, help="每个测试文件读多少 MB")
    ap.add_argument("--add", type=int, default=4096, help="追加多少条 merge")
    ap.add_argument("--tok", default=str(ROOT / "data/mix/tokenizer.json"))
    args = ap.parse_args()

    tok = ByteBPETokenizer.load(args.tok)
    old_vocab, old_merges = tok.vocab_size, len(tok.merges)
    print(f"旧词表 {old_vocab:,}（merges {old_merges:,}）")

    limit = 256 + old_merges          # 超出这个 id 的就是 specials，统计时要排除
    cnt: Counter = Counter()
    for p in args.train:
        ids = tok.encode(read_text(p, args.train_mb))
        for a, b in zip(ids, ids[1:]):
            if a < limit and b < limit:
                cnt[(a, b)] += 1
    print(f"统计到 {len(cnt):,} 个不同相邻对")

    existing = set(tok.merges)
    new_merges = [pair for pair, _ in cnt.most_common() if pair not in existing][: args.add]
    print(f"可追加 {len(new_merges):,} 条新 merge")

    def count_tokens() -> int:
        return sum(len(tok.encode(read_text(p, args.test_mb))) for p in args.test)

    before = count_tokens()
    tok.merges = list(tok.merges) + new_merges
    tok.vocab_size = old_vocab + len(new_merges)
    tok._rebuild_tables()
    after = count_tokens()

    saved = (1 - after / before) * 100
    print()
    print(f"测试 token：{before:,} → {after:,}")
    print(f"节省 {saved:.1f}%；同样算力可多看 {saved / (100 - saved) * 100:.1f}% 的文本")
    print(f"新词表 {tok.vocab_size:,}，新增 embedding {len(new_merges) * 768 / 1e6:.1f}M 参数")
    print(f"specials 新位置：{tok.specials}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
