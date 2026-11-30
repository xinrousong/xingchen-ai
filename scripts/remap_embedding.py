# -*- coding: utf-8 -*-
"""重排 ckpt 的 embedding，配合 extend_tokenizer.py 使用。

背景
----
扩词表后布局变成：
    [0, 256+old_merges)              旧 token，逐位不变
    [256+old_merges, 256+new_merges) 新 token，随机初始化
    [256+new_merges, new_vocab)      specials，从旧位置搬过来

同时必须更新 ckpt 里的 tokenizer_sha，否则 train.py 的续训校验会拒绝加载。

优化器状态
----------
AdamW 的 exp_avg / exp_avg_sq 与参数同形状，必须一起重排，否则 load_state_dict 形状不匹配。
脚本会自动按形状找到 embedding 对应的状态并重排。若不想保留优化器状态（例如后面要扩层，
反正要重建），加 --drop-opt 丢弃，训练会重新 warmup。

用法
----
    python scripts/remap_embedding.py \
        --ckpt checkpoints-base-run/latest.pt \
        --old-tok data/mix/tokenizer.json \
        --new-tok data/mix/tokenizer-v2-24576.json \
        --out checkpoints-base-run/latest-v2.pt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402
from xingchen.io_utils import atomic_replace, safe_unlink  # noqa: E402


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remap_rows(t: torch.Tensor, old_token_end: int, new_token_end: int,
               new_vocab: int, seed: int, std: float) -> torch.Tensor:
    """把 [old_vocab, dim] 重排成 [new_vocab, dim]。旧区和 specials 逐位搬运。"""
    dim = t.shape[1]
    out = torch.empty(new_vocab, dim, dtype=t.dtype)
    out[:old_token_end] = t[:old_token_end]
    g = torch.Generator().manual_seed(seed)
    out[old_token_end:new_token_end] = torch.randn(
        new_token_end - old_token_end, dim, generator=g, dtype=t.dtype) * std
    out[new_token_end:new_vocab] = t[old_token_end:t.shape[0]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--old-tok", required=True)
    ap.add_argument("--new-tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--std", type=float, default=0.02, help="新 token embedding 的初始化标准差")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--drop-opt", action="store_true", help="丢弃优化器状态（后面要扩层时用）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    old_tok = ByteBPETokenizer.load(args.old_tok)
    new_tok = ByteBPETokenizer.load(args.new_tok)
    old_vocab, new_vocab = old_tok.vocab_size, new_tok.vocab_size
    old_token_end = 256 + len(old_tok.merges)
    new_token_end = 256 + len(new_tok.merges)
    if new_vocab <= old_vocab:
        print(f"[FATAL] 新词表 {new_vocab} 没有比旧词表 {old_vocab} 大，无需重排")
        return 2
    print(f"[1/6] 旧 {old_vocab:,}（token 到 {old_token_end:,}）→ 新 {new_vocab:,}（token 到 {new_token_end:,}）")

    print("[2/6] 加载 ckpt（mmap，按需读页）")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ckpt["model"]
    if "embed.weight" not in sd:
        print("[FATAL] ckpt 里没有 embed.weight")
        return 2
    emb = sd["embed.weight"]
    if emb.shape[0] != old_vocab:
        print(f"[FATAL] ckpt 的 embedding 行数 {emb.shape[0]} 与旧词表 {old_vocab} 不一致")
        return 2
    print(f"      embed.weight {tuple(emb.shape)} {emb.dtype}")

    print("[3/6] 重排 embedding")
    new_emb = remap_rows(emb, old_token_end, new_token_end, new_vocab, args.seed, args.std)
    ok_old = torch.equal(new_emb[:old_token_end], emb[:old_token_end])
    ok_sp = torch.equal(new_emb[new_token_end:new_vocab], emb[old_token_end:emb.shape[0]])
    ok_new = bool(new_emb[old_token_end:new_token_end].std() > 0)
    ok_fin = bool(torch.isfinite(new_emb).all())
    print(f"      旧区逐位一致 {ok_old} | specials 搬家正确 {ok_sp} | 新 token 非零 {ok_new} | 无 NaN {ok_fin}")
    if not (ok_old and ok_sp and ok_new and ok_fin):
        print("[FATAL] 校验失败，拒绝继续")
        return 2

    # tie_embeddings=True 时 lm_head 与 embed 共用同一份存储，state_dict 里两个 key 都要换。
    # 只改 embed 会导致加载时报 lm_head 形状不匹配——这是端到端验证才抓到的坑。
    vocab_keys = [k for k in ("embed.weight", "lm_head.weight")
                  if k in sd and sd[k].dim() >= 1 and sd[k].shape[0] == old_vocab]
    print(f"      依赖词表的张量：{vocab_keys}")
    for k in vocab_keys:
        sd[k] = new_emb
    if len(vocab_keys) == 2:
        print("      两键共享同一张量（tie_embeddings），存储不会翻倍")

    print("[4/6] 处理优化器状态")
    opt = ckpt.get("opt")
    n_fixed = 0
    if args.drop_opt:
        ckpt["opt"] = None
        print("      按 --drop-opt 丢弃（训练会重新 warmup）")
    elif opt and opt.get("state"):
        for _pid, st in opt["state"].items():
            for key in ("exp_avg", "exp_avg_sq"):
                t = st.get(key)
                if t is not None and tuple(t.shape) == tuple(emb.shape):
                    st[key] = remap_rows(t, old_token_end, new_token_end, new_vocab, args.seed, args.std)
                    n_fixed += 1
        print(f"      已重排 {n_fixed} 个优化器张量")
        if n_fixed == 0:
            print("      [警告] 没找到与 embedding 同形状的优化器状态，可能是空的")
    else:
        print("      ckpt 里没有优化器状态，跳过")

    print("[5/6] 更新元数据")
    new_sha = sha256_of(Path(args.new_tok))
    ckpt["tokenizer_path"] = str(Path(args.new_tok).resolve())
    ckpt["tokenizer_sha"] = new_sha
    try:
        ckpt["config"]["model"]["vocab_size"] = new_vocab
    except Exception:
        print("      [警告] config 结构不符预期，未能更新 vocab_size，请手工检查")
    print(f"      tokenizer_sha → {new_sha[:16]}...")
    print(f"      config.model.vocab_size → {new_vocab}")

    if args.dry_run:
        print("[6/6] dry-run，未写文件")
        return 0

    print("[6/6] 保存")
    out = Path(args.out)
    if out.exists():
        print(f"[FATAL] 输出已存在，拒绝覆盖：{out}")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(ckpt, tmp)
    atomic_replace(tmp, out)
    safe_unlink(tmp)

    print(f"      已写入 {out}")
    print()
    print("下一步：")
    print("  1. 用新词表重新编码全部训练 bin（旧 bin 作废）")
    print("  2. 配置里 tokenizer_path 指向新词表、vocab_size 改为", new_vocab)
    print("  3. 启动训练时 --resume 指向新 ckpt，前 100 步 loss 应接近旧模型水平")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
