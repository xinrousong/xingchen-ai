# -*- coding: utf-8 -*-
"""从 mix manifest 生成训练配置：以现有 configs/base-wiki-1b.yaml 为骨架，只改数据段。

为什么不从零写模板：多源配置有 18 行路径+权重，手抄会错；而模型结构参数
（10 层 / MLA 的 q_lora 512 / MoE 的 12 路由+2 共享 / top_k 4）一旦写错不会报错，
只会训出一个结构不对的模型。所以**模型段原样继承**，只替换数据与步数。

用法：
    python scripts/gen_train_config.py
    python scripts/gen_train_config.py --max-iters 366000 --out configs/mix-1b.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/mix/manifest.json"))
    ap.add_argument("--base", default=str(ROOT / "configs/base-wiki-1b.yaml"))
    ap.add_argument("--out", default=str(ROOT / "configs/mix-1b.yaml"))
    ap.add_argument("--max-iters", type=int, default=0, help="默认按 3.0B token 反推")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    srcs = m.get("sources", [])
    if not srcs:
        raise SystemExit("manifest 里没有 sources")

    cfg = yaml.safe_load(Path(args.base).read_text(encoding="utf-8"))
    tr = cfg["train"]
    eff = tr["batch_size"] * tr["seq_len"] * tr["grad_accum"]
    # 用 manifest 里**实际编码后**的 token 数，不用台账的估算值。
    # 实测差异很大：en_web 台账 597M，BPE 后实际 1003.6M（英文压缩比 2.37 B/tok，
    # 而台账按 4 B/tok 估）；zh_web 反过来少 13%（3.70 B/tok）。混用会让步数偏 30% 以上。
    real_tokens = m.get("total_train_tokens") or sum(s.get("train_tokens", 0) for s in srcs)
    iters = args.max_iters or int(real_tokens // eff)
    total = iters * eff

    tw = sum(s.get("weight", 1.0) for s in srcs) or 1.0
    cfg["name"] = "xingchen-base-1b-mix"
    cfg["train"]["max_iters"] = iters
    cfg["train"]["out_dir"] = "checkpoints-base-mix"
    cfg["data"] = {
        "tokenizer_path": "data/mix/tokenizer.json",
        "val_bin": Path(srcs[0]["val_bin"]).as_posix(),
        "sources": [{"path": Path(s["train_bin"]).as_posix(),
                     "weight": round(s.get("weight", 1.0) / tw, 4)} for s in srcs],
        "val_sources": [{"path": Path(s["val_bin"]).as_posix(), "name": s["name"]}
                        for s in srcs],
    }
    # 注释不能写成配置键——config.py 的 _merge_dataclass 遇到未知键会 KeyError
    header = ("# 由 scripts/gen_train_config.py 生成，勿手改。\n"
              "# 模型段继承 configs/base-wiki-1b.yaml；数据段来自 data/mix/manifest.json。\n"
              "# 改配比请改 mix-spec.json 后重新生成。\n\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                   encoding="utf-8", newline="\n")
    print(f"已生成 {out}")
    print(f"  {len(srcs)} 个源 | {tr['batch_size']}×{tr['seq_len']}×{tr['grad_accum']} "
          f"= {eff} token/步")
    print(f"  实际语料 {real_tokens/1e9:.3f}B token → 一个 epoch = {iters:,} 步")
    print(f"  预计 {total/6000/3600:.1f} 小时（按 6.0k tok/s，seq512 实测值）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
