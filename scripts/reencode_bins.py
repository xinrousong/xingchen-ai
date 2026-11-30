# -*- coding: utf-8 -*-
"""用新词表重编码全部训练 bin（G0.5 第 3 步）。

为什么不能"decode 旧 bin 再 encode"
------------------------------------
bin 里每篇文档是用 BOS/EOS 包裹的（见 prepare_multi.py），而 decode() 会跳过特殊 token，
文档边界会丢失。所以必须从原始文档重新编码，不能走 decode → encode 的捷径。

安全性
------
输出到新目录，**不覆盖** data/mix/*.bin。等新 bin 验证通过、训练确认无误后，再手工切换。
磁盘紧张时用 --only 逐源处理：每处理完一个源，确认新 bin 正常，再删对应的旧 bin。

用法
----
    # 全部源（需要约 13GB 空闲，新词表压缩率提升后体积更小）
    python scripts/reencode_bins.py \
        --tokenizer data/mix/tokenizer-v3-24576-v2rule.json \
        --out-dir data/mix-v3

    # 逐源处理（磁盘紧张时）
    python scripts/reencode_bins.py \
        --tokenizer data/mix/tokenizer-v3-24576-v2rule.json \
        --out-dir data/mix-v3 --only zh_web
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from prepare_multi import load_source, sha256_file  # noqa: E402
from prepare_data import encode_docs_parallel  # noqa: E402
from xingchen.data import binarize  # noqa: E402
from xingchen.tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "data" / "mix-spec.json"))
    ap.add_argument("--tokenizer", required=True, help="新词表路径")
    ap.add_argument("--out-dir", required=True, help="新 bin 输出目录（不要指向 data/mix）")
    ap.add_argument("--only", default=None, help="只重做这些源（逗号分隔）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="只报告计划，不实际编码")
    args = ap.parse_args()

    spec_path = Path(args.spec)
    if not spec_path.exists():
        print(f"[FATAL] 找不到 spec：{spec_path}")
        return 2
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sources = spec.get("sources") or []
    if not sources:
        print("[FATAL] spec 里 sources 为空")
        return 2

    tok_path = Path(args.tokenizer).resolve()
    tok = ByteBPETokenizer.load(str(tok_path))
    old_manifest_path = ROOT / "data" / "mix" / "manifest.json"
    old_manifest = {}
    if old_manifest_path.exists():
        old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    old_tok = old_manifest.get("tokenizer", {})

    print(f"[1/4] 新词表 {tok.vocab_size:,}（规则 {tok.piece_rule}，merges {len(tok.merges):,}）")
    print(f"      旧词表 {old_tok.get('merges', '?')} merges，sha {str(old_tok.get('sha256',''))[:16]}")
    if old_tok.get("sha256") and old_tok["sha256"] == sha256_file(tok_path):
        print("[FATAL] 新词表与旧词表相同，无需重编码")
        return 2

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    if out_dir.resolve() == (ROOT / "data" / "mix").resolve():
        print("[FATAL] 输出目录不能是 data/mix（会覆盖旧 bin）")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    only = {s.strip() for s in args.only.split(",")} if args.only else None
    todo = [s for s in sources if not only or s["name"] in only]
    print(f"[2/4] 待处理 {len(todo)} 个源 -> {out_dir}")
    free_gb = shutil.disk_usage(out_dir).free / 2**30
    print(f"      磁盘剩余 {free_gb:.1f}GB")

    if args.dry_run:
        for s in todo:
            old_rec = next((r for r in old_manifest.get("sources", []) if r["name"] == s["name"]), {})
            print(f"      {s['name']:<14} 旧 {old_rec.get('train_tokens',0)/1e6:>8.1f}M token"
                  f"  权 {s.get('weight', 1.0):.3f}")
        print("[4/4] dry-run，未编码")
        return 0

    val_frac = float(spec.get("val_frac", 0.01))
    val_min = int(spec.get("val_min_tokens", 200_000))
    eos_arr = np.array([tok.eos_id], dtype=np.uint32)
    bos_arr = np.array([tok.bos_id], dtype=np.uint32)

    manifest = {
        "format": "xingchen-multi-v1",
        "vocab_size": tok.vocab_size,
        "tokenizer": {
            "path": str(tok_path.relative_to(ROOT)) if tok_path.is_relative_to(ROOT) else str(tok_path),
            "sha256": sha256_file(tok_path),
            "merges": len(tok.merges),
            "piece_rule": tok.piece_rule,
        },
        "val_frac": val_frac,
        "sources": [],
    }

    print("[3/4] 逐源编码")
    for s in todo:
        name = s["name"]
        t0 = time.time()
        docs = load_source(s)
        raw_bytes = sum(len(d.encode("utf-8")) for d in docs)
        arrays = encode_docs_parallel(docs, tok_path, args.workers)
        parts = [bos_arr]
        for arr in arrays:
            parts.append(arr)
            parts.append(eos_arr)
        ids = np.concatenate(parts)
        del arrays, parts, docs

        n_val = max(int(len(ids) * val_frac), val_min)
        n_val = min(n_val, len(ids) // 10)
        train_ids, val_ids = ids[:-n_val], ids[-n_val:]
        train_path = out_dir / f"{name}.bin"
        val_path = out_dir / f"val_{name}.bin"
        binarize(train_ids, train_path)
        binarize(val_ids, val_path)

        old_rec = next((r for r in old_manifest.get("sources", []) if r["name"] == name), {})
        old_tok_n = old_rec.get("train_tokens", 0)
        delta = f"{(len(train_ids)/old_tok_n-1)*100:+.1f}%" if old_tok_n else "—"
        rec = {
            "name": name,
            "train_bin": str(train_path.relative_to(ROOT)) if train_path.is_relative_to(ROOT) else str(train_path),
            "val_bin": str(val_path.relative_to(ROOT)) if val_path.is_relative_to(ROOT) else str(val_path),
            "train_tokens": int(len(train_ids)),
            "val_tokens": int(len(val_ids)),
            "raw_bytes": int(raw_bytes),
            "weight": float(s.get("weight", 1.0)),
            "sha256": sha256_file(train_path),
        }
        if s.get("path"):
            rec["input"] = s["path"]
        if s.get("core_dir"):
            rec["input"] = s["core_dir"] + f" × {s.get('repeat', 1)}"
        manifest["sources"].append(rec)
        print(f"[{name}] {len(train_ids)/1e6:>8.1f}M train + {len(val_ids)/1e6:>5.2f}M val"
              f"  对比旧 {old_tok_n/1e6:>8.1f}M ({delta})"
              f"  {raw_bytes/max(1,len(ids)):.2f} B/tok  {time.time()-t0:.0f}s")
        del ids, train_ids, val_ids

    if only:
        old_path = out_dir / "manifest.json"
        if old_path.exists():
            prev = json.loads(old_path.read_text(encoding="utf-8"))
            keep = {r["name"]: r for r in prev.get("sources", []) if r["name"] not in only}
            merged = keep.copy()
            for r in manifest["sources"]:
                merged[r["name"]] = r
            manifest["sources"] = [merged[s["name"]] for s in sources if s["name"] in merged]

    total_train = sum(r["train_tokens"] for r in manifest["sources"])
    manifest["total_train_tokens"] = int(total_train)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[4/4] 合计 {total_train/1e9:.3f}B token -> {out_dir/'manifest.json'}")
    print("\n--- 训练配置的 data 段（复制进 configs/mix-lc.yaml 或 G1 配置）---")
    print("data:")
    print(f"  tokenizer_path: {manifest['tokenizer']['path']}")
    print("  sources:")
    for r in manifest["sources"]:
        print(f"  - path: {r['train_bin']}")
        print(f"    weight: {r['weight']:.4f}")
    print("  val_sources:")
    for r in manifest["sources"]:
        print(f"  - path: {r['val_bin']}")
        print(f"    name: {r['name']}")
    print("\n下一步：remap_embedding.py 重排 ckpt，然后从新 ckpt 续训。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
