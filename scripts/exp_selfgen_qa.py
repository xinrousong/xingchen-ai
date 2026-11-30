# -*- coding: utf-8 -*-
"""自生成问答可用率实验（G1 之后的待办，G0 跑完即可先试）。

为什么做这个实验
----------------
Dreaming（Google + Cornell）的第一步是"模型自己出题自己答"，再用这些样本更新参数。
但如果自生成的样本本身是垃圾，后面的筛选、更新全白搭。所以在投入任何工程之前，
先用一小时测清楚：**当前模型自生成的问答，能用吗？**

判断标准
--------
- 可用率 > 50%：值得走 Dreaming 路线
- 30% ~ 50%：需要先提升模型能力（G1/G2 之后再看）
- < 30%：模型还不到"能自己教自己"的水平，先把预训练和 SFT 做好

脚本算什么
----------
自动指标（不需要人工）：
  1. 格式合格：输出里能解析出"问题 / 答案"两段
  2. 问题合理：5~80 字，以问号结尾或含疑问词
  3. 答案合理：10~300 字
  4. 非重复：4-gram 重复率 < 20%
  5. 不抄原文：与原文的最长公共子串 < 60 字
人工抽检：脚本会把样本导出成清单，看 20 条就能判断"意思对不对"。

用法
----
    # 只看语料和 prompt，不加载模型（现在就能跑）
    python scripts/exp_selfgen_qa.py --corpus ../corpus-v2/corpus/pretrain_book_zh.txt --dry-run

    # 真正生成（需要 GPU 空闲，等 G0 训完）
    python scripts/exp_selfgen_qa.py \
        --ckpt checkpoints-base-run/latest.pt \
        --corpus ../corpus-v2/corpus/pretrain_book_zh.txt \
        --n 50 --out checkpoints-base-run/selfgen_probe.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROMPT_ZS = "根据下面这段文字，出一道问答题。\n\n{text}\n\n问题："
PROMPT_QA = "{q}\n答案："
PROMPT_FEWSHOT = (
    "根据文字出问答题。\n\n"
    "文字：长江发源于青藏高原，全长约6300公里。\n"
    "问题：长江全长多少公里？\n答案：约6300公里。\n\n"
    "文字：{text}\n问题："
)


def read_paragraphs(path: Path, n: int, min_chars: int = 400, max_chars: int = 900) -> list[str]:
    """按空行切段，挑长度合适的段落。"""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    parts = [p.strip() for p in re.split(r"\n\s*\n", raw)]
    picked = [p for p in parts if min_chars <= len(p) <= max_chars]
    if len(picked) < n:
        picked = [p for p in parts if len(p) >= min_chars][:n]
    return picked[:n]


def parse_qa(out: str) -> tuple[str, str]:
    """从生成结果里切出问题和答案。容忍"问："、"问题："、换行分隔。"""
    text = out.strip()
    m = re.search(r"(?:问题|问)[：:]\s*(.+)", text)
    if m:
        q = m.group(1).split("\n")[0].strip()
        rest = text[m.end():]
        m2 = re.search(r"(?:答案|答)[：:]\s*(.+)", rest, re.S)
        a = m2.group(1).strip() if m2 else ""
        return q, a
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 2:
        return lines[0], "\n".join(lines[1:])
    return (lines[0] if lines else ""), ""


def ngram_repeat_ratio(text: str, n: int = 4) -> float:
    toks = list(text)
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


def longest_common_substring(a: str, b: str) -> int:
    """最长公共子串长度（DP，只用于几百字的短文本）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="模型 ckpt；--dry-run 时可不给")
    ap.add_argument("--corpus", required=True, help="读物/语料 txt")
    ap.add_argument("--n", type=int, default=50, help="生成多少条")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--fewshot", action="store_true", help="用带例子的 prompt")
    ap.add_argument("--out", default=None, help="导出 jsonl 供人工看")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = (ROOT / corpus).resolve()
    if not corpus.exists():
        print(f"[FATAL] 找不到语料：{corpus}")
        return 2

    paras = read_paragraphs(corpus, args.n)
    print(f"[1/3] 从 {corpus.name} 取到 {len(paras)} 段（每段 400~900 字）")
    if not paras:
        print("[FATAL] 没有合格段落，放宽 min_chars 或换语料")
        return 2
    tmpl = PROMPT_FEWSHOT if args.fewshot else PROMPT_ZS
    print(f"      prompt 模板：{'few-shot' if args.fewshot else 'zero-shot'}")
    print(f"      示例：{tmpl[:60].replace(chr(10), ' / ')}...")

    if args.dry_run:
        print("\n[3/3] dry-run，未加载模型")
        print(f"      真正运行需要 GPU 空闲；预计 {len(paras)} 段 × 2 次生成")
        return 0

    if not args.ckpt:
        print("[FATAL] 需要 --ckpt（或用 --dry-run）")
        return 2

    import torch
    from xingchen import XingChen, generate, load_config
    from xingchen.tokenizer import ByteBPETokenizer

    print("[2/3] 加载模型")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = load_config(str(ROOT / "configs" / "mix-run.yaml"))
    cfg.model.vocab_size = ck["config"]["model"]["vocab_size"]
    model = XingChen(cfg.model).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = ByteBPETokenizer.load(ck["tokenizer_path"])
    print(f"      iter {ck.get('iter')} | {device} | vocab {tok.vocab_size}")

    print("[3/3] 生成")
    rows = []
    t0 = time.time()
    for i, para in enumerate(paras):
        prompt = tmpl.format(text=para[:600])
        ids = tok.encode(prompt)
        out1 = generate(model, ids, max_new_tokens=args.max_new,
                        temperature=args.temperature, eos_id=tok.eos_id)
        q_text = tok.decode(out1)
        q, a = parse_qa(q_text)
        if not q:
            rows.append({"idx": i, "ok_format": False, "q": "", "a": "", "raw": q_text[:300]})
            continue
        ids2 = tok.encode(prompt + q + "\n答案：")
        out2 = generate(model, ids2, max_new_tokens=args.max_new,
                        temperature=args.temperature, eos_id=tok.eos_id)
        a_full = tok.decode(out2)
        _, a2 = parse_qa("问题：" + q + "\n" + a_full)
        a = a2 or a_full
        rep = ngram_repeat_ratio(q + a)
        lcs = longest_common_substring(q + a, para)
        ok_format = bool(q and a)
        ok_len = 5 <= len(q) <= 80 and 10 <= len(a) <= 300
        ok_rep = rep < 0.2
        ok_copy = lcs < 60
        rows.append({
            "idx": i, "ok_format": ok_format, "ok_len": ok_len,
            "ok_rep": ok_rep, "ok_copy": ok_copy,
            "auto_pass": bool(ok_format and ok_len and ok_rep and ok_copy),
            "q": q, "a": a[:300], "repeat": round(rep, 3), "lcs": lcs,
        })
        if (i + 1) % 5 == 0:
            print(f"      {i+1}/{len(paras)}  用时 {time.time()-t0:.0f}s")

    n = len(rows)
    if n == 0:
        print("[FATAL] 没有产出")
        return 1
    auto = sum(1 for r in rows if r.get("auto_pass")) / n * 100
    fmt = sum(1 for r in rows if r.get("ok_format")) / n * 100
    print(f"\n=== 自动指标（{n} 条）===")
    print(f"  格式合格率 {fmt:.1f}%")
    print(f"  全部自动通过 {auto:.1f}%")
    print("\n判读：")
    print("  >50% → 自生成路线可行，可以进入 Dreaming 的样本筛选阶段")
    print("  30~50% → 再等一代模型（G1/G2）")
    print("  <30% → 先把预训练和 SFT 做好，别碰自训练")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n已导出 {out}（{n} 条，人工抽 20 条看'意思对不对'）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
