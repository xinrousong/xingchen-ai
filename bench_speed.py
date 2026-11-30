# -*- coding: utf-8 -*-
"""严谨吞吐基准：token 数按 batch*seq*accum 真实计算。

之前的手写测试把每种配置的 token 数都当成 8192，导致 accum=1 虚报一倍。
这里 tok_per_step = B*T*A，tok/s = tok_per_step * n / elapsed。

对比目标：找"每步 GPU 工作量最大、kernel 启动最少"的配置。
核心假设：batch16/accum1 比 batch8/accum2 快（都是 8192 tok/step，
但前者 kernel 启动一轮，后者两轮）。
"""
import sys, json, random, bisect, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import torch
from xingchen import XingChen, load_config, get_batch, load_bin
from train import ce_loss

cfg = load_config(str(ROOT / "configs" / "mix-run.yaml"))
dev = torch.device('cuda')
model = XingChen(cfg.model).to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95))
nparam = sum(p.numel() for p in model.parameters())
ntensor = sum(1 for p in model.parameters())
print(f"模型 {nparam/1e6:.2f}M 参数 / {ntensor} 个张量", flush=True)

m = json.load(open(str(ROOT / "data" / "mix" / "manifest.json"), encoding="utf-8"))
arrays = [load_bin(s['train_bin']) for s in m['sources']]
ws = [s['weight'] for s in m['sources']]
tot = sum(ws)
cum, a = [], 0.0
for w in ws:
    a += w / tot
    cum.append(a)
cum[-1] = 1.0
T = 512
use_mtp = model.mtp is not None


def step(B, A):
    for _ in range(A):
        src = arrays[min(bisect.bisect_right(cum, random.random()), len(arrays) - 1)]
        x, y = get_batch(src, B, T, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, h = model(x)
            loss = ce_loss(logits, y, chunk=cfg.train.ce_chunk)
            if use_mtp:
                loss = loss + 0.3 * ce_loss(model.mtp_forward(h[:, :-1], x[:, 1:]),
                                             y[:, 1:], chunk=cfg.train.ce_chunk)
        (loss / A).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)


configs = [
    (8, 1),
    (8, 2),
    (12, 1),
    (16, 1),
    (16, 2),
]

print(f"\n{'B':>3} {'A':>3} {'tok/步':>9} {'ms/步':>8} {'tok/s':>9} {'显存GB':>8} {'状态'}")
print('-' * 58)
for B, A in configs:
    try:
        for _ in range(3):
            step(B, A)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(8):
            step(B, A)
        torch.cuda.synchronize()
        dt = time.time() - t0
        tok_per_step = B * T * A
        tps = tok_per_step * 8 / dt
        vram = torch.cuda.max_memory_allocated() / 2**30
        flag = ''
        if vram > 7.5:
            flag = '显存吃紧'
        print(f"{B:>3} {A:>3} {tok_per_step:>9,} {dt/8*1000:>8.0f} {tps:>9,.0f} {vram:>8.2f} {flag}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"{B:>3} {A:>3} {'OOM':>9} {'—':>8} {'—':>9} {'—':>8} 显存不足", flush=True)
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

print('\n完成')
