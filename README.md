# 星辰 · XingChen

一个 166M 的中文小模型，从零手写训练出来的。

没有 transformers，没有 sentencepiece，没有 flash-attention。模型、分词器、训练器
加起来约 3000 行，每一行都能读懂。做这个不是为了跑分，是想搞清楚每个零件到底在干什么。

**现在的状态**：预训练跑完 4.18B token，验证 loss 3.5195；对话微调 1200 步，loss 3.6201。
能说完整的中文句子，但常识很差——问「1+1 等于几」它答「小的 4 岁，大的 16 岁」，
问首都会扯到 1840 年。层数只有 10 层（Qwen2.5-0.5B 是 24 层），
这大概是推理能力不足的结构性原因，下一代打算补到 20 层。

> 代际计划、数据缺口、硬件门槛见 [ROADMAP.md](ROADMAP.md)。

```text
数据 → BPE 分词 → 预训练（MLA + MoE + MTP + mHC）→ SFT → 缓存解码生成
```

## 它学到了什么

架构不是拍脑袋定的，每一块都能指到一篇论文的具体章节：

| 星辰模块 | 学自哪里 | 一句话说明 |
|---|---|---|
| `MLAAttention` | DeepSeek-V2（arXiv:2405.04434） | KV 只存 288 个数/token/层，标准多头要 1536 |
| `MoEFeedForward` | DeepSeekMoE（arXiv:2401.06066） | 12 个路由专家 + 2 个共享，每 token 走 6 个 |
| `e_bias` 负载均衡 | DeepSeek-V3（arXiv:2412.19437） | 不加辅助损失，靠偏置调负载 |
| `MTPModule` | DeepSeek-V3 | 多预测一个 token，本意是加速推理（实测没成，见下） |
| `HyperConnection` | mHC（arXiv:2512.24880） | 残差扩成 2 条流，Sinkhorn 约束，初始等价标准残差 |
| 数据管线 | DeepSeek LLM（arXiv:2401.02954） | 整库编成一维 token 流 + memmap 随机窗口 |

> DeepSeek 近期的 DeepInfer 是推理服务框架、Harness 是 Agent 运行时，都不是训练框架。
> 对「从零训练」有价值的是模型架构这条线，星辰取的是这条。

## 快速开始

```bash
# 需要 Python 3.10+ 和 CUDA 版 torch（本项目在 torch 2.14 + CUDA 12.8 上开发）
python scripts/prepare_data.py --corpus data/sample_corpus.txt --vocab_size 4096

# 1. 预训练 tiny（约 52M 参数，2.9GB 显存，可以边跑边做别的事）
python scripts/train.py --config configs/tiny.yaml                  # 完整 2000 步
python scripts/train.py --config configs/tiny.yaml --max_iters 60   # 快速冒烟

# 2. （可选）另开终端看训练曲线，浏览器打开 http://127.0.0.1:8765
python scripts/monitor.py

# 3. 续写 / 交互（--prompt 单次，省略则进 REPL）
python scripts/chat.py --ckpt checkpoints/latest.pt --prompt "夜空中的星星" --max_new 120

# 4. 断点续训
python scripts/train.py --config configs/tiny.yaml --resume checkpoints/latest.pt
```

**主线配置**是 `configs/mix-run.yaml`（166M / 10 层 / MoE，需 8GB 显存独占）。
它会加载 `data/mix/` 下九个源的 bin，共 4.18B token——这份语料不在仓库里，需要自己准备。
想先跑通流程用 `configs/tiny.yaml` 就够，10 分钟能看到 loss 下降。

## 目录结构

```text
xingchen/
├── xingchen/
│   ├── config.py       # dataclass 配置 + YAML 加载（数值自动纠正）
│   ├── tokenizer.py    # 纯 Python 字节级 BPE（训练/编码/解码/存取）
│   ├── data.py         # uint32 bin + memmap 随机窗口采样
│   ├── model.py        # MLA / MoE / MTP / mHC / Block / 缓存
│   └── generation.py   # temperature / top-k / top-p / 重复惩罚 / n-gram 禁复现
├── scripts/
│   ├── prepare_data.py # 分词器训练 + 语料编码
│   ├── train.py        # 训练循环（AMP/梯度累积/余弦调度/续训/中途采样）
│   ├── chat.py         # 续写与 REPL
│   └── monitor.py      # 零依赖训练面板（浏览器看 loss 曲线）
├── configs/
│   ├── tiny.yaml       # 52M，全组件开启，跑通流程用
│   ├── mix-run.yaml    # 166M 主线，九源语料
│   └── mix-h.yaml      # 390M，H 方案（20 层），待 FP8 验证
└── data/
    └── sample_corpus.txt  # 自带演示语料（约 2.6k 字）
```

## 实测记录（RTX 5060 Laptop 8GB）

**主线一次完整预训练**（2026-11-26 → 11-30，中断两次后跑满）：

| 指标 | 数值 |
|---|---|
| 语料 | 4.18B token（中文网页 / 百科 / 书籍 / 交互 + 英文网页 / 百科 / 教育 + 代码 + 数学，九源加权） |
| 训练量 | 732,420 步 × 8 × 512 ≈ 3.0B token（语料重复不到 1 遍） |
| 验证 loss | **3.5195**（起点 10.7） |
| 吞吐 | 约 8,000 tok/s，峰值显存 4.37GB |
| 耗时 | 约 100 小时（含三次中断与恢复） |

**对话微调**：11,983 条，1200 步，验证 loss 3.6201。

**两个必须知道的失败**：

- **投机解码不达标**。MTP 分支训好了（接受率 45.4%），但实测加速只有 1.10x，
  目标是 2x。根因是 45% 接受率下，55% 的步要走三次前向，平均每 token 1.76 次前向。
  这一代不启用，脚本留在 `scripts/bench_speculative.py`。
- **灾难性遗忘**。SFT 后 val loss 从 3.5195 涨到 3.6201，replay 0.2 挡不住。
  下一代要把 replay 提到 0.4。

**如果只跑 tiny 演示**：20k tok/s、峰值 2.9GB、500 步 loss 8.59 → 0.005。
自带语料只有 2150 token，train loss 会背到接近 0、验证 loss 回升是必然的（模型在背书），
想看真学习请换 ≥ 数十 MB 的语料。

## 换真实语料

已内置中文维基百科全流程（实测 300MB 语料、143k 篇、92M token）：

```bash
# 1. 下载 parquet 分片（走 hf-mirror，选 2 个分片约 390MB）
curl -L -o data/wiki/raw/train-00002.parquet \
  "https://hf-mirror.com/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00002-of-00006.parquet"
curl -L -o data/wiki/raw/train-00003.parquet \
  "https://hf-mirror.com/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-00003-of-00006.parquet"

# 2. 清洗成 txt（文章间用 =DOC= 分隔；4 秒）
$PY scripts/build_wiki_corpus.py --max_mb 300

# 3. 训 16k 分词器 + 并行编码（多进程，约 3 分钟）
$PY scripts/prepare_data.py --corpus data/wiki/corpus.txt --vocab_size 16384 --out_dir data/wiki --sample_mb 2

# 4. 训练（configs/tiny-wiki.yaml 已配好 24000 步 ≈ 98M token ≈ 90 分钟）
$PY scripts/train.py --config configs/tiny-wiki.yaml
```

其他中文开放语料（Skywork、OSCAR 等）同样走第 3 步之后的流程。
分词器为百 MB 级语料做过工程化：预切分（GPT-2 同思路）+ 堆增量训练 + 多进程编码。

**血泪教训**：手写注意力必须加因果掩码。漏掉时 loss 会"假性趋零"
（模型从未来位置抄答案，train/val 双双跌到 0.03），而生成看起来一切正常
（解码走 KV 缓存天然只见过去）——见到"好得不真实的 loss"先查这里。

## 下一步（按"能不能做成"排的）

| 方向 | 现状 | 下一步 | 卡在哪 |
|---|---|---|---|
| **参数规模** | 166M / 10 层 | **390M / 20 层** | FP8 能不能省一半显存 |
| 后训练 | SFT 1200 步 | 500 题评测集 + GRPO | 没有尺子，训完不知道好坏 |
| 数据 | 4.18B token | 7B（G1 需要） | 差 2.8B，抓取要 1~2 周 |
| 长上下文 | 512 | 1,024 | 显存，每加一倍激活涨约 0.5GB |
| 推理解码 | 逐 token | — | 投机解码已测 1.10x，**等 1B 再试** |
| 稀疏注意力 | 稠密 | DSA / CSA | 远期，512 上下文用不上 |

**为什么不直接上 1B**：1B 需要 20B token（Chinchilla 的 20 倍），现有 4.18B 差 16 倍。
按现在的抓取速度要半年以上。数据不够时上 1B，得到的是「更大的欠拟合」——loss 好看但更笨。

## 参考

- DeepSeek LLM: arXiv:2401.02954 · DeepSeekMoE: arXiv:2401.06066
- DeepSeek-V2 (MLA): arXiv:2405.04434 · DeepSeek-V3 (MoE/MTP): arXiv:2412.19437
- mHC (V4 超连接): arXiv:2512.24880
- DeepSeek 开源基础设施: github.com/deepseek-ai（FlashMLA / DeepEP / DeepGEMM / 3FS）

## 开源说明

**许可**：代码 MIT（见 [LICENSE](LICENSE)）。

模型权重、训练语料，以及 `data/writings/` 下的人格内容（宪法 / 故事 / 问答）**不在本仓库中，
也不随本仓库授权**。仓库只收录 `constitution.example.txt` 作为格式模板——那是一份占位示例，
不含任何真实人设。

**这个仓库里有什么、没有什么**：

| 有 | 没有 |
|---|---|
| 全部手写代码（约 3000 行，含 MLA / MoE / mHC / MTP） | 模型权重（`*.pt`，单文件 1.9 GB） |
| 配置、评测脚本、架构文档与实验记录 | 训练语料与 token 流（`data/wiki/`、`data/sft/`） |
| 人格内容的**格式模板**（`constitution.example.txt`、`使用说明.md`） | 实际的人格内容（属私人创作） |
| C 加速的 BPE、数据管线、基准脚本 | 第三方 SFT 数据（alpaca-zh，仅本地研究使用） |

> 每次训练的 `checkpoints-*/train_log.jsonl`（loss / lr / 吞吐 / 显存逐步记录）是**有意保留**的
> 研究素材，单文件约 370 KB，可以直接对照不同配置的收敛情况。

**复现一次训练的最小步骤**（先用中文维基 300MB 跑通，再换大语料）：

```bash
# 1) 准备语料（中文维基 parquet 分片，约 390MB）
python scripts/build_wiki_corpus.py --max_mb 300
python scripts/prepare_data.py --corpus data/wiki/corpus.txt --vocab_size 16384 \
       --out_dir data/wiki --workers 8

# 2) 预训练（166M，8GB 笔记本约 1.5 小时 / 9,200 万 token）
python scripts/train.py --config configs/tiny-wiki.yaml

# 3) 对话微调（掺 20% 旧数据防遗忘）
python scripts/train_sft.py --init checkpoints-tiny-wiki/latest.pt \
       --out_dir checkpoints-sft-wiki --batch_size 4 --max_iters 1200 --lr 2e-5 \
       --replay_bin data/wiki/train.bin --replay_prob 0.2

# 4) 对话
python scripts/chat.py --ckpt checkpoints-sft-wiki/latest.pt --sft
```

**两代实测对照**（同一台 RTX 5060 Laptop 8GB）：

| 指标 | 中文维基 9,200 万 token | **九源 3.0B token（主线）** |
|---|---|---|
| 验证 loss | 3.06 | **3.5195** |
| 吞吐 | 4.5k tok/s（batch 2 × accum 8） | 8.0k tok/s（batch 8） |
| 耗时 | 约 1.5 小时 | 约 100 小时 |
| 对话表现 | 碎片拼接感明显 | 能说完整句子 |

> **两次的 loss 不能直接比**。语料不同（单一 wiki vs 九源混合），难度不一样。
> 九源那版 loss 更高，但中文更自然、能处理的类型更多。

**已知局限**：常识和数学很弱（1+1 会答错，首都会扯到 1840 年）；层数只有 10 层，
推理深度不足；SFT 后 val loss 从 3.5195 涨到 3.6201，replay 0.2 挡不住遗忘。
想突破需要更大参数 + 更多语料，见 [ROADMAP.md](ROADMAP.md)。

**贡献**：欢迎提 Issue 讨论架构与数据配方。这个项目的定位是「每一行都能读懂的全栈 LLM 实验台」，请优先保证可读性。
