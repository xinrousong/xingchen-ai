# 星辰 · 迁移到 Linux 手册

> 写于 2026-11-29。目标：G0 训完、M1.5 SFT 做完之后，把整个训练环境搬到 Linux，之后的扩容（290M→1B）都在上面跑。
> 前置决定（已定）：M1.5 在 Windows 上做完再迁；迁完在 Linux 上做 290M 扩容。

---

## 〇、为什么值得迁（对照之前踩过的坑）

| Windows 上的问题 | Linux 是否解决 | 说明 |
|---|---|---|
| 点一下控制台训练就停（QuickEdit） | ✅ 彻底消失 | 没有这个概念 |
| 显示器关闭/切后台速度掉一半 | ✅ 大幅改善 | page cache 不激进回收，可用 `vm.swappiness` 调 |
| 新型待机冻结进程 | ✅ 可控 | 可以彻底禁掉 suspend/hibernate |
| Windows 更新重启打断训练 | ✅ 消失 | 只在你手动重启时重启 |
| Defender 扫描锁文件（`atomic_replace` 重试） | ✅ 消失 | 没有实时扫描 |
| WDDM 显存开销 | ✅ 省 200~400MB | CUDA 直连，显存略多 |
| 路径反斜杠、编码、CRLF | ⚠️ 需要处理 | 见第五节，脚本已备 |
| 显卡掉卡（Code 43/PHANTOM） | ⚠️ 概率低但仍有 | 驱动问题两边都可能遇到 |

**一句话**：Windows 上那个"2000 到 8000 之间跳"的速度，主因是内存换页；Linux 的内存管理更保守，这个波动会小很多。

---

## 一、迁移时机（重要）

```
G0 训完（约 4 小时后）
  → M1.5 SFT（Windows，约 1 小时）
  → 迁移到 Linux          ← 数据此时已经稳定，传一次就够
  → Linux 上做 G0.5 扩词表 + 290M 扩容
```

**为什么 M1.5 在 Windows 做完再迁**：
- M1.5 只要 1 小时，迁移环境还没验证好就做它，风险不值当
- 迁完数据不再变化，避免"迁到一半又在写新 ckpt"

**为什么不在 Windows 上直接扩 290M**：
- 290M 要训 5.2B token，按当前速度 13 天，中途遇到更新/待机的概率很高
- Linux 上一次跑完的概率大得多

---

## 二、要带走什么

| 内容 | 大小 | 必须 | 说明 |
|---|---|---|---|
| `xingchen/`（代码） | 约 50MB | ✅ | 含 scripts、configs、xingchen |
| `data/mix/*.bin` | **15.7GB** | ✅ | 9 训练 + 9 验证 |
| `data/mix/tokenizer*.json` | 2MB | ✅ | 含 v1 备份和 v3 新词表 |
| `checkpoints-base-run/` | **9.3GB** | ✅ | latest.pt + 3 个 ckpt（nan.pt 可删，省 1.9GB） |
| `checkpoints-base-sft/`（M1.5 产出） | 约 2GB | ✅ | 迁移前生成 |
| `corpus-v2/corpus/*.txt` | **20GB** | ⭕ 可选 | 只有需要补数据/重编码时才带 |
| 旧 ckpt 目录（base/base-wiki 等） | 约 5GB | ❌ | 已作废，不用带 |

**最小迁移量**：约 27GB（不含 corpus-v2）。**全量**：约 47GB。

**磁盘规划**：Linux 分区至少 **150GB**（当前 27GB + 扩容后数据 28GB + ckpt 多代 20GB + 余量）。

---

## 三、目标环境

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | Ubuntu 24.04 LTS | 驱动支持最好；22.04 也行 |
| GPU 驱动 | **>= 580**（支持 CUDA 13.0） | ⚠️ RTX 5060 是 Blackwell（sm_120），驱动太老认不出 |
| CUDA | 13.0（随 torch 走，不必单独装 toolkit） | |
| Python | 3.12 或 3.13 | 当前 Windows 上是 3.13.14 |
| PyTorch | 2.14+，cu130 | 与 Windows 版本一致，确保 ckpt 能读 |
| 内存 | 建议 32GB | 现在 15.7GB 是瓶颈，扩容后更紧 |
| 磁盘 | 150GB+ | 见上 |

⚠️ **最大的技术风险是驱动**：Blackwell 架构需要较新的驱动。**先在 Live USB 里跑一句 `nvidia-smi` 确认能认出 5060，再决定装不装**。

---

## 四、迁移步骤

### 第 1 步：Windows 上做预处理（5 分钟）

```powershell
cd D:\dsh-demo\xingchen

# 1) 清理可删文件，减少传输量
Remove-Item checkpoints-base-run\nan.pt -ErrorAction SilentlyContinue

# 2) 路径清洗：把 manifest 里的反斜杠转成正斜杠（Linux 上找不到反斜杠路径）
"<python>" -u scripts\fix_manifest_paths.py

# 3) 记录当前状态，迁移后对照
Get-Content checkpoints-base-run\train_log.jsonl -Tail 1 | Out-File migrate-checklist.txt
"<python>" -c "import torch;c=torch.load(r'checkpoints-base-run/latest.pt',map_location='cpu',weights_only=False,mmap=True);print('iter',c['iter'],'sha',c['tokenizer_sha'][:16])" | Out-File -Append migrate-checklist.txt

# 4) 校验所有 bin 的 sha（迁移后要对比）
"<python>" -u -c "import hashlib,pathlib;[print(p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16]) for p in sorted(pathlib.Path('data/mix').glob('*.bin'))]" | Out-File -Append migrate-checklist.txt
```

### 第 2 步：传输（1~2 小时，取决于硬盘）

**方式 A：移动硬盘**
- 格式必须 **exFAT 或 NTFS**（FAT32 不支持 >4GB 的单文件，`latest.pt` 是 1.9GB，刚好踩线）
- 直接把 `xingchen/` 整个拷过去

**方式 B：局域网 rsync**
```bash
# Linux 上执行（Windows 需开 OpenSSH Server）
rsync -avP --progress /mnt/d/xingchen/ ~/xingchen/
```

**方式 C：只传必须的**（省一半时间）
```bash
# 只传代码 + data/mix + checkpoints
rsync -avP --exclude='checkpoints-base/' --exclude='checkpoints-base-wiki/' \
  --exclude='corpus-v2/' --exclude='*.pt.tmp' \
  /mnt/d/dsh-demo/xingchen/ ~/xingchen/
```

### 第 3 步：装环境（30~60 分钟）

```bash
# 1) 装驱动（用 Ubuntu 自带工具最省事）
sudo ubuntu-drivers install
# 或指定版本：sudo apt install nvidia-driver-580
sudo reboot

# 2) 确认 GPU 认得出
nvidia-smi          # 必须看到 RTX 5060 Laptop GPU

# 3) Python 环境
sudo apt install -y python3.12 python3.12-venv python3-pip
python3.12 -m venv ~/venv-xc
source ~/venv-xc/bin/activate

# 4) PyTorch（cu130）
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install numpy pyyaml

# 5) 自检
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 期望：2.14.x True NVIDIA GeForce RTX 5060 Laptop GPU
```

⚠️ **如果 torch 报 "no kernel image is available"**：说明 cu130 的 wheel 没带 sm_120 内核，换 cu128 或更新版本。

### 第 4 步：验证续训（10 分钟）

```bash
cd ~/xingchen
chmod +x launch_run.sh halt_train.sh systemd/*.sh

# 1) bin 完整性（与 Windows 上记录的 sha 对比）
python - <<'PY'
import hashlib, pathlib
for p in sorted(pathlib.Path('data/mix').glob('*.bin')):
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
PY

# 2) 词表与 ckpt 匹配
python -c "
import torch, hashlib
c=torch.load('checkpoints-base-run/latest.pt',map_location='cpu',weights_only=False,mmap=True)
sha=hashlib.sha256(open(c['tokenizer_path'],'rb').read()).hexdigest()
print('ckpt iter', c['iter'])
print('ckpt 记录 sha', c['tokenizer_sha'][:16])
print('实际文件 sha', sha[:16])
print('匹配' if sha==c['tokenizer_sha'] else '❌ 不匹配，别继续')
"

# 3) 干跑 20 步（确认显存和 loss 接得上）
PY=~/venv-xc/bin/python python -u scripts/train.py \
  --config configs/mix-run.yaml \
  --resume checkpoints-base-run/latest.pt \
  --out_dir /tmp/xc-dry --max_iters $(python -c "
import torch;print(torch.load('checkpoints-base-run/latest.pt',map_location='cpu',weights_only=False,mmap=True)['iter']+20)")

# 4) 正式启动
./launch_run.sh
```

**验收点**：
- `device: cuda`
- 第一条 loss ≈ 3.5（不是 10.7）
- 显存 < 8GB
- tok/s > 3000（Linux 上应该比 Windows 稳定）

### 第 5 步：设为开机自启（可选，但推荐）

```bash
sudo cp systemd/xingchen-train.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now xingchen-train

# 看状态
systemctl status xingchen-train
journalctl -u xingchen-train -f

# 停止
sudo systemctl stop xingchen-train
```

⚠️ 用 systemd 时**不要**再用 `launch_run.sh` 启动，否则会起两个进程。二选一。

---

## 五、已知坑（迁移必看）

| 症状 | 原因 | 处理 |
|---|---|---|
| `FileNotFoundError: data\mix\zh_web.bin` | manifest 里的反斜杠 | 跑 `fix_manifest_paths.py`；`train.py` 已内置运行时归一化 |
| `nvidia-smi` 认不到卡 | 驱动太老，不支持 Blackwell | 装 >= 580 的驱动，或先用 Live USB 验证 |
| `no kernel image is available` | torch wheel 没带 sm_120 | 换 cu128 / 更新 torch |
| `PermissionError` 在存 ckpt 时 | 文件权限/挂载问题 | 确认目录属主是自己的；别在 NTFS 挂载点上训练（性能差且权限乱） |
| 训练速度只有几百 tok/s | 数据放在了 `/mnt/xxx`（NTFS/exFAT 挂载） | **数据和 ckpt 必须放在 ext4 本地盘** |
| 内存还是不够 | 15.7GB 物理内存 | `sudo sysctl vm.swappiness=10`；长期解法是加内存 |
| 关掉 SSH 训练就停 | 没用 setsid/systemd | 用 `launch_run.sh`（已 setsid）或 systemd |
| 系统休眠导致训练挂起 | 默认电源策略 | `sudo systemctl mask sleep.target suspend.target hibernate.target` |

**最重要的一条**：**数据和 ckpt 一定要放在 ext4 分区**，不要放在 Windows 分区的挂载点上。
NTFS 上训练不仅慢，`atomic_replace` 的语义也不对。

---

## 六、回滚方案

迁移不需要删 Windows：
1. **保留 Windows 分区和原目录**，至少等到 Linux 上跑完一次完整续训
2. `latest.pt` 在两边各留一份
3. 如果 Linux 上出问题，Windows 那边 `./launch_run.ps1` 随时可以续

**判断"迁移成功"的标准**：Linux 上连续跑满 24 小时，速度稳定、loss 正常下降、没有中断。

---

## 七、迁移前后要跑的命令速查

```bash
# 迁移前（Windows）
<py> -u scripts/fix_manifest_paths.py
<py> -c "import torch;c=torch.load('checkpoints-base-run/latest.pt',map_location='cpu',weights_only=False,mmap=True);print(c['iter'])"

# 迁移后（Linux）
nvidia-smi
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
sha256sum data/mix/*.bin | head -3
./launch_run.sh
tail -f train.out
```

---

## 八、附：新加的两个 Linux 脚本

| 文件 | 作用 | 与 Windows 版的差别 |
|---|---|---|
| `launch_run.sh` | 启动训练+看门狗+面板 | 用 `setsid nohup`，输出重定向到 `train.out`，SSH 断开不影响 |
| `halt_train.sh` | 停止三个进程 | 多一步 SIGKILL 兜底 |
| `systemd/xingchen-train.service` | 开机自启 + 崩溃重启 | 比 nohup 更稳，`Restart=on-failure` |
| `systemd/run_train_foreground.sh` | systemd 的包装 | 判断有没有 latest.pt 决定是否续训 |
