#!/usr/bin/env bash
# 在 WSL 里跑，检查"能不能在这台机器上训练星辰"
#
# 用法（在 WSL 终端里）：
#   cd /mnt/d/dsh-demo/xingchen
#   bash wsl_check.sh
#
# 输出会告诉你：GPU 是否可用、Python 版本是否兼容 torch、内存够不够、磁盘剩多少。

echo "=========== 1. 系统 ==========="
lsb_release -d 2>/dev/null || cat /etc/os-release | head -2
uname -r
echo

echo "=========== 2. Python ==========="
for v in python3 python3.12 python3.13 python3.14; do
    if command -v "$v" >/dev/null 2>&1; then
        printf "  %-12s %s  (%s)\n" "$v" "$($v --version 2>&1)" "$(command -v $v)"
    fi
done
echo "  ⚠️ torch 2.14 官方 wheel 通常只到 3.13；3.14 需要自己编译或等新版"
echo

echo "=========== 3. GPU 直通 ==========="
if [ -e /dev/dxg ]; then
    echo "  /dev/dxg 存在 ✓（WSL GPU 直通已启用）"
else
    echo "  ✗ 没有 /dev/dxg，GPU 不可用"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "  ✗ 找不到 nvidia-smi（Windows 端驱动可能不支持 WSL CUDA）"
fi
echo

echo "=========== 4. torch ==========="
python3 - <<'PY' 2>&1 | head -5
try:
    import torch
    print(f"  torch {torch.__version__} | cuda {torch.version.cuda} | available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  设备：{torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info()
        print(f"  显存：{total/2**30:.2f}GB 总，{free/2**30:.2f}GB 空闲")
except ImportError:
    print("  未安装 torch")
PY
echo

echo "=========== 5. 内存 ==========="
free -h | head -2
echo "  ⚠️ WSL2 默认上限 = 物理内存 50% ≈ 7.8GB；训练 166M 需要约 9.8GB 提交"
echo "     需在 C:\\Users\\<你>\\.wslconfig 里写 memory=12GB"
echo

echo "=========== 6. 磁盘 ==========="
df -h / | tail -1
echo "  ⚠️ vhdx 在 C 盘（当前 2.9GB，C 盘剩 48.5GB）"
echo "     数据 15.7GB + ckpt 9.3GB 导入后 vhdx 会涨到约 28GB"
echo

echo "=========== 7. 结论怎么读 ==========="
cat <<'TXT'
  ✓ 可以试：/dev/dxg 存在 + nvidia-smi 正常 + 有 python3.12/3.13
  ⚠️ 有条件：只有 python3.14 → 得先装 3.12，否则装不了 torch
  ✗ 别试：没有 /dev/dxg 或 nvidia-smi 报错 → Windows 驱动不支持 WSL CUDA

  即使全部 ✓，WSL 也只适合"验证能不能跑"，不适合长期训练：
  内存上限、vhdx 在 C 盘、CUDA 有 1~3% 虚拟化开销。
TXT
