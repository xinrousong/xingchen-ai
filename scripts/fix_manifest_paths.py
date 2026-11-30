# -*- coding: utf-8 -*-
"""迁移 Linux 前的路径清洗：把 manifest / 配置里的 Windows 反斜杠转成 POSIX 斜杠。

为什么需要
----------
`data/mix/manifest.json` 由 Windows 上的 prepare_multi.py 生成，路径写成
``data\\mix\\zh_web.bin``。Linux 上 ``Path("data\\mix\\x.bin")`` 会把反斜杠当成
文件名的一部分，直接报"文件不存在"。

train.py 已经做了运行时归一化（resolve_data_path），所以不改也能跑；
但这个脚本能把磁盘上的记录也洗干净，避免以后 grep / 手工排查时被绕晕。

用法
----
    python scripts/fix_manifest_paths.py --dry-run     # 先看会改什么
    python scripts/fix_manifest_paths.py               # 实际修改（自动备份）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATH_KEYS = ("train_bin", "val_bin", "path", "input")


def fix_obj(obj, changes: list) -> None:
    """递归遍历，把 PATH_KEYS 里的反斜杠换掉。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in PATH_KEYS and "\\" in v:
                obj[k] = v.replace("\\", "/")
                changes.append((k, v, obj[k]))
            elif isinstance(v, (dict, list)):
                fix_obj(v, changes)
    elif isinstance(obj, list):
        for item in obj:
            fix_obj(item, changes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "mix" / "manifest.json"))
    ap.add_argument("--configs", nargs="*", default=None,
                    help="额外要扫描的 yaml（可选，yaml 本身是文本替换）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mp = Path(args.manifest)
    if not mp.exists():
        print(f"[FATAL] 找不到 {mp}")
        return 2

    data = json.loads(mp.read_text(encoding="utf-8"))
    changes: list = []
    fix_obj(data, changes)
    print(f"[manifest] 发现 {len(changes)} 处反斜杠路径")
    for key, old, new in changes[:5]:
        print(f"  {key}: {old} -> {new}")
    if len(changes) > 5:
        print(f"  …… 另外 {len(changes)-5} 处")

    if changes and not args.dry_run:
        backup = mp.with_suffix(".json.bak-before-linux")
        if not backup.exists():
            shutil.copy2(mp, backup)
            print(f"[备份] {backup.name}")
        mp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[写入] {mp}")

    for cfg in args.configs or []:
        cp = Path(cfg)
        if not cp.exists():
            print(f"[跳过] {cp} 不存在")
            continue
        text = cp.read_text(encoding="utf-8")
        if "\\" not in text:
            print(f"[config] {cp.name} 无需修改")
            continue
        fixed = text.replace("\\\\", "/").replace("\\", "/")
        n = text.count("\\") - fixed.count("\\")
        print(f"[config] {cp.name} 替换 {n} 处反斜杠")
        if not args.dry_run:
            cp.write_text(fixed, encoding="utf-8")

    if args.dry_run:
        print("\n[dry-run] 未写入任何文件")
    else:
        print("\n完成。迁移后 train.py 会用正斜杠路径找 bin。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
