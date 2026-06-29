"""
找到并复制训练数据文件到raw目录根目录
"""

import glob
from pathlib import Path
import shutil
import sys

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

raw_dir = Path(r"H:\AI chat\FUSE\M1_感知层\data\00_raw")

# 查找所有训练数据文件
xlsx_files = glob.glob(str(raw_dir / "**" / "*train*.xlsx"), recursive=True)
txt_files = glob.glob(str(raw_dir / "**" / "*train*.txt"), recursive=True)

print("[FOUND] Training files:")
for f in xlsx_files + txt_files:
    size = Path(f).stat().st_size / 1024
    print(f"  {Path(f).name}: {size:.1f} KB")

# 复制到根目录
dest_files = []
for src in xlsx_files:  # 优先使用XLSX
    src_path = Path(src)
    dest = raw_dir / src_path.name
    shutil.copy(src, dest)
    dest_files.append(dest)
    print(f"\n[COPIED] {src_path.name} -> {dest.name}")

print(f"\n[OK] {len(dest_files)} files ready in {raw_dir}")
