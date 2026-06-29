"""
解压 SMP2020 数据集（带密码）
"""

import zipfile
import sys
from pathlib import Path

# 设置UTF-8输出
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 自动查找ZIP文件
import glob
zip_files = glob.glob(r"H:\AI chat\SMP2020-EWECT\*.zip")
if not zip_files:
    raise FileNotFoundError("No ZIP file found in SMP2020-EWECT directory")
zip_path = Path(zip_files[0])
dest_dir = Path(r"H:\AI chat\FUSE\M1_感知层\data\00_raw")
password = b"smp2020ewect"

dest_dir.mkdir(parents=True, exist_ok=True)

print(f"Extracting {zip_path.name}...")
print(f"To: {dest_dir}")
print(f"Password: {password.decode()}")

with zipfile.ZipFile(zip_path, 'r') as zf:
    file_list = zf.namelist()
    print(f"\nFiles in archive ({len(file_list)}):")

    for i, f in enumerate(file_list[:20]):  # Show first 20
        print(f"  {i+1}. {f}")

    if len(file_list) > 20:
        print(f"  ... and {len(file_list) - 20} more")

    print("\nExtracting...")
    zf.extractall(dest_dir, pwd=password)

    print(f"\n[OK] Extracted {len(file_list)} files to {dest_dir}")
