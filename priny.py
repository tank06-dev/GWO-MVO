"""
In cấu hình máy và phiên bản thư viện để ghi vào báo cáo.
Chạy:  python print_env.py
Cài thêm (tùy chọn) để lấy đủ thông tin RAM:  pip install psutil
"""
import os
import platform
import sys

print("=== Hệ điều hành ===")
print("Hệ điều hành :", platform.system(), platform.release())
print("Phiên bản    :", platform.version())
print("Kiến trúc    :", platform.machine())

print("\n=== CPU ===")
print("Bộ xử lý     :", platform.processor() or "không xác định (xem Task Manager)")
print("Số luồng CPU :", os.cpu_count())

try:
    import psutil
    print("Số nhân vật lý:", psutil.cpu_count(logical=False))
    print("RAM          : %.1f GB" % (psutil.virtual_memory().total / 1024 ** 3))
except ImportError:
    print("RAM          : (chưa cài psutil; xem trong Task Manager > Performance > Memory)")

print("\n=== Phần mềm ===")
print("Python       :", sys.version.split()[0])

for name in ("numpy", "matplotlib", "scipy", "pandas"):
    try:
        mod = __import__(name)
        print(f"{name:12s} :", mod.__version__)
    except ImportError:
        print(f"{name:12s} : chưa cài")