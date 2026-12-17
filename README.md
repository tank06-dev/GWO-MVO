# GWO / MVO — Phòng thí nghiệm tối ưu hóa

Ứng dụng desktop (Python + Tkinter + Matplotlib) triển khai và trực quan hóa hai thuật toán tối ưu hóa metaheuristic:
- **GWO** (*Grey Wolf Optimizer* — Thuật toán Sói xám)
- **MVO** (*Multi-Verse Optimizer* — Thuật toán Đa vũ trụ)

## 1. Các bài toán hỗ trợ

| STT | Bài toán | Thuật toán demo | Đặc điểm |
| --- | --- | --- | --- |
| 1 | **Hàm Sphere (F1)** | GWO, MVO, So sánh | Bài toán chuẩn không ràng buộc, tùy chỉnh số chiều `D` |
| 2 | **Thiết kế lò xo nén/kéo** (*Tension/Compression Spring*) | GWO | 3 biến liên tục (`d, D, N`), 4 ràng buộc kỹ thuật |
| 3 | **Thiết kế bộ đệm quang BSPCW** (*Optical Buffer*) | GWO | 8 biến liên tục (hàm thay thế surrogate), tối đa hóa NDBP |
| 4 | **Thiết kế bộ truyền bánh răng** (*Gear Train*) | MVO | 4 biến số nguyên (`nA, nB, nC, nD` trong `[12, 60]`) |
| 5 | **Thiết kế dầm hàn** (*Welded Beam*) | MVO | 4 biến liên tục (`h, l, t, b`), 7 ràng buộc kết cấu |

---

## 2. Cấu trúc thư mục

```text
GWO/
├── gui_app.py                  # Ứng dụng giao diện chính (Tkinter + Matplotlib)
├── algorithms.py               # Cài đặt thống nhất thuật toán GWO và MVO
├── problems.py                 # Định nghĩa 5 bài toán tối ưu & ràng buộc
├── visualizations.py           # Vẽ mô phỏng, mô hình kỹ thuật, biểu đồ hội tụ & thống kê
├── test_demo.py                # Unit test kiểm tra chế độ demo và đồng bộ khung hình
├── priny.py                    # In thông tin cấu hình máy & phiên bản thư viện cho báo cáo
├── gwo_sphere.py               # Script độc lập: GWO cho hàm Sphere
├── gwo_spring.py               # Script độc lập: GWO cho bài toán lò xo (bản cơ bản)
├── Gwo_spring_v2.py            # Script độc lập: GWO cho bài toán lò xo (30 lần chạy thống kê)
├── Gwo_optical_buffer.py       # Script độc lập: GWO cho bộ đệm quang BSPCW
├── mvo_sphere.py               # Script độc lập: MVO cho hàm Sphere
├── mvo_Gear _train_Design.py   # Script độc lập: MVO cho bộ truyền bánh răng
├── mvo_Welded_Beam_Design.py   # Script độc lập: MVO cho dầm hàn
├── requirements.txt            # Danh sách thư viện Python cần cài
├── run.bat                     # Script khởi chạy nhanh trên Windows
└── README.md                   # Tài liệu hướng dẫn này
```

---

## 3. Hướng dẫn cách chạy

### Cách 1: Chạy trực tiếp bằng file `.exe` (Không cần cài Python)

Nếu bạn sử dụng bản đóng gói thực thi (`GWO_MVO_Lab_Win64.zip`):
1. Giải nén file `GWO_MVO_Lab_Win64.zip` ra một thư mục bất kỳ.
2. Nhấn đúp chuột vào file **`GWO_MVO_Lab.exe`** để mở ứng dụng.
3. Khi xuất ảnh/báo cáo từ ứng dụng, thư mục `exports/` sẽ được tạo cùng cấp với file `.exe`.

> **Lưu ý Windows Defender / SmartScreen:** Vì file `.exe` chưa ký chứng chỉ số thương mại, lần đầu mở Windows có thể hiện cảnh báo *"Windows protected your PC"*. Hãy nhấn **More info** -> **Run anyway**.

---

### Cách 2: Chạy nhanh từ mã nguồn trên Windows bằng `run.bat`

Yêu cầu máy đã cài **Python 3.10 trở lên** (tải tại [python.org](https://www.python.org/downloads/), nhớ tích chọn **"Add python.exe to PATH"**).

1. Giải nén mã nguồn (hoặc mở thư mục dự án).
2. Nhấn đúp chuột vào file **`run.bat`**.
3. Ở lần chạy đầu tiên, script sẽ tự động tạo môi trường ảo `.venv`, cài đặt `numpy` và `matplotlib` từ `requirements.txt`, rồi mở giao diện chính. Những lần sau sẽ mở ngay lập tức.

---

### Cách 3: Chạy thủ công bằng Terminal / Command Prompt / PyCharm

Mở PowerShell hoặc Command Prompt tại thư mục dự án và chạy lần lượt:

```powershell
# 1. Tạo môi trường ảo
python -m venv .venv

# 2. Kích hoạt môi trường ảo (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# (Nếu dùng Command Prompt thì chạy: .venv\Scripts\activate.bat)

# 3. Cài đặt thư viện
pip install -r requirements.txt

# 4. Chạy ứng dụng giao diện
python gui_app.py
```

Nếu dùng **PyCharm**:
1. Mở thư mục dự án (`File -> Open`).
2. Chọn Python Interpreter là `.venv` (hoặc tạo mới từ `requirements.txt`).
3. Mở file `gui_app.py` và nhấn **Run** (`Shift + F10`).

---

## 4. Chạy các script bài toán rời & kiểm thử

Sau khi kích hoạt `.venv`, bạn có thể chạy riêng từng script dòng lệnh:

```powershell
# Chạy kiểm thử tự động (Unit test)
python -m unittest test_demo -v

# In thông tin cấu hình máy & phiên bản thư viện (dùng cho báo cáo)
python priny.py

# Các script GWO độc lập
python gwo_sphere.py
python gwo_spring.py
python Gwo_spring_v2.py
python Gwo_optical_buffer.py

# Các script MVO độc lập
python mvo_sphere.py
python "mvo_Gear _train_Design.py"
python mvo_Welded_Beam_Design.py
```

---

## 5. Hướng dẫn sử dụng giao diện & phím tắt

1. **Chọn bài toán ứng dụng** ở bảng bên trái (5 bài toán).
2. **Chọn thuật toán** (`GWO`, `MVO`, hoặc `So sánh` cho hàm Sphere) và tùy chỉnh tham số: kích thước quần thể, số vòng lặp tối đa, số lần chạy thống kê, hạt giống ngẫu nhiên (`Seed`).
3. Nhấn **▶ Chạy tối ưu** để bắt đầu tính toán.
4. Khám phá 6 thẻ kết quả:
   - **Mô phỏng**: Hoạt ảnh quá trình hội tụ theo từng vòng lặp.
   - **Mô hình**: Hình vẽ kỹ thuật / không gian nghiệm 3D.
   - **Hội tụ**: Biểu đồ 2×2 (Hội tụ, Độ đa dạng quần thể, Tham số điều khiển, Biến thiên nghiệm).
   - **Biến và ràng buộc**: So sánh biến thiết kế và mức độ thỏa mãn các ràng buộc `g_i <= 0`.
   - **Thống kê**: Dải hội tụ `Mean ± Std` và biểu đồ Boxplot (khi chạy từ 2 lần trở lên).
   - **Báo cáo**: Bảng tổng hợp chi tiết kết quả, hỗ trợ nút **Sao chép** vào Clipboard.
5. Nhấn **Xuất PNG và báo cáo** (góc trên bên phải) để lưu toàn bộ biểu đồ chất lượng cao (**300 DPI**) kèm file `.txt` báo cáo.

**Phím tắt hữu ích:**
- `Space`: Phát / Tạm dừng hoạt ảnh mô phỏng
- `←` / `→`: Lùi / Tiến 1 khung hình mô phỏng
- `F11`: Bật / Tắt chế độ tập trung (toàn màn hình biểu đồ)
- `Esc`: Thoát chế độ tập trung

---

## 6. Tự đóng gói lại file `.exe` (Dành cho lập trình viên)

Nếu bạn chỉnh sửa mã nguồn và muốn tự build lại file `.exe`:

```powershell
pip install pyinstaller
pyinstaller --noconfirm --clean --onefile --windowed --name GWO_MVO_Lab gui_app.py
```

File thực thi sau khi build nằm tại: `dist\GWO_MVO_Lab.exe`.

---

## 7. Xử lý sự cố thường gặp

- **Lỗi `ModuleNotFoundError: No module named 'tkinter'`**: Cài lại Python từ trang chủ `python.org` và đảm bảo mục **tcl/tk and IDLE** được chọn trong trình cài đặt.
- **Lỗi PowerShell không cho chạy `Activate.ps1`**: Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` hoặc dùng `run.bat` / Command Prompt.
- **Chạy file `mvo_Gear _train_Design.py` bị báo không tìm thấy file**: Tên file có dấu cách nên cần đặt trong dấu ngoặc kép: `python "mvo_Gear _train_Design.py"`.
