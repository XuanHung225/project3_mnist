# Nhận diện chữ số viết tay MNIST bằng CNN

Project III: Ứng dụng học sâu xử lý bài toán phân loại ảnh trên bộ dữ liệu MNIST.

Repo này chứa chương trình chạy lại mô hình đã huấn luyện trên máy tính cá nhân, chỉ dùng CPU (chương 5 của báo cáo). Mô hình `MnistCNN` (421.642 tham số) đạt độ chính xác **99,30%** trên 10.000 ảnh kiểm tra của MNIST.

## Cấu trúc

| Tệp | Chức năng |
|---|---|
| `src/model.py` | Định nghĩa lớp `MnistCNN`, giống lớp dùng khi huấn luyện |
| `src/common.py` | Nạp mô hình lên CPU, tiền xử lý ảnh (chế độ `basic`, `center`), dự đoán |
| `src/eval_local.py` | Đánh giá mô hình trên toàn bộ 10.000 ảnh của tập kiểm tra MNIST bằng CPU |
| `src/predict.py` | Nhận diện ảnh hoặc thư mục ảnh, in nhãn, độ tin cậy và top-3 |
| `src/export_samples.py` | Xuất 20 ảnh mẫu từ tập kiểm tra vào `samples/mnist` |
| `src/eval_samples.py` | Đo độ chính xác trên thư mục ảnh có nhãn trong tên tệp, liệt kê ảnh sai |
| `src/draw_app.py` | Cửa sổ Tkinter vẽ chữ số bằng chuột và dự đoán trực tiếp |
| `model/mnist_cnn.pt` | Trọng số mô hình đã huấn luyện (khoảng 1,7 MB) |
| `samples/mnist/` | 20 ảnh mẫu từ tập kiểm tra MNIST (mỗi chữ số 2 ảnh) |
| `samples/handwritten/` | 29 ảnh chữ số tự viết bằng Paint (500×500, nét đen trên nền trắng) |

Tên tệp ảnh mẫu có dạng `3_01.png`, phần trước dấu gạch dưới là nhãn thật.

## Cài đặt

Môi trường đã thử: Windows 11, Python 3.11, PyTorch 2.15 (bản CPU). Trong PowerShell:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pillow matplotlib
```

## Sử dụng

Chạy các lệnh từ thư mục gốc của repo.

**Đánh giá trên tập kiểm tra MNIST.** Lần chạy đầu sẽ tự tải bộ dữ liệu vào `data/`.

```powershell
python src/eval_local.py
python src/export_samples.py
python src/predict.py samples/mnist
python src/eval_samples.py samples/mnist
```

**Đánh giá trên bộ ảnh tự viết**, với hai chế độ tiền xử lý:

```powershell
python src/eval_samples.py samples/handwritten
python src/eval_samples.py samples/handwritten --center
```

- `basic`: co giãn trực tiếp ảnh về 28×28.
- `center`: tăng tương phản, cắt sát vùng chữ số, co giãn giữ tỷ lệ để cạnh dài bằng 20 pixel, đặt vào giữa khung 28×28 và dời trọng tâm độ sáng về giữa khung, giống cách ảnh MNIST được chuẩn bị.

`predict.py` cũng nhận tùy chọn `--center` và có thể chạy trên một tệp ảnh bất kỳ:

```powershell
python src/predict.py duong/dan/anh.png --center
```

**Ứng dụng vẽ tay:**

```powershell
python src/draw_app.py
```

Vẽ chữ số trên khung 280×280 pixel, mô hình dự đoán trực tiếp trong lúc vẽ. Cửa sổ hiển thị ảnh 28×28 mà mạng nhìn thấy và xác suất của 10 lớp. Ô "Căn giữa kiểu MNIST" (bật sẵn) chọn chế độ `center`. Bấm phím `C` để xóa khung vẽ.

## Kết quả

| Tập ảnh | Chế độ | Đúng / Tổng | Độ chính xác |
|---|---|---|---|
| Tập kiểm tra MNIST (`eval_local.py`) | — | 9.930 / 10.000 | 99,30% |
| `samples/mnist` | `basic` và `center` | 20 / 20 | 100% |
| `samples/handwritten` | `basic` | 26 / 29 | 89,7% |
| `samples/handwritten` | `center` | 29 / 29 | 100% |

Bộ ảnh tự viết chỉ có 29 ảnh, nên mỗi ảnh sai làm độ chính xác thay đổi khoảng 3,4 điểm phần trăm. Các con số trên bộ này chỉ mang tính định tính.
