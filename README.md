# Live Screen Speech-to-Text

Nhận diện tiếng từ tab trình duyệt hoặc microphone, hiển thị transcript và dịch phụ đề. Chạy local bằng FastAPI, WebSocket và faster-whisper.

## 1. Cài đặt

Cần **Python 3.10–3.12**, **Chrome/Edge**. Các lệnh Windows bên dưới dùng **CMD**, chạy trong thư mục chứa `app.py`.

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Chạy bằng CPU

```cmd
set MOCK_ASR=0
set WHISPER_MODEL=small
set WHISPER_DEVICE=cpu
set WHISPER_COMPUTE_TYPE=int8
set WHISPER_BEAM_SIZE=1
set WINDOW_SECONDS=4.0
set PAUSE_SECONDS=0.5
set OVERLAP_SECONDS=0.6
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Mở **http://127.0.0.1:7860**. Lần đầu cần Internet để tải model; những lần sau ưu tiên model trong cache.

**Dừng:** `Ctrl+C`. Sau khi đổi code hoặc biến môi trường, khởi động lại server rồi nhấn `Ctrl+F5` trên trình duyệt. Biến đặt bằng `set` chỉ áp dụng trong cửa sổ CMD đó.

## 3. Chạy bằng GPU NVIDIA trên Windows

Cần driver NVIDIA tương thích. Cài thư viện CUDA 12/cuDNN 9 trong `.venv` **một lần**, khoảng **0,9 GB** tải về:

```cmd
.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12==12.4.5.8 nvidia-cudnn-cu12==9.5.0.50 nvidia-cuda-runtime-cu12==12.4.127
```

Sau đó chạy:

```cmd
set MOCK_ASR=0
set WHISPER_MODEL=small
set WHISPER_DEVICE=cuda
set WHISPER_COMPUTE_TYPE=float16
set WHISPER_BEAM_SIZE=1
set WINDOW_SECONDS=5.0
set PAUSE_SECONDS=0.5
set OVERLAP_SECONDS=0.6
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860
```

App tự tìm DLL của các gói NVIDIA, không sửa `PATH` toàn hệ thống. Bước nạp model chạy thử inference để phát hiện lỗi trước khi báo sẵn sàng. Xem [yêu cầu GPU của faster-whisper](https://github.com/SYSTRAN/faster-whisper#gpu).

<details>
<summary>Linux/macOS — CPU</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MOCK_ASR=0 WHISPER_MODEL=small WHISPER_DEVICE=cpu WHISPER_COMPUTE_TYPE=int8 .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

</details>

## 4. Sử dụng

1. Mở video ở tab khác và bật tiếng.
2. Chọn đúng **Ngôn ngữ người nói**, ví dụ **English** cho video tiếng Anh.
3. Chọn **Phụ đề đầu ra**. Muốn dịch phải chọn ngôn ngữ đích; **Giữ nguyên ngôn ngữ gốc** chỉ hiện transcript.
4. Nhấn **Chia sẻ tab / màn hình** → chọn tab video → bật **Share tab audio**. Có thể dùng **Dùng microphone** để kiểm tra riêng nhận diện.
5. Chờ Whisper nạp xong. Khi người nói ngắt khoảng 0,5 giây, audio được nhận diện; nói liên tục thì cắt theo giới hạn cửa sổ. Câu gốc hiện trước, bản dịch cập nhật sau.
6. Dùng **Sao chép** hoặc **Tải TXT** để xuất transcript.

Độ trễ gồm thời gian chờ khoảng nghỉ/cửa sổ và thời gian model xử lý. Điểm ngắt theo âm lượng có thể không trùng dấu chấm câu.

## 5. Cấu hình

Đặt biến **trước khi khởi động server**, ví dụ `set WHISPER_BEAM_SIZE=3`. Xem cấu hình đang chạy tại **http://127.0.0.1:7860/health**; endpoint này không xác nhận model đã nạp thành công.

| Biến | Mặc định | Công dụng |
| --- | --- | --- |
| `WHISPER_MODEL` | `small` | `base`/`tiny` nhẹ hơn, có thể giảm độ chính xác. Model mới cần tải lần đầu. |
| `WHISPER_DEVICE` | `cpu` | `cpu`, `cuda` hoặc `auto`. |
| `WHISPER_COMPUTE_TYPE` | `int8` trên CPU, `default` nếu khác | GPU có thể dùng `float16`. |
| `WHISPER_BEAM_SIZE` | `1` | 1–10. Thử `3` để so sánh chất lượng; tốn thêm thời gian xử lý. |
| `WINDOW_SECONDS` | `4.0` | Giới hạn đoạn khi nói liên tục; tối thiểu 0,5 giây. Quá ngắn dễ cắt ngang từ và tăng số lần inference. |
| `PAUSE_SECONDS` | `0.5` | Khoảng nghỉ kết thúc đoạn; phải lớn hơn 0. |
| `OVERLAP_SECONDS` | `0.6` | Audio giữ lại ở chỗ cắt bắt buộc; không âm và nhỏ hơn cửa sổ. |
| `WHISPER_CONTEXT_WORDS` | `40` | Số từ trước làm gợi ý; `0` để tắt nếu lỗi cũ ảnh hưởng câu mới. |
| `WHISPER_INITIAL_PROMPT` | Trống | Gợi ý thuật ngữ, tên riêng hoặc chủ đề. |
| `WHISPER_VAD_FILTER` | `1` | Lọc lời nói bằng Silero VAD trong bước nhận diện; `0` để tắt. |
| `MOCK_ASR` | `0` | `1` hiển thị câu mô phỏng để thử giao diện, không nhận diện audio thật. |

Trạng thái **`ASR Xs / Ys audio · chờ N đoạn`**: nếu `X > Y` hoặc `N` tăng dần, server không theo kịp audio. Ưu tiên GPU hoặc model nhỏ hơn; tăng beam/model lớn hơn có thể làm trễ thêm. Chọn đúng ngôn ngữ để tránh phát hiện lại ở từng đoạn ngắn.

## 6. Lỗi thường gặp

| Hiện tượng | Cách kiểm tra |
| --- | --- |
| Có hình nhưng không có tiếng | Chọn tab Chrome/Edge và bật **Share tab audio**. Thu tiếng toàn màn hình phụ thuộc trình duyệt/hệ điều hành. |
| Chờ nạp Whisper lâu | Kiểm tra terminal, mạng tải model và cấu hình `/health`. |
| Thiếu `cublas64_12.dll` hoặc cuDNN | Chạy lệnh cài GPU ở mục 3 bằng đúng Python trong `.venv`, rồi khởi động lại server. |
| Có transcript nhưng không dịch | Chọn ngôn ngữ đích, kiểm tra Internet và lỗi bên dưới câu. Dịch vụ dịch có thể bị giới hạn. |
| Nhận sai, câu bị vụn | Chọn đúng ngôn ngữ, kiểm tra âm lượng, thử cửa sổ 4–5 giây. Nhạc nền/giọng chồng nhau có thể làm giảm độ chính xác. |
| Âm lượng nhỏ bị bỏ qua | Tắt **Bỏ qua audio rất nhỏ (energy gate)** để thử lại. |
| Cổng 7860 đang được dùng | Dừng server cũ bằng `Ctrl+C` hoặc chọn cổng khác trong lệnh Uvicorn. |

## 7. Kiểm tra

Cài công cụ kiểm tra và chạy tests:

```cmd
.venv\Scripts\python.exe -m pip install "pytest>=8,<10" "httpx>=0.27,<1"
.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

Tests kiểm tra resampling, tách đoạn, overlap, WebSocket, ngữ cảnh, dịch không chặn transcript và lỗi nạp model. Dùng model mô phỏng/stub, không tải Whisper hay gọi dịch vụ dịch.

Thử giao diện bằng câu mô phỏng:

```cmd
set MOCK_ASR=1
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Đặt lại `set MOCK_ASR=0` và khởi động lại server khi muốn nhận diện thật.

## 8. Cấu trúc và giới hạn

```text
app.py                    Backend audio, Whisper và dịch
static/index.html         Giao diện và WebSocket
static/audio-worklet.js   Thu audio mono trong trình duyệt
tests/                    Kiểm tra pipeline và WebSocket
requirements.txt          Phụ thuộc chạy ứng dụng
README.md                 Cài đặt, chạy, cấu hình và xử lý lỗi
.gitignore                Loại môi trường local và cache khỏi Git
```

Audio xử lý trên máy chạy server Python, không ghi ra đĩa. Khi bật dịch, văn bản được gửi tới Google Translate qua `deep-translator` không chính thức. Transcript nằm trong bộ nhớ trang web cho đến khi bạn xuất TXT hoặc đóng trang.

Demo chưa phân biệt người nói hoặc tách giọng chồng nhau. Endpoint dùng âm lượng; Silero VAD áp dụng ở bước nhận diện. Overlap và ngữ cảnh giúp nối đoạn nhưng vẫn có thể lặp/thiếu từ hoặc kéo theo lỗi cũ. Chỉ chạy ở localhost hoặc triển khai HTTPS để dùng quyền thu âm/chia sẻ màn hình.
