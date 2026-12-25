# RAG Chatbot Demo

Chatbot đọc dữ liệu từ file `sample_data.txt`, chỉ trả lời trong phạm vi file.
Ngoài phạm vi file → trả lời "không biết", không bịa.

## Đã test sẵn (không cần API key)
Phần load file + chunking đã chạy thử thật: file mẫu chia thành **8 đoạn (chunks)** hợp lý theo từng mục quy định.

## Cách chạy full (dùng Google Gemini API - FREE, không cần thẻ)

```bash
# 1. Tạo virtual env
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Lấy API key MIỄN PHÍ tại https://aistudio.google.com/app/apikey
#    (đăng nhập bằng Google, bấm "Create API key", không cần thẻ tín dụng)

# 4. Thêm API key
cp .env.example .env
# Mở .env, dán key thật vào: GOOGLE_API_KEY=AIzaSy-xxxxx

# 5. Chạy
python rag_demo.py
```

Free tier Gemini đủ dùng thoải mái cho đồ án: model `gemini-2.5-flash` cho phép khoảng 250 request/ngày, thừa sức test và demo trước lớp.

## Chạy giao diện web (Streamlit)

Sau khi đã setup xong (venv, cài thư viện, có .env với GOOGLE_API_KEY), chạy:

```bash
streamlit run app.py
```

Trình duyệt tự mở ra `http://localhost:8501` với giao diện chat. `app.py` tái sử dụng nguyên logic từ `rag_demo.py` (không viết lại), chỉ thêm giao diện web lên trên — nên 2 bản luôn trả lời giống nhau.

## Cấu trúc pipeline trong `rag_demo.py`

| Hàm | Việc | Bước RAG |
|---|---|---|
| `build_vectorstore()` | Load file → chunk → embedding → lưu Chroma | Retrieval setup |
| `ask()` | Tìm đoạn liên quan + check ngưỡng similarity + gọi GPT | Retrieval + Generation |
| `SYSTEM_PROMPT` | Ép GPT chỉ trả lời trong context, không bịa | Chống hallucination |

## 3 lớp phòng thủ chống bịa (quan trọng nhất bài)

1. **System prompt** ép rõ ranh giới: chỉ dùng context, không dùng kiến thức ngoài.
2. **Ngưỡng similarity** (`SIMILARITY_THRESHOLD`): nếu đoạn tìm được không đủ liên quan → trả lời "không biết" **ngay**, không gọi GPT.
3. **temperature=0**: giảm tối đa khả năng GPT "sáng tạo" thêm.

## 3 câu test có sẵn trong code

- "Đơn hoãn thi nộp ở đâu?" → có trong file → trả lời đúng
- "Điểm bao nhiêu thì qua môn?" → có trong file → trả lời đúng
- "Học phí một kỳ là bao nhiêu?" → **KHÔNG** có trong file → phải trả lời "không biết"

## Thay bằng dữ liệu thật của trường

Đổi nội dung `sample_data.txt` thành file quy chế thật (hoặc dùng `PyPDFLoader` thay `TextLoader` nếu là file PDF), giữ nguyên phần code còn lại.
