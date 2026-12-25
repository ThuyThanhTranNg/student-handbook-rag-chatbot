# 🎓 Student Handbook RAG Chatbot

Trợ lý hỏi đáp quy định và tiện ích dành cho sinh viên, xây dựng theo kiến trúc **RAG (Retrieval-Augmented Generation)**. Hệ thống chỉ trả lời dựa trên tài liệu nội bộ (`sample_data.txt`) và tự động từ chối khi câu hỏi nằm ngoài phạm vi tài liệu, hạn chế tối đa tình trạng AI bịa thông tin (hallucination).

## 🛠️ Công nghệ sử dụng

- **Ngôn ngữ:** Python 3.11+
- **RAG Framework:** LangChain (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-google-genai`)
- **Vector Database:** ChromaDB
- **LLM & Embedding:** Google Gemini API (`gemini-3.5-flash` & `models/gemini-embedding-001`)
- **Giao diện Web:** Streamlit

## ✨ Tính năng chính

- **Tra cứu theo ngữ cảnh (RAG Pipeline):** Chia nhỏ văn bản (`chunk_size=450`, `chunk_overlap=60`), tạo vector embedding và lưu trữ cục bộ bằng ChromaDB.
- **3 lớp phòng thủ chống bịa (Anti-Hallucination):**
  1. **System Prompt** ràng buộc chỉ sử dụng thông tin trong ngữ cảnh truy xuất được.
  2. **Ngưỡng Similarity (`SIMILARITY_THRESHOLD = 0.55`):** Nếu không tìm thấy đoạn đủ liên quan, hệ thống trả lời *"Xin lỗi, tôi không có thông tin này trong tài liệu."* ngay mà không gọi LLM.
  3. **`temperature=0`:** Giảm thiểu suy diễn ngoài tài liệu.
- **Giao diện Web trực quan (`app.py`):**
  - Sidebar **Sổ tay Sinh viên** với các nút **Câu hỏi gợi ý** bấm dùng ngay và danh sách **Chủ đề hỗ trợ**.
  - Lưu lịch sử hội thoại theo phiên, bộ đếm số câu đã hỏi và nút xóa lịch sử chat.
- **Dữ liệu mẫu đa dạng (`sample_data.txt`):** Gồm **13 chủ đề** (15 chunks) về hoãn thi, hoãn NVQS, điểm qua môn, bảo lưu, cấp lại thẻ sinh viên, học phí, nhà xe, thư viện, học bổng, đăng ký tín chỉ, ký túc xá, wifi/tài khoản IT và điều kiện xét tốt nghiệp.

## 📁 Cấu trúc thư mục

| File | Vai trò |
|---|---|
| `rag_demo.py` | Pipeline RAG cốt lõi (`build_vectorstore()`, `ask()`, `SYSTEM_PROMPT`) và chế độ chạy CLI |
| `app.py` | Giao diện web Streamlit tái sử dụng logic từ `rag_demo.py` |
| `sample_data.txt` | Dữ liệu quy định & sổ tay sinh viên (13 chủ đề) |
| `requirements.txt` | Danh sách thư viện phụ thuộc |
| `.env.example` | Mẫu cấu hình biến môi trường (`GOOGLE_API_KEY`) |

## 🚀 Hướng dẫn cài đặt & chạy

### 1. Cài đặt môi trường

```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 2. Cấu hình API Key

Lấy Google Gemini API key miễn phí tại [Google AI Studio](https://aistudio.google.com/app/apikey), sau đó tạo file `.env` từ file mẫu:

```bash
cp .env.example .env
```

Mở `.env` và điền key của bạn:

```env
GOOGLE_API_KEY=AIzaSy-your-api-key
```

### 3. Chạy ứng dụng

- **Chạy giao diện Web (Streamlit):**

```bash
python -m streamlit run app.py
```

Mở trình duyệt tại `http://localhost:8501`.

- **Hoặc chạy trên Terminal (CLI):**

```bash
python rag_demo.py
```

## 🧪 Ví dụ kiểm thử

- `"Nhà xe sinh viên ở đâu và giá vé thế nào?"` → Trả lời đúng vị trí bãi xe, giờ mở cửa và giá vé lượt/tháng.
- `"Học phí nộp ở đâu và hạn đóng khi nào?"` → Trả lời đúng hình thức nộp trực tuyến, phòng Tài chính - Kế toán và thời hạn.
- `"Giá vé máy bay đi Hà Nội?"` → Ngoài tài liệu → Trả lời `"Xin lỗi, tôi không có thông tin này trong tài liệu."`
