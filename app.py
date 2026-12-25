"""
Giao diện web cho RAG Chatbot Demo (dùng Streamlit).
Tái sử dụng logic từ rag_demo.py, chỉ thêm lớp giao diện.

Cách chạy:
    python -m streamlit run app.py
"""

import streamlit as st
from rag_demo import build_vectorstore, ask, DATA_FILE, SIMILARITY_THRESHOLD

st.set_page_config(
    page_title="Trợ lý Sinh viên - RAG Chatbot",
    page_icon="🎓",
    layout="wide",
)

# ----- CSS tùy chỉnh nhẹ cho giao diện gọn và hiện đại -----
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8f5e9 100%);
        border: 1px solid #d9e2ec;
        border-radius: 14px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #102a43;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #486581;
        margin: 0;
    }
    .topic-tag {
        display: inline-block;
        background-color: #eef2f6;
        color: #334e68;
        border-radius: 999px;
        padding: 0.22rem 0.65rem;
        font-size: 0.8rem;
        margin: 0.18rem 0.15rem;
        border: 1px solid #d9e2ec;
    }
    .welcome-card {
        background-color: #f8fafc;
        border: 1px dashed #cbd5e1;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        color: #334155;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SUGGESTED_QUESTIONS = [
    "Nhà xe sinh viên ở đâu và giá vé thế nào?",
    "Học phí nộp ở đâu và hạn đóng khi nào?",
    "Điều kiện để nhận học bổng khuyến khích?",
    "Đơn hoãn thi nộp ở đâu?",
    "Điểm bao nhiêu thì qua môn?",
    "Thư viện mở cửa lúc mấy giờ?",
    "Điều kiện xét tốt nghiệp gồm những gì?",
]

TOPICS = [
    "Hoãn thi & Bảo lưu",
    "Hoãn NVQS",
    "Điểm qua môn",
    "Cấp lại thẻ SV",
    "Học phí & Gia hạn",
    "Nhà xe sinh viên",
    "Thư viện & Tự học",
    "Học bổng",
    "Đăng ký tín chỉ",
    "Ký túc xá",
    "Wifi & Tài khoản IT",
    "Xét tốt nghiệp",
]


@st.cache_resource(show_spinner=False)
def get_vectorstore():
    """Chỉ build vector store 1 lần, cache lại cho các lần chat sau."""
    return build_vectorstore()


# ----- Khởi tạo state -----
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ----- Sidebar bên trái: Trợ lý & Câu hỏi gợi ý -----
with st.sidebar:
    st.markdown("## 🎓 Sổ tay Sinh viên")
    st.caption(
        "Hỏi đáp nhanh các quy định, thủ tục và tiện ích trong trường. "
        "Bot chỉ trả lời dựa trên tài liệu nội bộ."
    )

    st.markdown("---")
    st.markdown("### 💡 Câu hỏi gợi ý")
    st.caption("Bấm vào câu hỏi bên dưới để thử ngay:")
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if st.button(q, key=f"suggest_{idx}", use_container_width=True):
            st.session_state.pending_question = q

    st.markdown("---")
    st.markdown("### 📚 Chủ đề hỗ trợ")
    tags_html = "".join(f'<span class="topic-tag">{t}</span>' for t in TOPICS)
    st.markdown(tags_html, unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Đã hỏi", len([m for m in st.session_state.messages if m["role"] == "user"]))
    with col2:
        if st.button("🗑️ Xóa chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

    with st.expander("⚙️ Cấu hình kỹ thuật"):
        st.write(f"**Nguồn dữ liệu:** `{DATA_FILE}`")
        st.write(f"**Ngưỡng similarity:** `{SIMILARITY_THRESHOLD}`")
        st.write("**Cơ chế:** Chỉ trả lời từ ngữ cảnh tìm được, ngoài phạm vi sẽ từ chối.")


# ----- Tiêu đề chính -----
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🎓 Trợ lý Hỏi đáp Quy định Sinh viên</div>
        <p class="hero-sub">
            Tra cứu nhanh học vụ, học phí, nhà xe, thư viện, ký túc xá, học bổng — chính xác theo tài liệu, không tự bịa.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----- Load vector store -----
if "vectorstore" not in st.session_state:
    with st.spinner("Đang nạp dữ liệu quy định (chunking + embedding)..."):
        try:
            st.session_state.vectorstore = get_vectorstore()
        except Exception as e:
            st.error(
                "Không khởi tạo được vector store. "
                "Kiểm tra lại GOOGLE_API_KEY trong file .env.\n\n"
                f"Chi tiết lỗi: {e}"
            )
            st.stop()

# ----- Màn hình chào khi chưa có tin nhắn -----
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            <strong>Xin chào! 👋</strong><br>
            Bạn có thể nhập câu hỏi vào ô bên dưới hoặc chọn nhanh một <strong>Câu hỏi gợi ý</strong> ở cột bên trái
            (ví dụ: <em>nhà xe ở đâu</em>, <em>nộp học phí ở đâu</em>, <em>điều kiện học bổng</em>...).<br><br>
            Nếu câu hỏi nằm ngoài tài liệu nội bộ, trợ lý sẽ báo không có thông tin thay vì trả lời bừa.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----- Hiện lại lịch sử chat cũ -----
for msg in st.session_state.messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ----- Nhận câu hỏi từ ô chat hoặc nút gợi ý -----
user_input = st.chat_input("Nhập câu hỏi của bạn (VD: Nhà xe mở cửa đến mấy giờ?)...")
question = user_input or st.session_state.pending_question
st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Đang tra cứu tài liệu..."):
            try:
                answer = ask(st.session_state.vectorstore, question)
            except Exception as e:
                answer = f"⚠️ Có lỗi khi gọi API: {e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
