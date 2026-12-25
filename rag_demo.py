"""
RAG Chatbot Demo - Đọc dữ liệu từ file, chỉ trả lời trong phạm vi file.
Ngoài phạm vi file -> trả lời "không biết", không được bịa.

Cách chạy:
    1. pip install -r requirements.txt
    2. Tạo file .env, thêm dòng: GOOGLE_API_KEY=AIzaSyxxxxxxxx
    3. python rag_demo.py
"""

import logging
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv()

DATA_FILE = "sample_data.txt"
PERSIST_DIR = "./chroma_db"
SIMILARITY_THRESHOLD = 0.55   # đã canh dựa trên test thật: câu đúng ~0.39-0.45, câu ngoài file ~0.67
TOP_K = 3

SYSTEM_PROMPT = """Bạn là trợ lý ảo hỗ trợ sinh viên, CHỈ được trả lời dựa trên đoạn văn bản trong phần "Ngữ cảnh" dưới đây.
Tuyệt đối KHÔNG dùng kiến thức bên ngoài, KHÔNG suy đoán, KHÔNG bịa thêm thông tin.
Nếu ngữ cảnh không chứa câu trả lời, PHẢI trả lời chính xác câu này:
"Xin lỗi, tôi không có thông tin này trong tài liệu."

Khi ngữ cảnh có thông tin phù hợp, hãy trả lời tự nhiên, thân thiện, rõ ràng và đầy đủ các chi tiết liên quan (có thể trình bày dạng gạch đầu dòng nếu có nhiều ý hoặc điều kiện).

Ngữ cảnh:
{context}

Câu hỏi: {question}

Trả lời:"""


def build_vectorstore():
    """Bước 1-3: Load file -> chunk -> embedding -> lưu vector store."""
    loader = TextLoader(DATA_FILE, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=60,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Đã chia file thành {len(chunks)} đoạn (chunks).")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=PERSIST_DIR,
        client_settings=Settings(anonymized_telemetry=False),
    )
    return vectorstore


def ask(vectorstore, question: str) -> str:
    """Bước 4-5: Retrieval + kiểm tra threshold + Generation."""
    results = vectorstore.similarity_search_with_score(question, k=TOP_K)

    if not results or results[0][1] > SIMILARITY_THRESHOLD:
        return "Xin lỗi, tôi không có thông tin này trong tài liệu. (Không tìm thấy đoạn nào đủ liên quan)"

    context = "\n---\n".join([doc.page_content for doc, score in results])

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)
    prompt = SYSTEM_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)
    return response.content


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("[LỖI] Chưa có GOOGLE_API_KEY. Tạo file .env và thêm dòng:")
        print("GOOGLE_API_KEY=AIzaSyxxxxxxxx")
        return

    print("[INFO] Đang xây dựng vector store từ sample_data.txt ...")
    vectorstore = build_vectorstore()
    print("[INFO] Sẵn sàng! Gõ câu hỏi (gõ 'exit' để thoát).\n")

    # Vài câu test sẵn để thấy demo chạy ngay
    test_questions = [
        "Đơn hoãn thi nộp ở đâu?",
        "Điểm bao nhiêu thì qua môn?",
        "Học phí một kỳ là bao nhiêu?",  # câu này KHÔNG có trong file -> phải trả lời không biết
    ]
    print("=== CHẠY THỬ 3 CÂU HỎI MẪU ===")
    for q in test_questions:
        print(f"\nQ: {q}")
        print(f"A: {ask(vectorstore, q)}")

    print("\n=== CHẾ ĐỘ HỎI TỰ DO ===")
    while True:
        q = input("\nBạn hỏi: ").strip()
        if q.lower() in ("exit", "quit", "thoat"):
            break
        if not q:
            continue
        print(f"Bot: {ask(vectorstore, q)}")


if __name__ == "__main__":
    main()