# 🩺 의료 문서 QA 웹앱 (Streamlit)
# -------------------------------------------------------
# 설치: pip install -U streamlit langchain langchain-core langchain-community \
#        langchain-text-splitters langchain-google-genai chromadb pypdf
import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 모델 이름은 구글이 종종 바꿈/종료함 → 오류 나면 여기만 수정
LLM_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "models/gemini-embedding-001"

st.set_page_config(page_title="의료 AI 챗봇", page_icon="🩺", layout="centered")
st.title("🩺 의료 문서 QA 챗봇")
st.caption("PDF 업로드 → 바로 질문하기 (구글 API 키 필요)")

# 사이드바: API 키 입력
with st.sidebar:
    st.header("🔐 설정")
    api_key = st.text_input("Google AI Studio API 키", type="password")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
        st.success("키가 저장되었습니다.")

# 세션 상태 초기화
for key, default in {"qa_chain": None, "history": [], "pdf_name": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

PROMPT = PromptTemplate.from_template(
    """너는 한국 의료 AI 어시스턴트야. 아래 [컨텍스트]는 신뢰할 수 있는 가이드라인에서 가져온 거야.

[필수 규칙]
1. 컨텍스트에 없는 내용은 "해당 내용은 가이드라인에 없습니다."라고 해.
2. 어려운 의학 용어는 쉬운 말로 풀어서 설명해.
3. 진단/치료 권고 시 반드시 '주치의와 상의하라'는 문구를 붙여.
4. 답변은 항상 한국어로 해.

[컨텍스트]:
{context}

[사용자 질문]:
{input}
"""
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_chain(pdf_bytes: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        docs = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150
    ).split_documents(docs)

    emb = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    # persist_directory 없이 메모리에만 저장 (다른 PDF 내용이 섞이는 것 방지)
    vs = Chroma.from_documents(documents=chunks, embedding=emb)
    retriever = vs.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)

    return (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


# PDF 업로드
pdf_file = st.file_uploader("📄 의료 PDF 업로드", type="pdf", help="예: 진료지침, 논문, 매뉴얼 등")

# 새 PDF가 올라왔을 때만 처리
if pdf_file and pdf_file.name != st.session_state.pdf_name:
    if not os.environ.get("GOOGLE_API_KEY"):
        st.warning("👈 먼저 왼쪽 사이드바에 Google API 키를 입력해 주세요.")
    else:
        with st.spinner("📚 문서 분석 중..."):
            try:
                st.session_state.qa_chain = build_chain(pdf_file.getvalue())
                st.session_state.pdf_name = pdf_file.name
                st.session_state.history = []
                st.rerun()
            except Exception as e:
                st.error(f"문서 처리 중 오류: {e}")

# 챗 인터페이스
if st.session_state.qa_chain:
    for role, msg in st.session_state.history:
        st.chat_message(role).markdown(msg)

    user_q = st.chat_input("질문하기...")
    if user_q:
        st.session_state.history.append(("user", user_q))
        st.chat_message("user").markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("🧠 생각 중..."):
                try:
                    answer = st.session_state.qa_chain.invoke(user_q)
                except Exception as e:
                    answer = f"⚠️ 오류: {str(e)[:500]}"
            st.markdown(answer)
        st.session_state.history.append(("assistant", answer))

    if not st.session_state.history:
        st.info("문서 준비 완료! 아래 입력창에 질문해 주세요.")
else:
    st.info("PDF를 업로드하면 챗봇이 시작돼요. (API 키 먼저 입력!)")