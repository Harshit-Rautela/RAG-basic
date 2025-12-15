import streamlit as st
from rag import build_vectorStore, answer_ques

st.set_page_config(page_title="PDF Chatbot", layout="wide")

st.title("📄 PDF Chatbot using RAG (Local LLM)")
st.write("Upload PDFs and ask questions. Answers are generated using a local LLM.")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)
if uploaded_files:
    if "vectorstore" not in st.session_state:
        with st.spinner("Processing PDFs..."):
            st.session_state.vectorstore = build_vectorStore(uploaded_files)
        st.success("PDFs processed successfully!")


# Question input
if "vectorstore" in st.session_state:
    question = st.text_input("Ask a question about the PDFs:")

    if question:
        with st.spinner("Thinking..."):
            answer = answer_ques(st.session_state.vectorstore, question)
        st.markdown("### 🤖 Answer")
        st.write(answer)
