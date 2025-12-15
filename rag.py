from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
# tempfile is a Python standard library module that safely creates temporary files and folders.
import tempfile
import os

def load_and_chunk(path):
    loader = PyPDFLoader(path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    # split_documents will return a list of all chunks from the documents
    return splitter.split_documents(documents)


def build_vectorStore(uploaded_files):
    file_chunks = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name

        file_chunks.extend(load_and_chunk(tmp_path))
        os.remove(tmp_path)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_documents(file_chunks, embeddings)


def answer_ques(vector_store,question):
    llm = ChatOllama(model="phi3", temperature=0.2)
    retreived_docs = vector_store.similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in retreived_docs)
    prompt = f"""
    Answer the question using ONLY the context below.
    If the answer is not present, say "I don't know".

    Context:
    {context}

    Question:
    {question}
    """
    # llm.invoke() is the method used to ask the LLM to generate a response.
    return llm.invoke(prompt).content

