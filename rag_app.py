import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="Multi-PDF RAG", layout="wide")
st.title("Multi-PDF RAG with Sources")

with st.sidebar:
    st.header("Chunking Settings")
    chunk_size = st.slider("Chunk size", 300, 2500, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 150, step=50)
    rebuild = st.button("Rebuild index with new settings")

# 1. Read API key from environment variable (never hardcoded)
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set in this Command Prompt session.")
    st.stop()

# 2. Accept multiple PDFs in one upload
files = st.file_uploader(
    "Upload PDFs",
    type="pdf",
    accept_multiple_files=True,
)

# 3. Clear the existing FAISS store when rebuilding
if rebuild and "store" in st.session_state:
    for key in (
        "store",
        "chunk_count",
        "uploaded_names",
        "used_chunk_size",
        "used_chunk_overlap",
    ):
        st.session_state.pop(key, None)

# 4. Build ONE FAISS index in st.session_state across all uploaded files
if files and "store" not in st.session_state:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = []
    skipped_files = []

    with st.spinner("Indexing PDFs..."):
        for f in files:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.getvalue())
                    tmp_path = tmp.name

                loader = PyPDFLoader(tmp_path)
                pages = loader.load()

                # Carry original file name + page metadata into the splitter
                for page in pages:
                    page.metadata["source"] = f.name

                file_chunks = splitter.split_documents(pages)
                chunks.extend(file_chunks)
            except Exception as exc:
                skipped_files.append((f.name, str(exc)))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

        for bad_name, reason in skipped_files:
            st.warning(f"Skipped {bad_name}: {reason}")

        if not chunks:
            st.warning("No extractable text found in the uploaded PDFs.")
            st.stop()

        embeddings = OpenAIEmbeddings()
        st.session_state.store = FAISS.from_documents(chunks, embeddings)
        st.session_state.chunk_count = len(chunks)
        st.session_state.uploaded_names = [f.name for f in files]
        st.session_state.used_chunk_size = chunk_size
        st.session_state.used_chunk_overlap = chunk_overlap

if "store" in st.session_state:
    names = ", ".join(st.session_state.get("uploaded_names", []))
    count = st.session_state.get("chunk_count", 0)
    used_size = st.session_state.get("used_chunk_size")
    used_overlap = st.session_state.get("used_chunk_overlap")
    st.caption(f"Uploaded: {names}")
    st.caption(f"Index built with chunk_size={used_size}, overlap={used_overlap}")
    st.success(f"Indexed {count} chunks")
    from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

if "store" in st.session_state:
    st.divider()
    question = st.text_input("Ask a question across your uploaded PDFs")

    if question:
        retriever = st.session_state.store.as_retriever(search_kwargs={"k": 5})
        docs = retriever.invoke(question)

        context = "\n\n".join(
            f"[{d.metadata.get('source', 'unknown')} | page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
            for d in docs
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer ONLY from the provided context. Cite file names and page numbers. "
                "If two documents disagree, state both positions instead of picking one. "
                "If the answer is not in the context, say you don't know.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ])

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        with st.spinner("Searching and synthesizing answer..."):
            answer = (prompt | llm).invoke({"context": context, "question": question}).content

        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### Sources")
        seen = set()
        for d in docs:
            source = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", 0) + 1  # PyPDFLoader is 0-indexed
            key = (source, page)
            if key not in seen:
                seen.add(key)
                st.caption(f"{source} — page {page}")
                