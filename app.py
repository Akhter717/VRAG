import faulthandler
import os

import faiss
import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

faulthandler.enable()  # prints the crash location in the Streamlit logs

# ---- Settings (change the model name here if Groq retires it) ----
LLM_MODEL = "openai/gpt-oss-20b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE, OVERLAP, TOP_K = 500, 50, 4

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄")
st.title("📄 Chat with your PDF")


# ---- Helpers ----
@st.cache_resource
def get_embedder():
    return TextEmbedding(model_name=EMBED_MODEL)


def embed(texts):
    print(f"[debug] embedding {len(texts)} texts", flush=True)
    vecs = np.array(list(get_embedder().embed(texts, batch_size=16)), dtype="float32")
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # cosine via inner product
    print(f"[debug] embeddings done, shape={vecs.shape}", flush=True)
    return np.ascontiguousarray(vecs, dtype="float32")


def split_pdf(file):
    chunks = []
    for page_no, page in enumerate(PdfReader(file).pages, start=1):
        text = (page.extract_text() or "").strip()
        start = 0
        while start < len(text):
            piece = text[start : start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"text": piece, "page": page_no})
            start += CHUNK_SIZE - OVERLAP
    return chunks


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def ask_llm(question, hits):
    context = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    messages = [
        {
            "role": "system",
            "content": (
                "Answer ONLY using the context provided. "
                "If the answer is not in the context, reply exactly: "
                "\"I don't know based on the PDF.\""
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    client = Groq(api_key=get_api_key())
    resp = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0
    )
    return resp.choices[0].message.content


# ---- Sidebar: upload + indexing ----
uploaded = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    file_key = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.get("file_key") != file_key:
        with st.spinner("Reading and indexing PDF..."):
            chunks = split_pdf(uploaded)
            if not chunks:
                st.sidebar.error("No readable text found (scanned PDF?).")
                st.stop()
            vecs = embed([c["text"] for c in chunks])
            print("[debug] building FAISS index", flush=True)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            print("[debug] index ready", flush=True)
        st.session_state.update(
            file_key=file_key, chunks=chunks, index=index, messages=[]
        )

    chunks = st.session_state["chunks"]
    st.sidebar.success(f"PDF split into {len(chunks)} chunks")
    with st.sidebar.expander("Preview first 3 chunks"):
        for c in chunks[:3]:
            st.caption(f"Page {c['page']}")
            st.write(c["text"])
else:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()

if not get_api_key():
    st.error("Missing GROQ_API_KEY. Add it in Streamlit secrets or as an env variable.")
    st.stop()


# ---- Chat ----
def show_sources(hits):
    with st.expander("Sources"):
        for h in hits:
            st.caption(f"Page {h['page']}")
            st.write(h["text"])


for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input("Ask a question about your PDF"):
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                k = min(TOP_K, len(chunks))
                _, ids = st.session_state["index"].search(embed([question]), k)
                hits = [chunks[i] for i in ids[0]]
                answer = ask_llm(question, hits)
            st.write(answer)
            show_sources(hits)
            st.session_state["messages"].append(
                {"role": "assistant", "content": answer, "sources": hits}
            )
        except Exception as e:
            st.error(f"Error: {e}")
