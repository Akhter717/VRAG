import html
import os

import faiss
import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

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
    vecs = np.array(list(get_embedder().embed(texts, batch_size=16)), dtype="float32")
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # cosine via inner product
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
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
        st.session_state.update(
            file_key=file_key, chunks=chunks, index=index, messages=[]
        )

    chunks = st.session_state["chunks"]
    st.success(f"PDF split into {len(chunks)} chunks")
    with st.expander("Preview first 10 chunks"):
        for n, c in enumerate(chunks[:10], start=1):
            st.caption(f"Chunk {n} | Page {c['page']}")
            st.write(c["text"])
else:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()

if not get_api_key():
    st.error("Missing GROQ_API_KEY. Add it in Streamlit secrets or as an env variable.")
    st.stop()


# ---- Chat ----
st.markdown(
    """<style>
.row{display:flex;margin:10px 0}
.row.human{justify-content:flex-start}
.row.ai{justify-content:flex-end}
.bubble{max-width:88%;padding:10px 14px;border-radius:16px;line-height:1.55;font-size:15px;word-wrap:break-word}
.human .bubble{background:rgba(59,130,246,.20);border-bottom-left-radius:4px}
.ai .bubble{background:rgba(34,197,94,.18);border-bottom-right-radius:4px}
.who{font-size:11px;font-weight:600;opacity:.65;margin-bottom:3px}
.bubble details{margin-top:8px;font-size:13px}
.bubble summary{cursor:pointer;opacity:.8}
.src{margin-top:6px;padding:6px 8px;border-radius:8px;background:rgba(128,128,128,.15);font-size:12px}
</style>""",
    unsafe_allow_html=True,
)


def safe(text):
    return html.escape(text).replace("\n", "<br>")


def bubble(role, text, sources=None):
    who = "You" if role == "human" else "AI"
    src_html = ""
    if sources:
        items = "".join(
            f"<div class='src'><b>Page {h['page']}</b><br>{safe(h['text'])}</div>"
            for h in sources
        )
        src_html = f"<details><summary>Sources ({len(sources)})</summary>{items}</details>"
    st.markdown(
        f"<div class='row {role}'><div class='bubble'><div class='who'>{who}</div>"
        f"{safe(text)}{src_html}</div></div>",
        unsafe_allow_html=True,
    )


history = st.container()  # answers show here, above the question box
st.markdown("#### Ask a question")
with st.container():  # inside a container the chat box stays in the page, not pinned to the bottom
    question = st.chat_input("Ask a question about your PDF")

if st.button("🗑️ Clear chat"):
    st.session_state["messages"] = []

if question:
    try:
        with st.spinner("Thinking..."):
            k = min(TOP_K, len(chunks))
            _, ids = st.session_state["index"].search(embed([question]), k)
            hits = [chunks[i] for i in ids[0]]
            answer = ask_llm(question, hits)
        st.session_state["messages"] += [
            {"role": "human", "content": question},
            {"role": "ai", "content": answer, "sources": hits},
        ]
    except Exception as e:
        st.error(f"Error: {e}")

# Oldest first, newest just above the question box
msgs = st.session_state["messages"]
with history:
    for i in range(0, len(msgs) - 1, 2):
        bubble("human", msgs[i]["content"])
        bubble("ai", msgs[i + 1]["content"], msgs[i + 1].get("sources"))
