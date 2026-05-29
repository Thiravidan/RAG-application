"""Streamlit frontend for the RAG API."""
from __future__ import annotations

import json
import os
from typing import Iterator

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG App", page_icon="📚", layout="wide")
st.title("📚 RAG Assistant")
st.caption(f"API: `{API_BASE}`")


# ---------- session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list[{"role","content","sources"}]
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None


# ====================================================================
# Sidebar — upload / ingest / settings
# ====================================================================
with st.sidebar:
    st.header("📥 Documents")

    uploaded = st.file_uploader(
        "Upload a document (PDF / TXT / DOCX / MD)",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=False,
    )
    if uploaded is not None and st.button("Upload & index", use_container_width=True):
        with st.spinner("Uploading & indexing..."):
            try:
                r = requests.post(
                    f"{API_BASE}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=600,
                )
                if r.ok:
                    data = r.json()
                    st.success(
                        f"Indexed `{data['filename']}` ({data['num_chunks']} chunks)."
                    )
                else:
                    st.error(f"Upload failed: {r.status_code} {r.text}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Upload error: {e}")

    st.divider()
    if st.button("Re-ingest data/raw", use_container_width=True):
        with st.spinner("Re-ingesting..."):
            try:
                r = requests.post(
                    f"{API_BASE}/ingest", json={"reset": False}, timeout=1800
                )
                if r.ok:
                    st.success(r.json())
                else:
                    st.error(f"Ingest failed: {r.status_code} {r.text}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Ingest error: {e}")

    if st.button("⚠️ Reset vector store", use_container_width=True):
        with st.spinner("Resetting..."):
            try:
                r = requests.post(
                    f"{API_BASE}/ingest", json={"reset": True}, timeout=1800
                )
                st.warning(r.json() if r.ok else r.text)
            except Exception as e:  # noqa: BLE001
                st.error(f"Reset error: {e}")

    st.divider()
    st.subheader("⚙️ Query settings")
    top_k = st.slider("Top-K", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.1)
    streaming = st.toggle("Stream response", value=True)

    st.divider()
    if st.button("🩺 Health check", use_container_width=True):
        try:
            r = requests.get(f"{API_BASE}/health", timeout=10)
            st.json(r.json())
        except Exception as e:  # noqa: BLE001
            st.error(f"Health error: {e}")

    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_id = None
        st.rerun()


# ====================================================================
# Chat history
# ====================================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**[{i}] {src['source']}** · chunk {src['chunk_index']} · "
                        f"dist={src.get('distance')}"
                    )
                    st.caption(src["snippet"])


# ====================================================================
# Streaming helper
# ====================================================================
def _stream_query(payload: dict) -> Iterator[str | dict]:
    """Yields text chunks, then a final dict {sources, conversation_id}."""
    with requests.post(
        f"{API_BASE}/query", json=payload, stream=True, timeout=600
    ) as r:
        r.raise_for_status()
        buffer = ""
        for raw in r.iter_content(chunk_size=None, decode_unicode=True):
            if not raw:
                continue
            buffer += raw
            # The very last line is a JSON envelope starting with `{"__final__":`.
            # Stream everything up to (but not including) that marker.
            marker = '{"__final__"'
            idx = buffer.find(marker)
            if idx == -1:
                yield raw
            else:
                head, tail = buffer[:idx], buffer[idx:]
                if head:
                    yield head
                try:
                    yield json.loads(tail.strip().splitlines()[-1])
                except Exception:  # noqa: BLE001
                    pass
                buffer = ""
                return


# ====================================================================
# Chat input
# ====================================================================
prompt = st.chat_input("Ask a question about your documents...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "question": prompt,
        "top_k": top_k,
        "temperature": temperature,
        "conversation_id": st.session_state.conversation_id,
        "stream": bool(streaming),
    }

    with st.chat_message("assistant"):
        placeholder = st.empty()
        sources_box = st.empty()
        try:
            if streaming:
                acc = ""
                final_meta: dict = {}
                for piece in _stream_query(payload):
                    if isinstance(piece, dict):
                        final_meta = piece
                    else:
                        acc += piece
                        placeholder.markdown(acc + "▌")
                placeholder.markdown(acc or "_(no response)_")
                sources = final_meta.get("sources", [])
                if final_meta.get("conversation_id"):
                    st.session_state.conversation_id = final_meta["conversation_id"]
                st.session_state.messages.append(
                    {"role": "assistant", "content": acc, "sources": sources}
                )
                if sources:
                    with sources_box.expander(f"📎 Sources ({len(sources)})"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(
                                f"**[{i}] {src['source']}** · chunk {src['chunk_index']}"
                            )
                            st.caption(src["snippet"])
            else:
                r = requests.post(f"{API_BASE}/query", json=payload, timeout=600)
                r.raise_for_status()
                data = r.json()
                placeholder.markdown(data["answer"])
                st.session_state.conversation_id = data["conversation_id"]
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": data["sources"],
                    }
                )
                if data["sources"]:
                    with sources_box.expander(f"📎 Sources ({len(data['sources'])})"):
                        for i, src in enumerate(data["sources"], 1):
                            st.markdown(
                                f"**[{i}] {src['source']}** · chunk {src['chunk_index']}"
                            )
                            st.caption(src["snippet"])
        except Exception as e:  # noqa: BLE001
            placeholder.error(f"Query failed: {e}")
