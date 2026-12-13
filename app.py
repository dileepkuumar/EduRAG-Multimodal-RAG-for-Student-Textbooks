"""
EduRAG Streamlit interface (student-facing). Talks to the FastAPI backend.

Layout follows the reference Gemini chat app.py: sidebar for settings and
books, chat in the main area with streaming-style message bubbles.

Run (after starting the backend):  uv run streamlit run app.py
"""

from __future__ import annotations

import io
import time

import pandas as pd
import requests
import streamlit as st

from config import get_settings

BACKEND = get_settings().backend_url.rstrip("/")

# -------------------------------------------------------
# Page Configuration + CSS (same style as the reference app)
# -------------------------------------------------------

st.set_page_config(page_title="EduRAG", page_icon="📚", layout="wide")
st.markdown(
    """
<style>
.block-container{ max-width:1000px; padding-top:1rem; }
footer{ visibility:hidden; }
.cite{ font-size:0.85rem; color:#555; margin:0.1rem 0; }
.badge{ padding:2px 8px; border-radius:10px; font-size:0.75rem; color:white; }
</style>
""",
    unsafe_allow_html=True,
)

STATUS_COLOURS = {"ready": "#2e7d32", "processing": "#1565c0", "queued": "#6d4c41", "failed": "#c62828"}


# -------------------------------------------------------
# Backend helpers
# -------------------------------------------------------

def api(method: str, path: str, **kwargs):
    """Call the backend; return (json, error_message)."""
    try:
        resp = requests.request(method, f"{BACKEND}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
    except requests.ConnectionError:
        return None, f"Cannot reach the backend at {BACKEND}. Start it with: uv run uvicorn main:app --port 8000"
    except requests.Timeout:
        return None, "The backend took too long to respond."
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, f"{detail}"
    return resp.json(), None


@st.cache_data(show_spinner=False, max_entries=200)
def fetch_artifact(url: str) -> bytes | None:
    try:
        resp = requests.get(f"{BACKEND}{url}", timeout=30)
        return resp.content if resp.ok else None
    except requests.RequestException:
        return None


def wait_for_processing(book_id: str) -> None:
    """Poll the backend and show a live progress bar until the book is ready or failed."""
    bar = st.progress(0.0, text="Starting…")
    while True:
        book, err = api("GET", f"/books/{book_id}")
        if err:
            st.error(err)
            return
        bar.progress(min(float(book["progress"]), 1.0), text=f"{book['stage']}: {book['message']}")
        if book["status"] == "ready":
            st.success(book["message"])
            return
        if book["status"] == "failed":
            st.error(book["message"])
            return
        time.sleep(1.5)


# -------------------------------------------------------
# Session State
# -------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []      # {"role", "content", "result"?}

health, health_err = api("GET", "/health", timeout=5)
books, books_err = api("GET", "/books") if not health_err else ([], health_err)
books = books or []

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

with st.sidebar:
    st.title("📚 EduRAG")
    st.caption("Ask questions about your textbooks: text, figures, tables and scanned pages.")

    if health_err:
        st.error(health_err)
    elif not health["credentials_configured"]:
        st.warning("Gemini credentials not found. Copy .env.example to .env and set "
                   "GOOGLE_API_KEY (or Vertex AI settings), then restart the backend.")

    # ---------------- Upload ----------------
    with st.expander("➕ Upload a textbook (PDF)", expanded=not books):
        with st.form("upload", clear_on_submit=True):
            pdf = st.file_uploader("PDF file", type=["pdf"])
            title = st.text_input("Title (optional)", placeholder="NCERT Science Class 10, Ch. 5")
            col1, col2 = st.columns(2)
            subject = col1.text_input("Subject", placeholder="Science")
            grade = col2.text_input("Class", placeholder="10")
            submitted = st.form_submit_button("Upload and process", width="stretch")
        if submitted and pdf is not None and not health_err:
            result, err = api(
                "POST", "/books", timeout=300,
                files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
                data={"title": title, "subject": subject, "grade": grade},
            )
            if err:
                st.error(err)
            else:
                st.info(result["message"])
                if result["book"]["status"] != "ready":
                    wait_for_processing(result["book"]["book_id"])
                time.sleep(0.5)
                st.rerun()
        elif submitted:
            st.warning("Choose a PDF file first.")

    # ---------------- Book list ----------------
    st.subheader("Your books")
    if not books and not health_err:
        st.caption("No books yet. Upload a PDF to begin.")
    for book in books:
        colour = STATUS_COLOURS.get(book["status"], "#555")
        with st.expander(f"{book['title']}"):
            st.markdown(f"<span class='badge' style='background:{colour}'>{book['status']}</span> "
                        f"{book['page_count']} pages · {book['filename']}", unsafe_allow_html=True)
            st.caption(book["message"])
            if book["counts"]:
                c = book["counts"]
                st.caption(f"{c.get('text_chunks', 0)} text chunks · {c.get('figures', 0)} figures · "
                           f"{c.get('tables', 0)} tables · {c.get('ocr_pages', 0)} OCR pages")
            if book["unreadable_pages"]:
                st.warning(f"Unreadable pages: {', '.join(map(str, book['unreadable_pages']))}")
            if book["warnings"]:
                with st.popover(f"{len(book['warnings'])} warnings"):
                    for w in book["warnings"]:
                        st.write("•", w)
            b1, b2 = st.columns(2)
            if b1.button("Re-process", key=f"re_{book['book_id']}", width="stretch",
                         disabled=book["status"] in ("processing", "queued")):
                _, err = api("POST", f"/books/{book['book_id']}/reindex")
                if err:
                    st.error(err)
                else:
                    wait_for_processing(book["book_id"])
                    st.rerun()
            if b2.button("Delete", key=f"del_{book['book_id']}", width="stretch",
                         disabled=book["status"] == "processing"):
                _, err = api("DELETE", f"/books/{book['book_id']}")
                if err:
                    st.error(err)
                else:
                    st.rerun()

    # ---------------- Chat settings ----------------
    st.subheader("Ask")
    ready = {b["book_id"]: b["title"] for b in books if b["status"] == "ready"}
    selected = st.multiselect("Search in", options=list(ready), format_func=lambda i: ready[i],
                              default=list(ready)[:1])
    language = st.selectbox("Answer language", ["English", "Hindi", "Telugu"])
    simple = st.toggle("Explain simply", value=False)
    if st.button("🧹 New chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# -------------------------------------------------------
# Header
# -------------------------------------------------------

st.title("💬 EduRAG Textbook Assistant")
st.caption("Answers come only from the selected textbook(s), with page citations. "
           + (health["disclosure"] if health else ""))


def render_result(result: dict) -> None:
    """Citations, computed table facts and the original figures/tables."""
    if result.get("computed"):
        for fact in result["computed"]:
            st.info(f"🧮 {fact['detail']}")
    citations = result.get("citations", [])
    if citations:
        with st.expander(f"📖 Sources ({len(citations)})", expanded=False):
            for c in citations:
                page = f"PDF page {c['page_number']}"
                if c.get("page_end"):
                    page = f"PDF pages {c['page_number']}-{c['page_end']}"
                if c.get("printed_page_label"):
                    page += f" (printed page {c['printed_page_label']})"
                where = " · ".join(x for x in (c.get("chapter"), c.get("section")) if x)
                st.markdown(f"<p class='cite'><b>[{c['source_id']}]</b> {c['book_title']} · "
                            f"{where + ' · ' if where else ''}{page} · {c['content_type']}</p>",
                            unsafe_allow_html=True)
    for v in result.get("visuals", []):
        kind = {"page": "Scanned page", "table": "Table", "image": "Figure"}[v["content_type"]]
        label = f"{v['source_id']} · {v.get('caption') or kind} · PDF page {v['page_number']}"
        icon = "📊" if v["content_type"] == "table" else "🖼️"
        with st.expander(f"{icon} {label}", expanded=v["content_type"] != "table"):
            if v["content_type"] == "table" and v.get("table_url"):
                raw = fetch_artifact(v["table_url"])
                if raw:
                    st.dataframe(pd.read_csv(io.BytesIO(raw)), width="stretch")
            elif v.get("artifact_url"):
                img = fetch_artifact(v["artifact_url"])
                if img:
                    st.image(img, width=620)
                else:
                    st.caption("Image could not be loaded.")
    if result.get("invalid_citations"):
        st.caption(f"Removed {len(result['invalid_citations'])} citation(s) that did not match any source.")


# -------------------------------------------------------
# Show Previous Messages
# -------------------------------------------------------

if not books and not health_err:
    st.info("Upload a textbook PDF from the sidebar to get started.")
elif not ready and not health_err:
    st.info("Your books are still processing or failed. Check their status in the sidebar.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("result"):
            render_result(message["result"])

# -------------------------------------------------------
# Chat Input
# -------------------------------------------------------

prompt = st.chat_input("Ask about your textbook…", disabled=not selected)
if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the textbook and preparing an answer…"):
            result, err = api("POST", "/chat", timeout=180, json={
                "question": prompt, "book_ids": selected, "history": history[-8:],
                "language": language, "simple": simple,
            })
        if err:
            st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {err}"})
        else:
            st.markdown(result["answer"])
            render_result(result)
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "result": result})
