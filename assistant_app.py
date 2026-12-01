"""Streamlit UI for the LLM resume file assistant.

    streamlit run assistant_app.py

Each user pastes their own Cohere API key in the sidebar. The key lives only in
this browser session's memory (st.session_state): it is never written to disk,
logged, or shown again.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import logging

import streamlit as st
from cohere import ClientV2
from cohere.errors import ForbiddenError, InvalidTokenError, UnauthorizedError

from fs_tools import list_files, read_file
from llm_file_assistant import FileAssistant

RESUME_DIR = "resumes"
SUMMARY_DIR = "summaries"
MODELS = ["command-a-03-2025", "command-r-plus-08-2024", "command-r7b-12-2024"]
EXAMPLES = [
    "Read all resumes in the resumes folder",
    "Find resumes mentioning Python experience",
    "Create a summary file for resume_john_doe.pdf",
    "Who has Kubernetes experience? Compare them.",
]
log = logging.getLogger(__name__)
FILE_ICONS = {".pdf": "📕", ".docx": "📘", ".txt": "📄", ".md": "📝"}

st.set_page_config(page_title="Resume Assistant", page_icon="🗂️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1100px;}
      .hero {padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1.2rem;
             background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%);
             color: white; box-shadow: 0 10px 30px -12px rgba(79,70,229,.55);}
      .hero h1 {color: white; margin: 0; font-size: 1.9rem; font-weight: 700;}
      .hero p {margin: .35rem 0 0; opacity: .9; font-size: 1rem;}
      .card {background: white; border: 1px solid #E2E8F0; border-radius: 14px;
             padding: 1rem 1.1rem; height: 100%;}
      .card .label {color: #64748B; font-size: .8rem; text-transform: uppercase;
                    letter-spacing: .04em;}
      .card .value {font-size: 1.6rem; font-weight: 700; color: #0F172A;}
      .file-row {display: flex; justify-content: space-between; align-items: center;
                 padding: .45rem .6rem; border-radius: 10px; background: white;
                 border: 1px solid #E2E8F0; margin-bottom: .35rem; font-size: .88rem;}
      .file-row {gap: .6rem;}
      .file-row .fname {min-width: 0; overflow-wrap: anywhere; line-height: 1.3;}
      .file-row .meta {color: #64748B; font-size: .75rem; flex-shrink: 0;
                       white-space: nowrap;}
      .keybox {font-size: .8rem; color: #475569;}
      [data-testid="InputInstructions"] {display: none;}
      .tool-name {font-family: ui-monospace, Menlo, monospace; font-weight: 600;
                  color: #4F46E5;}
      div[data-testid="stChatMessage"] {background: white; border: 1px solid #E2E8F0;
                                        border-radius: 14px; padding: .8rem 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
defaults = {
    "api_key": None,
    "assistant": None,
    "chat": [],          # [{"role", "content", "tools": [...]}]
    "tool_calls": 0,
    "pending": None,     # prompt chosen from an example chip
    "saved_uploads": set(),
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


def _size(n: int) -> str:
    return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"


def _files(folder: str) -> list[dict]:
    items = list_files(folder)
    return [f for f in items if f.get("success", True)]


def _connect(key: str, model: str) -> None:
    key = key.strip()
    if not key:
        st.session_state.key_error = "Please paste a key first."
        return
    # Validate with a cheap, free call. (check_api_key() is deprecated in cohere>=5
    # and always raises, so it cannot be used.)
    try:
        ClientV2(api_key=key).models.list(page_size=1)
    except (UnauthorizedError, ForbiddenError, InvalidTokenError):
        # Generic message: never echo the key or the raw provider error back.
        st.session_state.key_error = "That key was rejected by Cohere. Check it and try again."
        return
    except Exception as exc:
        log.warning("Cohere key check failed: %s", type(exc).__name__)  # no key in logs
        st.session_state.key_error = (
            "Couldn't reach Cohere to verify the key. Check your connection and try again."
        )
        return
    st.session_state.api_key = key
    st.session_state.assistant = FileAssistant(key, model=model, verbose=False)
    st.session_state.key_error = None
    st.session_state.key_input = ""  # clear the field so the key is not left in the widget


def _disconnect() -> None:
    st.session_state.api_key = None
    st.session_state.assistant = None


def _pick_example() -> None:
    st.session_state.pending = st.session_state.example_pick
    st.session_state.example_pick = None


def _clear_chat() -> None:
    st.session_state.chat = []
    st.session_state.tool_calls = 0
    if st.session_state.api_key:
        st.session_state.assistant = FileAssistant(
            st.session_state.api_key, model=st.session_state.model, verbose=False
        )


def _safe_upload_name(name: str) -> str:
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "resume"
    return f"{stem}{ext}"


# --------------------------------------------------------------------------- #
# Sidebar: API key, model, resume library
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🔑 Cohere API key")
    if st.session_state.api_key:
        masked = "•" * 8 + st.session_state.api_key[-4:]
        st.success(f"Connected  ·  `{masked}`", icon="✅")
        st.button("Disconnect", on_click=_disconnect, use_container_width=True)
    else:
        with st.form("key_form", border=False):
            st.text_input(
                "API key",
                type="password",
                key="key_input",
                placeholder="Paste your key…",
                label_visibility="collapsed",
            )
            st.form_submit_button(
                "Connect",
                type="primary",
                use_container_width=True,
                on_click=lambda: _connect(st.session_state.key_input, st.session_state.model),
            )
        if st.session_state.get("key_error"):
            st.error(st.session_state.key_error)
        st.markdown(
            '<div class="keybox">No key? Get a free one at '
            '<a href="https://dashboard.cohere.com/api-keys" target="_blank">'
            "dashboard.cohere.com</a>.<br>Your key stays in this browser session only. "
            "It is never saved to disk.</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    model = st.selectbox("Model", MODELS, key="model")
    if st.session_state.assistant and st.session_state.assistant.model != model:
        st.session_state.assistant.model = model

    st.divider()
    st.markdown("### 📁 Resume library")
    resumes = _files(RESUME_DIR)
    if not resumes:
        st.caption("No resumes yet. Upload some below.")
    for f in resumes:
        icon = FILE_ICONS.get(f["extension"], "📄")
        st.markdown(
            f'<div class="file-row"><span class="fname">{icon} {html.escape(f["name"])}</span>'
            f'<span class="meta">{_size(f["size_bytes"])}</span></div>',
            unsafe_allow_html=True,
        )

    uploads = st.file_uploader(
        "Add resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    for up in uploads or []:
        sig = (up.name, up.size)
        if sig in st.session_state.saved_uploads:
            continue
        dest = Path(RESUME_DIR) / _safe_upload_name(up.name)
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(up.getvalue())
        st.session_state.saved_uploads.add(sig)
        st.toast(f"Added {dest.name}", icon="📥")
        st.rerun()

    st.divider()
    st.button("🧹 Clear conversation", on_click=_clear_chat, use_container_width=True)


# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.markdown(
    '<div class="hero"><h1>🗂️ Resume Assistant</h1>'
    "<p>Ask in plain English. The AI decides which file tools to call: list, read, "
    "search and write. You can watch every step.</p></div>",
    unsafe_allow_html=True,
)

summaries = _files(SUMMARY_DIR) if Path(SUMMARY_DIR).exists() else []
c1, c2, c3 = st.columns(3)
for col, label, value in [
    (c1, "Resumes", len(resumes)),
    (c2, "Summaries written", len(summaries)),
    (c3, "Tool calls this session", st.session_state.tool_calls),
]:
    col.markdown(
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )
st.write("")

chat_tab, files_tab = st.tabs(["💬 Chat", "📂 Files"])


def _render_tools(tools: list[dict]) -> None:
    n = sum(1 for t in tools if t["kind"] == "tool")
    if not n:
        return
    with st.expander(f"🛠️ Used {n} tool call{'s' if n != 1 else ''}"):
        for t in tools:
            if t["kind"] == "plan":
                st.caption(f"🧭 {t['text']}")
                continue
            ok = not (isinstance(t["result"], dict) and t["result"].get("success") is False)
            st.markdown(
                f'{"✅" if ok else "⚠️"} <span class="tool-name">{html.escape(t["name"])}</span>',
                unsafe_allow_html=True,
            )
            try:
                st.json(json.loads(t["arguments"] or "{}"), expanded=False)
            except json.JSONDecodeError:
                st.code(t["arguments"])
            shown = t["result"]
            if isinstance(shown, dict) and len(shown.get("content", "")) > 800:
                shown = {**shown, "content": shown["content"][:800] + " …(truncated)"}
            st.json(shown, expanded=False)


with chat_tab:
    connected = st.session_state.assistant is not None

    if not connected:
        st.info("👈 Paste your Cohere API key in the sidebar to start chatting.", icon="🔑")

    if not st.session_state.chat:
        st.markdown("**Try one of these:**")
        st.pills(
            "Examples",
            EXAMPLES,
            key="example_pick",
            on_change=_pick_example,
            label_visibility="collapsed",
            disabled=not connected,
        )

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            _render_tools(msg.get("tools", []))

    typed = st.chat_input(
        "Ask about your resumes…" if connected else "Connect an API key to start",
        disabled=not connected,
    )
    prompt = typed or st.session_state.pending
    st.session_state.pending = None

    if prompt and connected:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            tools: list[dict] = []
            with st.status("Thinking…", expanded=True) as status:
                def on_event(kind, payload):
                    if kind == "plan":
                        tools.append({"kind": "plan", "text": payload})
                        st.caption(f"🧭 {payload}")
                    else:
                        tools.append({"kind": "tool", **payload})
                        st.session_state.tool_calls += 1
                        st.markdown(
                            f'Calling <span class="tool-name">{html.escape(payload["name"])}</span>',
                            unsafe_allow_html=True,
                        )

                try:
                    answer = st.session_state.assistant.ask(prompt, on_event=on_event)
                    n = sum(1 for t in tools if t["kind"] == "tool")
                    status.update(
                        label=f"Done · {n} tool call{'s' if n != 1 else ''}",
                        state="complete",
                        expanded=False,
                    )
                except Exception as exc:
                    answer = (
                        "Sorry, the request to Cohere failed "
                        f"({type(exc).__name__}). Check your key, model, or connection."
                    )
                    status.update(label="Request failed", state="error", expanded=False)

            st.markdown(answer)
            _render_tools(tools)

        st.session_state.chat.append({"role": "assistant", "content": answer, "tools": tools})
        st.rerun()


with files_tab:
    left, right = st.columns(2)
    for col, title, folder, items in [
        (left, "Resumes", RESUME_DIR, resumes),
        (right, "Generated summaries", SUMMARY_DIR, summaries),
    ]:
        with col:
            st.markdown(f"#### {title}")
            if not items:
                st.caption("Nothing here yet.")
            for f in items:
                icon = FILE_ICONS.get(f["extension"], "📄")
                with st.expander(f"{icon} {f['name']} · {_size(f['size_bytes'])}"):
                    st.caption(f"Modified {f['modified'].replace('T', ' ')}")
                    data = read_file(f["path"])
                    if data["success"]:
                        st.text(data["content"][:3000])
                    else:
                        st.warning(data["error"])
                    st.download_button(
                        "Download",
                        Path(f["path"]).read_bytes(),
                        file_name=f["name"],
                        key=f"dl-{f['path']}",
                        use_container_width=True,
                    )
