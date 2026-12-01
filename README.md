# Resume File Assistant: LLM tool calling

A Cohere chat model gets four file-system tools and decides on its own when to call them.
You can ask things like *"Find resumes mentioning Python experience"*. The model then lists the
folder, searches each file and reports the matches.

| File | Purpose |
| --- | --- |
| `fs_tools.py` | **Part A.** `read_file`, `list_files`, `write_file`, `search_in_file` |
| `llm_file_assistant.py` | **Part B.** Tool schemas, tool-calling loop, terminal chat |
| `assistant_app.py` | Streamlit web UI for the assistant (bring your own API key) |
| `resumes/` | Sample data: 2 PDF, 2 DOCX, 3 TXT (all fictional) |
| `chat_loa.py` | Earlier RAG Q&A app over a single PDF (FAISS + Cohere) |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# only if you also want to run chat_loa.py:
pip install -r requirements-rag.txt
```

You need a Cohere API key. A free trial key is available at <https://dashboard.cohere.com/api-keys>.

## Usage

### Web UI (recommended)

```bash
streamlit run assistant_app.py
```

1. Paste your API key in the sidebar and click **Connect**. The key is checked with Cohere and
   kept only in your browser session. It is never written to disk.
2. Pick an example prompt or type your own.
3. Expand **Used N tool calls** under any answer to see the exact tool name, arguments and
   result the model used.
4. The **Files** tab previews resumes and generated summaries and lets you download them.
   You can upload new resumes from the sidebar.

### Terminal

```bash
python llm_file_assistant.py                        # interactive; prompts for the key (hidden)
python llm_file_assistant.py "Read all resumes in the resumes folder"
```

If `COHERE_API_KEY` is set in the environment, it is used and you are not prompted.

### Example queries

- `Read all resumes in the resumes folder`
- `Find resumes mentioning Python experience`
- `Create a summary file for resume_john_doe.pdf` writes `summaries/resume_john_doe_summary.txt`

## How tool calling works

1. The model receives the user's message plus a JSON schema for each tool (`TOOL_SCHEMAS`).
2. If it needs data, it replies with `tool_calls` (tool name and JSON arguments) instead of text.
3. `run_tool` executes each call with the matching function in `fs_tools.TOOLS` and sends the
   result back as a `tool` message.
4. This repeats until the model answers in plain text. It is capped at 15 rounds.

## Tool reference

| Tool | Returns |
| --- | --- |
| `read_file(filepath)` | `{success, content, metadata{name, path, extension, size_bytes, modified, pages/paragraphs, words, characters}}` |
| `list_files(directory, extension=None)` | `[{name, path, extension, size_bytes, modified}, ...]` (extension works with or without the dot) |
| `write_file(filepath, content)` | `{success, path, bytes_written, overwritten}` and creates parent folders |
| `search_in_file(filepath, keyword)` | `{success, file, keyword, match_count, matches[{line, position, context}]}`, case-insensitive |

Errors never raise. They return `{"success": false, "error": "..."}` so the model can explain the
problem.

**Safety:** every path is resolved inside a sandbox root, which is the current directory or
`FS_TOOLS_ROOT`. A request such as `../../.ssh/id_rsa` or `/etc/passwd` is refused. Writes are
limited to 1 MB.

## Demo video checklist (2–3 min)

1. Start `streamlit run assistant_app.py` and connect a key.
2. Ask *"Read all resumes in the resumes folder"*. Expand the tool calls to show `list_files`
   followed by several `read_file` calls.
3. Ask *"Find resumes mentioning Python experience"* to show `search_in_file` with context.
4. Ask *"Create a summary file for resume_john_doe.pdf"*, then open the **Files** tab to show the
   new summary.
5. Optional: ask it to read `../../etc/passwd` to show the sandbox refusing.
