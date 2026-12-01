"""LLM file assistant: lets a Cohere chat model call the tools in fs_tools.py.

How tool calling works here
---------------------------
1. We send the user's message plus a JSON-schema description of each tool.
2. The model either answers directly, or replies with one or more ``tool_calls``
   (tool name + JSON arguments).
3. We run each requested tool locally, send the results back as ``tool``
   messages, and ask the model again.
4. Steps 2-3 repeat until the model gives a final text answer
   (or we hit ``MAX_TOOL_ROUNDS``, a guard against runaway loops).

Usage
-----
    streamlit run assistant_app.py                     # web UI (paste your key in the sidebar)
    python llm_file_assistant.py                       # terminal chat (asks for the key)
    python llm_file_assistant.py "Read all resumes in the resumes folder"

    The key is read from COHERE_API_KEY if set, otherwise prompted for. Never hard-code it.
"""

from __future__ import annotations

import json
import os
import sys

from cohere import ClientV2

from fs_tools import TOOLS

MODEL = os.environ.get("COHERE_MODEL", "command-a-03-2025")
MAX_TOOL_ROUNDS = 15

SYSTEM_PROMPT = """You are a helpful HR assistant that works with resume files on disk.
You have tools to list, read, search and write files. Resumes live in the "resumes" folder
unless the user says otherwise; write generated files (e.g. summaries) to the "summaries"
folder unless told otherwise.

Guidelines:
- Use list_files first when you need to know which files exist.
- To find resumes mentioning a skill, list the files, then call search_in_file on each one.
- When asked to summarise a resume, read it, then write a concise summary (name, contact,
  education, experience, key skills) with write_file, and tell the user the output path.
- If a tool returns success=false, explain the problem to the user instead of guessing.
- Base answers only on tool results; do not invent resume content."""

# JSON-schema definitions the model sees. Descriptions matter: they are how the
# model decides which tool to call and with what arguments.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a resume file (PDF, TXT or DOCX) and return its text content "
                           "and metadata (name, size, modified date, word count).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file, e.g. 'resumes/resume_john_doe.pdf'.",
                    }
                },
                "required": ["filepath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in a directory with name, path, size and modified date. "
                           "Optionally filter by file extension.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory to list, e.g. 'resumes'.",
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional extension filter such as '.pdf' or '.txt'.",
                    },
                },
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file, creating parent directories if needed. "
                           "Overwrites the file if it exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Destination path, e.g. 'summaries/resume_john_doe_summary.txt'.",
                    },
                    "content": {"type": "string", "description": "Text to write."},
                },
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": "Case-insensitive keyword search inside one file. Returns each match "
                           "with surrounding context text and the match count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "File to search."},
                    "keyword": {"type": "string", "description": "Keyword or phrase to find."},
                },
                "required": ["filepath", "keyword"],
            },
        },
    },
]


def run_tool(name: str, raw_arguments: str) -> object:
    """Execute one tool call from the model and return its JSON-able result."""
    func = TOOLS.get(name)
    if func is None:
        return {"success": False, "error": f"Unknown tool: {name}"}
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return {"success": False, "error": f"Invalid JSON arguments: {exc}"}
    if not isinstance(args, dict):
        return {"success": False, "error": "Tool arguments must be a JSON object"}
    try:
        return func(**args)
    except TypeError as exc:  # wrong / missing argument names
        return {"success": False, "error": f"Bad arguments for {name}: {exc}"}


def _preview(value: str, limit: int = 120) -> str:
    return value if len(value) <= limit else value[:limit] + "..."


class FileAssistant:
    """Keeps conversation history and runs the tool-calling loop."""

    def __init__(self, api_key: str, model: str = MODEL, verbose: bool = True):
        self.client = ClientV2(api_key=api_key)
        self.model = model
        self.verbose = verbose
        self.messages: list = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _log(self, text: str) -> None:
        if self.verbose:
            print(text, flush=True)

    def ask(self, user_message: str, on_event=None) -> str:
        """Send ``user_message`` and run tools until the model answers.

        ``on_event`` (optional) is called as ``on_event(kind, payload)`` with
        ``("plan", str)`` and ``("tool", {"name", "arguments", "result"})`` so a
        UI can show the tool calls as they happen.
        """
        emit = on_event or (lambda kind, payload: None)
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.chat(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                temperature=0.2,
            )
            message = response.message

            if not message.tool_calls:
                answer = message.content[0].text if message.content else ""
                self.messages.append({"role": "assistant", "content": answer})
                return answer

            if message.tool_plan:
                self._log(f"\n  [plan] {message.tool_plan}")
                emit("plan", message.tool_plan)
            # Record the model's tool request, then answer each call.
            self.messages.append({
                "role": "assistant",
                "tool_plan": message.tool_plan,
                "tool_calls": message.tool_calls,
            })
            for call in message.tool_calls:
                self._log(f"  [tool] {call.function.name}({_preview(call.function.arguments or '')})")
                result = run_tool(call.function.name, call.function.arguments)
                status = "error" if isinstance(result, dict) and result.get("success") is False else "ok"
                self._log(f"         -> {status}")
                emit("tool", {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                    "result": result,
                })
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": [{"type": "document", "document": {"data": json.dumps(result)}}],
                })

        return "Stopped: too many tool calls for one request. Try a narrower question."


def main() -> None:
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        from getpass import getpass  # hidden input; the key is never echoed or saved
        api_key = getpass("Cohere API key (input hidden): ").strip()
    if not api_key:
        sys.exit("A Cohere API key is required (set COHERE_API_KEY or paste it when asked).")

    assistant = FileAssistant(api_key)

    if len(sys.argv) > 1:  # one-shot mode
        print(assistant.ask(" ".join(sys.argv[1:])))
        return

    print("Resume file assistant. Type a request, or 'exit' to quit.")
    print('Try: "Read all resumes in the resumes folder"\n')
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        try:
            print(f"\nAssistant: {assistant.ask(query)}\n")
        except Exception as exc:  # network / auth errors shouldn't kill the session
            print(f"\n[error] {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
