from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from counting.chatbot import answer_question


def _html_escape(value: str) -> str:
        return (
                value.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
                .replace("'", "&#39;")
        )


def _build_page(initial_question: str | None, db_name: str) -> str:
        initial_question = _html_escape(initial_question or "")
        db_name = _html_escape(db_name)
        return f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Vehicle Counting AI Chat</title>
    <style>
        :root {{
            color-scheme: dark;
            --bg: #08111f;
            --panel: #0f172a;
            --panel-2: #111827;
            --text: #e5eefb;
            --muted: #94a3b8;
            --accent: #38bdf8;
            --accent-2: #0ea5e9;
            --border: #243248;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            min-height: 100vh;
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background:
                radial-gradient(circle at top left, rgba(56, 189, 248, 0.18), transparent 30%),
                radial-gradient(circle at top right, rgba(14, 165, 233, 0.12), transparent 24%),
                linear-gradient(180deg, #050b16, var(--bg) 38%);
            color: var(--text);
        }}
        .shell {{ max-width: 1100px; margin: 0 auto; padding: 28px 18px 24px; }}
        .hero {{ margin-bottom: 18px; }}
        .eyebrow {{ color: var(--accent); text-transform: uppercase; letter-spacing: 0.18em; font-size: 12px; font-weight: 700; }}
        h1 {{ margin: 10px 0 8px; font-size: clamp(30px, 5vw, 54px); line-height: 1.02; }}
        .subtitle {{ margin: 0; color: var(--muted); max-width: 720px; line-height: 1.6; }}
        .grid {{ display: grid; gap: 16px; grid-template-columns: 1.15fr 0.85fr; }}
        .card {{ background: rgba(15, 23, 42, 0.9); border: 1px solid var(--border); border-radius: 22px; backdrop-filter: blur(10px); box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35); }}
        .chat {{ display: flex; flex-direction: column; min-height: 70vh; overflow: hidden; }}
        .chat-head {{ padding: 16px 18px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; gap: 12px; align-items: center; }}
        .status {{ color: var(--muted); font-size: 14px; }}
        .messages {{ flex: 1; padding: 18px; overflow: auto; display: flex; flex-direction: column; gap: 14px; }}
        .bubble {{ max-width: min(700px, 92%); padding: 14px 15px; border-radius: 18px; line-height: 1.55; white-space: pre-wrap; word-wrap: break-word; }}
        .user {{ align-self: flex-end; background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: #03111f; border-bottom-right-radius: 6px; }}
        .bot {{ align-self: flex-start; background: var(--panel-2); border: 1px solid var(--border); border-bottom-left-radius: 6px; }}
        .composer {{ border-top: 1px solid var(--border); padding: 16px; display: grid; gap: 12px; }}
        .prompt {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
        .prompt button, .quick button {{
            border: 1px solid var(--border); background: rgba(17, 24, 39, 0.9); color: var(--text);
            border-radius: 999px; padding: 10px 14px; cursor: pointer; transition: transform .15s ease, border-color .15s ease;
        }}
        .prompt button:hover, .quick button:hover {{ transform: translateY(-1px); border-color: var(--accent); }}
        textarea {{ width: 100%; min-height: 96px; resize: vertical; border-radius: 16px; border: 1px solid var(--border); background: #060b15; color: var(--text); padding: 14px 15px; font: inherit; }}
        textarea:focus {{ outline: 2px solid rgba(56, 189, 248, 0.35); border-color: var(--accent); }}
        .primary {{ background: linear-gradient(135deg, var(--accent), #7dd3fc) !important; color: #04121f !important; border-color: transparent !important; font-weight: 700; }}
        .sidebar {{ padding: 18px; display: grid; gap: 14px; align-content: start; }}
        .sidebar h2 {{ margin: 0 0 4px; font-size: 18px; }}
        .sidebar p, .sidebar li {{ color: var(--muted); line-height: 1.6; }}
        .sidebar ul {{ margin: 0; padding-left: 18px; }}
        .pill {{ display: inline-flex; align-items: center; padding: 6px 10px; border-radius: 999px; background: rgba(56, 189, 248, 0.12); color: #8ee1ff; border: 1px solid rgba(56, 189, 248, 0.2); font-size: 13px; }}
        .quick {{ display: flex; flex-wrap: wrap; gap: 8px; }}
        .muted {{ color: var(--muted); font-size: 14px; }}
        .footer {{ padding-top: 12px; color: var(--muted); font-size: 13px; }}
        @media (max-width: 920px) {{ .grid {{ grid-template-columns: 1fr; }} .chat {{ min-height: 64vh; }} }}
    </style>
</head>
<body>
    <main class="shell">
        <section class="hero">
            <div class="eyebrow">Vehicle Counting AI Chat</div>
            <h1>Ask questions about your saved counts.</h1>
            <p class="subtitle">A local browser UI for querying the latest <strong>{db_name}</strong> database. Ask about today, yesterday, a date, or a specific video source.</p>
        </section>

        <section class="grid">
            <article class="card chat">
                <div class="chat-head">
                    <div>
                        <div style="font-weight:700">Chat</div>
                        <div class="status" id="status">Ready.</div>
                    </div>
                    <div class="pill">Local only</div>
                </div>
                <div class="messages" id="messages"></div>
                <div class="composer">
                    <div class="quick">
                        <button type="button" onclick="fillPrompt('How many vehicles passed today?')">Today</button>
                        <button type="button" onclick="fillPrompt('How many vehicles passed yesterday?')">Yesterday</button>
                        <button type="button" onclick="fillPrompt('Show the latest saved count')">Latest count</button>
                    </div>
                    <textarea id="question" placeholder="Type a question about vehicle counts...">{initial_question}</textarea>
                    <div class="prompt">
                        <button class="primary" type="button" onclick="sendQuestion()">Send</button>
                        <span class="muted">Press Ctrl+Enter to submit</span>
                    </div>
                </div>
            </article>

            <aside class="card sidebar">
                <div>
                    <h2>Examples</h2>
                    <ul>
                        <li>How many vehicles passed today?</li>
                        <li>How many vehicles passed yesterday?</li>
                        <li>How many vehicles passed on 2026-06-01?</li>
                        <li>Show the latest saved count</li>
                    </ul>
                </div>
                <div>
                    <h2>Notes</h2>
                    <p>This UI uses the same database-backed answer engine as the terminal chatbot. If Gemini is configured, it will answer with model help; otherwise it falls back to saved data in the database.</p>
                </div>
            </aside>
        </section>

        <div class="footer">Open the page locally. Closing the terminal stops the server.</div>
    </main>

    <script>
        const messages = document.getElementById('messages');
        const statusEl = document.getElementById('status');
        const questionEl = document.getElementById('question');
        let busy = false;

        function appendMessage(role, text) {{
            const bubble = document.createElement('div');
            bubble.className = 'bubble ' + role;
            bubble.textContent = text;
            messages.appendChild(bubble);
            messages.scrollTop = messages.scrollHeight;
        }}

        function setStatus(text) {{
            statusEl.textContent = text;
        }}

        function fillPrompt(text) {{
            questionEl.value = text;
            questionEl.focus();
        }}

        async function sendQuestion() {{
            if (busy) return;
            const question = questionEl.value.trim();
            if (!question) return;

            busy = true;
            setStatus('Thinking...');
            appendMessage('user', question);
            questionEl.value = '';

            try {{
                const response = await fetch('/api/chat', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ question }}),
                }});
                const payload = await response.json();
                appendMessage('bot', payload.answer || 'No answer returned.');
            }} catch (error) {{
                appendMessage('bot', `Unable to reach the chatbot: ${'{'}error.message{'}'}`);
            }} finally {{
                busy = false;
                setStatus('Ready.');
            }}
        }}

        questionEl.addEventListener('keydown', (event) => {{
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {{
                event.preventDefault();
                sendQuestion();
            }}
        }});

        appendMessage('bot', 'I can answer questions about the saved vehicle-counting database. Try one of the prompts or type your own question.');
        if (questionEl.value.trim()) {{
            setTimeout(sendQuestion, 350);
        }}
    </script>
</body>
</html>"""


def launch_chatbot_ui(db_path: Path, api_key: str | None = None, model: str = "gemini-2.0-flash", initial_question: str | None = None) -> None:
        db_path = Path(db_path)

        class ChatHandler(BaseHTTPRequestHandler):
                server_version = "VehicleCountingChat/1.0"

                def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                        return

                def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                        body = json.dumps(payload).encode("utf-8")
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                def do_GET(self) -> None:  # noqa: N802
                        if self.path in {"/", "/index.html"}:
                                body = _build_page(initial_question=initial_question, db_name=db_path.name).encode("utf-8")
                                self.send_response(200)
                                self.send_header("Content-Type", "text/html; charset=utf-8")
                                self.send_header("Content-Length", str(len(body)))
                                self.end_headers()
                                self.wfile.write(body)
                                return

                        if self.path == "/health":
                                self._send_json({"ok": True, "database": str(db_path)})
                                return

                        self._send_json({"error": "Not found"}, status=404)

                def do_POST(self) -> None:  # noqa: N802
                        if self.path != "/api/chat":
                                self._send_json({"error": "Not found"}, status=404)
                                return

                        content_length = int(self.headers.get("Content-Length", "0"))
                        try:
                                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                        except json.JSONDecodeError:
                                self._send_json({"error": "Invalid JSON payload"}, status=400)
                                return

                        question = str(payload.get("question", "")).strip()
                        if not question:
                                self._send_json({"error": "Question is required"}, status=400)
                                return

                        try:
                                answer = answer_question(question, db_path, api_key=api_key, model=model)
                        except Exception as exc:  # pragma: no cover - runtime guard
                                self._send_json({"error": f"Unable to answer question: {exc}"}, status=500)
                                return

                        self._send_json({"answer": answer})

        server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Vehicle counting chatbot UI running at {url}")
        print("Press Ctrl+C to stop the server.\n")

        webbrowser.open(url, new=1, autoraise=True)

        try:
                server.serve_forever()
        except KeyboardInterrupt:
                print("\nShutting down chatbot UI.")
        finally:
                server.server_close()