"""A local stand-in for the model service. It speaks the real wire format, so the client is tested whole."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    """answers: callable(request dict) -> dict (sent as JSON), str (sent as is) or (status, message)."""

    def __init__(self, answers):
        self.requests, outer = [], self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(req | {"_auth": self.headers.get("Authorization")})
                got = answers(req)
                if isinstance(got, tuple):
                    body = json.dumps({"error": {"message": got[1], "type": "x", "code": "x"}}).encode()
                    self.send_response(got[0])
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                text = got if isinstance(got, str) else json.dumps(got, ensure_ascii=False)
                base = {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": req["model"]}
                parts = [text[i:i + 500] for i in range(0, len(text), 500)] or [""]
                chunks = [base | {"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in parts]
                chunks += [base | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, base | {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}}]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
