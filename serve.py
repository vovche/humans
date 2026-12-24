#!/usr/bin/env python3
"""Local server for the demo: python serve.py"""

import http.server, os, socketserver, threading, webbrowser

os.chdir(os.path.dirname(os.path.abspath(__file__)))


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".glb": "model/gltf-binary",
        ".json": "application/json",
    }

    def end_headers(s):
        s.send_header("Cache-Control", "max-age=600")
        super().end_headers()

    def log_message(s, *a):
        pass


class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


for port in range(8080, 8100):
    try:
        srv = S(("127.0.0.1", port), H)
        break
    except OSError:
        pass
else:
    raise SystemExit("No free port between 8080 and 8099")
url = f"http://127.0.0.1:{port}/"
print("Demo:", url, "\nPress Ctrl+C to stop.", flush=True)
if not os.environ.get("NO_BROWSER"):
    threading.Timer(0.5, webbrowser.open, [url]).start()
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
