"""Start a fresh local InferX engine and test the production dashboard in Edge."""
import os
from pathlib import Path
import socket
import subprocess
from threading import Thread
from time import monotonic, sleep

import uvicorn

from app.main import app


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 180
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("InferX startup failed")
                sleep(.05)
            subprocess.run(
                ["node", "tests/browser.mjs", "--real"],
                cwd=Path(__file__).resolve().parents[1] / "dashboard",
                env={**os.environ, "INFERX_API_URL": origin, "NEXT_TELEMETRY_DISABLED": "1"},
                check=True, timeout=300,
            )
        finally:
            server.should_exit = True
            thread.join(30)
            assert not thread.is_alive()


if __name__ == "__main__":
    main()
