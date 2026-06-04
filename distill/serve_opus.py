#!/usr/bin/env python3
"""Launch the OpenAI-compatible Opus wrapper (utils/claude-code-server.py).

That file has hyphens in its name, so it can't be imported as a normal module
or referenced as `module:app` by uvicorn. We load it via importlib from its
path and run uvicorn on the loaded `app` object.

Run from a throwaway CWD (the headless `claude` agent inherits the CWD and can
in principle touch files there) using the drkernel310 interpreter:

    cd /tmp/opus_server_scratch && \
    /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 \
        /home/yubaifeng/e84381970/drkernel-lab/distill/serve_opus.py
"""
import importlib.util
import os

import uvicorn

# claude-code-server.py lives in the sibling serving/ component of this repo
SERVER_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "serving", "claude-code-server.py"))
HOST = os.environ.get("OPUS_HOST", "127.0.0.1")
PORT = int(os.environ.get("OPUS_PORT", "8000"))


def load_app():
    spec = importlib.util.spec_from_file_location("claude_code_server", SERVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


if __name__ == "__main__":
    app = load_app()
    print(f"[serve_opus] serving {SERVER_PATH} on http://{HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
