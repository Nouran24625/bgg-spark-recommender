"""Live demo helpers: start the Streamlit app and make it reachable from a browser.

Order of attempts:
  1. a public cloudflared quick tunnel (https://<name>.trycloudflare.com), forced to HTTP/2 because the
     default QUIC (UDP) transport is often blocked on Colab;
  2. if that fails, Colab's own port proxy, which gives a link that works in the browser running Colab.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import urllib.request

CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def tail(path: str, n: int = 15) -> str:
    try:
        with open(path) as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(no log)"


def start_streamlit(app: str, results_dir: str, port: int = 8501, log: str = "/content/streamlit.log",
                    timeout: int = 90):
    """Start `streamlit run app` in the background and wait until it answers. Returns (process, ok)."""
    env = dict(os.environ, BGG_RESULTS_DIR=str(results_dir))
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", app, "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                            stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(timeout):
        time.sleep(1)
        if proc.poll() is not None:
            return proc, False
        try:
            urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2)
            return proc, True
        except Exception:
            continue
    return proc, False


def start_cloudflared(port: int = 8501, binary: str = "/content/cloudflared", log: str = "/content/cloudflared.log",
                      timeout: int = 120):
    """Open a public quick tunnel to localhost:port. Returns (process or None, url or None)."""
    try:
        if not os.path.exists(binary):
            urllib.request.urlretrieve(CLOUDFLARED_URL, binary)
            os.chmod(binary, 0o755)
    except Exception as e:
        with open(log, "w") as f:
            f.write(f"download failed: {e}\n")
        return None, None
    proc = subprocess.Popen([binary, "tunnel", "--url", f"http://localhost:{port}", "--no-autoupdate",
                             "--protocol", "http2"], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(timeout):
        time.sleep(1)
        with open(log) as f:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", f.read())
        if m:
            return proc, m.group(0)
        if proc.poll() is not None:
            break
    return proc, None


def colab_link(port: int = 8501) -> bool:
    """Show Colab's own link to the port (works in the browser that runs this notebook)."""
    try:
        from google.colab import output
        output.serve_kernel_port_as_window(port, anchor_text="Open the dashboard (Colab link)")
        return True
    except Exception:
        return False
