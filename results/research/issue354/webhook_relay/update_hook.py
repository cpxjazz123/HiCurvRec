#!/usr/bin/env python3
"""Point the GitHub 'issues' webhook at the current quick-tunnel URL.

Quick tunnels (trycloudflare) get a new hostname on every restart. Run this
after starting `cloudflared tunnel --url http://127.0.0.1:8787`; it reads the
URL from the tunnel log file and PATCHes hooks/<id>.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
HOOK_ID = CONFIG.get("hook_id")


def current_tunnel_url(log_path: str) -> str:
    text = Path(log_path).read_text(errors="ignore")
    urls = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
    if not urls:
        raise SystemExit("no trycloudflare URL in " + log_path)
    return urls[-1]


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: update_hook.py <cloudflared-log>")
    base = current_tunnel_url(sys.argv[1])
    url = base + "/hook/" + CONFIG["path_secret"]
    out = subprocess.run(
        ["gh", "api", "-X", "PATCH", f"repos/{CONFIG['repo']}/hooks/{HOOK_ID}",
         "-f", f"config[url]={url}", "-f", "config[content_type]=json",
         "-f", "config[insecure_ssl]=0",
         "-f", f"config[secret]={CONFIG['github_secret']}"],
        capture_output=True, text=True)
    print(out.stdout[:300] or out.stderr[:300])
    return out.returncode


if __name__ == "__main__":
    raise SystemExit(main())
