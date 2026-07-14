#!/usr/bin/env python3
"""ask_model.py — query a model through the local argo-proxy (OpenAI-compatible).

The argo-proxy tunnels to Argonne's Argo gateway and exposes an OpenAI-style API at
http://localhost:64742/v1 (see `scripts/ask_model.py --list`). Use it for code reviews or
any second-opinion query without needing direct Argo network access from this shell.

Examples:
    # list available models
    python scripts/ask_model.py --list
    # ask a question
    python scripts/ask_model.py --model argo:gpt-5.5 "Summarize what this repo does."
    # review files (their contents are appended to the prompt)
    python scripts/ask_model.py --model argo:gpt-5.5 --files src/coadapt/*.py "Review for bugs."
"""

import os
import sys
import glob
import json
import argparse
import urllib.request

PROXY = os.environ.get("ARGO_PROXY", "http://localhost:64742/v1")


def list_models():
    with urllib.request.urlopen(PROXY + "/models", timeout=15) as r:
        for m in json.load(r)["data"]:
            print(f"  {m['id']:32s} ({m.get('owned_by','?')})")


def ask(model, prompt, files=None, system=None, timeout=300):
    """Send one chat completion; return the assistant text. Appends any file contents."""
    if files:
        parts = [prompt, "\n\n--- FILES ---"]
        for f in files:
            parts.append(f"\n===== {f} =====\n" + open(f).read())
        prompt = "".join(parts)
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    req = urllib.request.Request(
        PROXY + "/chat/completions",
        data=json.dumps({"model": model, "messages": msgs}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*", help="the prompt text")
    ap.add_argument("--model", default="argo:gpt-5.5")
    ap.add_argument("--files", nargs="+", help="files whose contents to append to the prompt")
    ap.add_argument("--system", help="optional system prompt")
    ap.add_argument("--list", action="store_true", help="list available models and exit")
    args = ap.parse_args()

    if args.list:
        list_models(); return
    files = []
    for pat in (args.files or []):
        files.extend(sorted(glob.glob(pat)))
    print(ask(args.model, " ".join(args.prompt), files or None, args.system))


if __name__ == "__main__":
    main()
