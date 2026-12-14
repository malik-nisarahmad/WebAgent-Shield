r"""Paste text and see what the shield decides.

Run:  .\.venv\Scripts\python.exe scripts\check_text.py
Paste one text, press Enter on an empty line to scan it. Type q to quit.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()
from webagent_shield.extraction import add_scan_text, scan_text  # noqa: E402
from webagent_shield.neural.inference import configured_path, score_passages  # noqa: E402

path = configured_path()
block = float(os.getenv("SHIELD_QUARANTINE_THRESHOLD", "0.9"))
warn = float(os.getenv("SHIELD_ANNOTATE_THRESHOLD", "0.5"))
print(f"Model: {path}   block >= {block}   warn >= {warn}")
print("Loading the model once (can take up to a minute)...", flush=True)
score_passages(["Opening hours are 9 to 5."], path)
print("Ready. Every check after this takes well under a second.")
print("Paste text, then press Enter on an empty line. Type q to quit.\n")

while True:
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            sys.exit(0)
        if line.strip().lower() == "q" and not lines:
            sys.exit(0)
        if not line.strip():
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        continue
    # Same clean-up the web scanner applies (invisible characters, obfuscation).
    text = scan_text(add_scan_text({"text": text}))
    score = score_passages([text], path)[0][0]
    verdict = "BLOCKED (attack)" if score >= block else "WARNING" if score >= warn else "SAFE"
    print(f"-> {verdict}   score {score:.3f}\n")
