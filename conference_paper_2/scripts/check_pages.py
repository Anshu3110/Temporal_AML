#!/usr/bin/env python3
"""Check rendered page count for LaTeX compilation."""
import argparse, subprocess, sys, shutil, re
from pathlib import Path

def pages(pdf):
    # Try pypdf
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(pdf)).pages)
    except Exception:
        pass

    # Try macOS mdls
    if sys.platform == "darwin" and shutil.which("mdls"):
        out = subprocess.run(["mdls", "-name", "kMDItemNumberOfPages", "-raw", str(pdf)], capture_output=True, text=True).stdout.strip()
        if out.isdigit():
            return int(out)

    # Check companion .log file
    log_file = pdf.with_suffix(".log")
    if log_file.exists():
        match = re.search(r"Output written on .*?\((\d+)\s+pages?", log_file.read_text(errors="ignore"))
        if match:
            return int(match.group(1))

    # Fast fallback: search for /Type /Page in PDF binary
    try:
        content = pdf.read_bytes()
        matches = re.findall(rb"/Type\s*/Page\b(?!s)", content)
        if matches:
            return len(matches)
    except Exception:
        pass

    raise SystemExit(f"Cannot determine page count for {pdf}")

ap = argparse.ArgumentParser()
ap.add_argument("pdf", nargs="?", default="Paper.pdf")
ap.add_argument("--limit", type=int, default=15)
a = ap.parse_args()

pdf = Path(a.pdf)
if not pdf.exists():
    raise SystemExit(f"File {pdf} does not exist.")

n = pages(pdf)
print(f"{pdf.name}: {n} pages (limit <= {a.limit}) -> {'COMPLIANT' if n <= a.limit else 'EXCEEDS LIMIT'}")
sys.exit(0 if n <= a.limit else 1)
