#!/usr/bin/env python3
"""Extract text from a PDF and print the SHA-256 of the text file.

Usage: uv run --no-project --with pypdf python -I tools/pdf_to_text.py <in.pdf> <out.txt>
"""
import hashlib
import sys
from pathlib import Path

from pypdf import PdfReader

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = "\n".join((page.extract_text() or "") for page in PdfReader(str(src)).pages)
dst.write_text(text, encoding="utf-8")
print(f"{src.name}: pages={len(PdfReader(str(src)).pages)} chars={len(text)} "
      f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
