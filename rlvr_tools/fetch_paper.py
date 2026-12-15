#!/usr/bin/env python3
"""Fetch an arXiv paper's HTML and save a plain-text copy for reading/grep.

Usage: python -I tools/fetch_paper.py <arxiv_id> [<arxiv_id> ...] --out _local/papers
Each paper goes in its own directory: <out>/<id>/paper.html and paper.txt.
Prints the SHA-256 of each paper.txt. No third-party dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SKIP = {"script", "style", "head", "nav", "annotation", "annotation-xml"}
BLOCK = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br",
         "table", "section", "figcaption", "caption", "blockquote"}


class Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        elif tag in BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in SKIP and self.skip:
            self.skip -= 1
        elif tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def to_text(html: str) -> str:
    p = Text()
    p.feed(html)
    text = "".join(p.out)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip() + "\n"


def fetch(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "paper-fetch/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        print(f"  failed {url}: {e}", file=sys.stderr)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for pid in args.ids:
        d = args.out / pid
        d.mkdir(parents=True, exist_ok=True)
        html, src = None, None
        for url in (f"https://arxiv.org/html/{pid}", f"https://arxiv.org/abs/{pid}"):
            html = fetch(url)
            if html and len(html) > 20000 or (html and "/abs/" in url):
                src = url
                break
        if not html:
            print(f"{pid}: NOT FETCHED")
            continue
        (d / "paper.html").write_text(html, encoding="utf-8")
        txt = to_text(html)
        (d / "paper.txt").write_text(txt, encoding="utf-8")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        print(f"{pid}: {src} chars={len(txt)} sha256={sha}")


if __name__ == "__main__":
    main()
