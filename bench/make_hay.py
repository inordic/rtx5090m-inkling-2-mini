#!/usr/bin/env python3
"""make_hay: build a plain-text haystack of distinct prose (no repeats) for 500K-1M token needle tests.
Public-domain novels from Project Gutenberg, headers/footers stripped, concatenated to hay.txt (~9M chars)."""
import re, sys, urllib.request
BOOKS = [2600, 135, 2701, 4300, 1400, 98, 1342, 766, 1023, 145]   # War and Peace, Les Miserables, Moby Dick, Ulysses, ...
out = []
for b in BOOKS:
    url = f"https://aleph.pglaf.org/cache/epub/{b}/pg{b}.txt"   # official PG mirror; www.gutenberg.org 503s scripted fetches
    t = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "needle-bench"}), timeout=120).read().decode("utf-8", "replace")
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", t)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", t)
    body = t[s.end() if s else 0: e.start() if e else len(t)].replace("\r\n", "\n").strip()
    out.append(body)
    print(b, len(body), flush=True)
txt = "\n\n".join(out)
open(sys.argv[1] if len(sys.argv) > 1 else "hay.txt", "w", encoding="utf-8").write(txt)
print("total chars", len(txt))
