#!/usr/bin/env python3
"""make_kld_corpus: kld.txt for llama-perplexity KLD runs: English fiction (hay.txt, Les Miserables part),
Swedish (sv.wikipedia plain-text extracts), code (llama.cpp C++ + Python from the mix2 source tree).
About 160K characters per part, concatenated in that order."""
import json, os, urllib.parse, urllib.request
N = 160_000
eng = open("hay.txt", encoding="utf-8").read()[4_000_000:4_000_000 + N]
titles = ["Sverige", "Stockholm", "Astrid Lindgren", "Svensk historia", "Vasaskeppet", "August Strindberg",
          "Allemansrätten", "Midsommar", "Riksdagen", "Norrland", "Selma Lagerlöf", "Göteborg", "Gustav Vasa",
          "Svenska Akademien", "Nobelpriset", "Fika", "Kiruna", "Ikea", "Abba", "Skåne", "Gotland", "Uppsala"]
sv = []
for t in titles:
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                "titles": t, "redirects": 1})
    req = urllib.request.Request("https://sv.wikipedia.org/w/api.php?" + q, headers={"User-Agent": "kld-corpus/1.0 (benchmark)"})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    for p in d["query"]["pages"].values():
        sv.append(p.get("extract", ""))
    if sum(map(len, sv)) > N:
        break
sv = "\n\n".join(sv)[:N]
src = "/opt/src/llama.cpp-mix2-b12572"
code = []
for f in ["src/llama-kv-cache.cpp", "src/llama-context.cpp", "tools/server/server-context.cpp", "convert_hf_to_gguf.py", "gguf-py/gguf/gguf_writer.py"]:
    p = os.path.join(src, f)
    if os.path.exists(p):
        code.append(open(p, encoding="utf-8", errors="replace").read())
code = "\n\n".join(code)[:N]
open("kld.txt", "w", encoding="utf-8").write(eng + "\n\n" + sv + "\n\n" + code)
print("english", len(eng), "swedish", len(sv), "code", len(code))
