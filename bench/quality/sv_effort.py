#!/usr/bin/env python3
"""sv_effort.py: Swedish writing at reasoning effort high / low / none. Twelve open Swedish prompts (items_sv2 o01-o08
and the Swedish writing items w01, w02, w03, w06), two samples each, server default sampling. Writes one JSON line per
answer, then a blind judge pack: per prompt and sample, the three answers shuffled as A/B/C (key kept separately).
Usage: sv_effort.py --base http://127.0.0.1:8080 --out sv_effort.jsonl"""
import argparse, json, os, random, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from items import ITEMS
from items_sv2 import ITEMS as SV2

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8080")
ap.add_argument("--model", default="inkling2-mini")
ap.add_argument("--out", default="sv_effort.jsonl")
ap.add_argument("--pack", default="sv_effort_pack.md")
ap.add_argument("--key", default="sv_effort_key.json")
a = ap.parse_args()
prompts = [(it["id"], it["prompt"]) for it in SV2 if it["id"].startswith("o")] + \
          [(it["id"], it["prompt"]) for it in ITEMS if it["id"] in ("w01", "w02", "w03", "w06")]
efforts = ["high", "low", "none"]
rows = []
for s in range(2):
    for pid, prompt in prompts:
        for eff in efforts:
            body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8192,
                    "seed": 100 * s + 7, "chat_template_kwargs": {"reasoning_effort": eff}}
            t = time.time()
            with urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                                               {"Content-Type": "application/json"}), timeout=900) as r:
                d = json.load(r)
            m = d["choices"][0]["message"]
            row = {"id": pid, "sample": s, "effort": eff, "content": (m.get("content") or "").strip(),
                   "reasoning_chars": len(m.get("reasoning_content") or ""), "tokens": d.get("usage", {}).get("completion_tokens"),
                   "seconds": round(time.time() - t, 1), "finish": d["choices"][0].get("finish_reason")}
            rows.append(row)
            with open(a.out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(pid, s, eff, row["tokens"], row["seconds"], row["finish"], flush=True)
rng = random.Random(20261122)
pack, key = [], {}
text = dict(prompts)
for s in range(2):
    for pid, _ in prompts:
        trio = {r["effort"]: r for r in rows if r["id"] == pid and r["sample"] == s}
        order = efforts[:]
        rng.shuffle(order)
        k = f"{pid}/s{s}"
        key[k] = dict(zip("ABC", order))
        pack.append(f"### {k}\n\nPROMPT: {text[pid]}\n\n" + "\n\n".join(f"**{L}:**\n{trio[e]['content']}" for L, e in zip("ABC", order)) + "\n")
open(a.pack, "w").write("\n".join(pack))
json.dump(key, open(a.key, "w"), indent=1)
print("SV_EFFORT_DONE", len(rows), flush=True)
