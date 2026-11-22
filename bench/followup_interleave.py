#!/usr/bin/env python3
"""followup_interleave.py: a long-document conversation with another client's chat between its turns.
Turn 1 of conversation X reads the document; conversation Y sends a short unrelated chat; turn 2 of X follows up.
Reports cached tokens and time per request, to see whether X's state survives Y.
Usage: followup_interleave.py --port 8090 --length 230000"""
import argparse, json, os, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--model", default="inkling2-mini")
ap.add_argument("--length", type=int, default=230000)
ap.add_argument("--haystack", default="hay.txt")
ap.add_argument("--cpt", type=float, default=3.55)
ap.add_argument("--out", default="/root/gbench/ninfer/interleave.jsonl")
ap.add_argument("--label", default="")
a = ap.parse_args()
URL = f"http://{a.host}:{a.port}/v1/chat/completions"


def chat(messages, max_tokens=2048):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=14400) as r:
        d = json.load(r)
    tm = d.get("timings", {})
    return d["choices"][0]["message"].get("content") or "", tm, time.time() - t


text = open(a.haystack, encoding="utf-8").read()
rnd = random.Random(11)
off = rnd.randrange(0, len(text) - int(a.length * a.cpt) - 1)
doc = text[off:off + int(a.length * a.cpt)]
cut = doc.rfind("\n", 0, len(doc) // 2)
doc = doc[:cut] + "\nNOTE: The catalog number for Project Kestrel is teal-otter-4417.\n" + doc[cut:]
cut = doc.rfind("\n", 0, len(doc) // 5)
doc = doc[:cut] + "\nNOTE: The catalog number for Project Juniper is amber-lynx-8023.\n" + doc[cut:]

x = [{"role": "user", "content": f"<document>\n{doc}\n</document>\n\nWhat is the catalog number for Project Kestrel? Reply with the code only."}]
rows = []
ans, tm, wall = chat(x)
rows.append({"step": "X turn 1", "ans": ans.strip()[:40], "prompt_n": tm.get("prompt_n"), "cached": tm.get("cache_n"), "wall_s": round(wall, 1)})
x.append({"role": "assistant", "content": ans})
y = [{"role": "system", "content": "You are a helpful assistant. " * 200},
     {"role": "user", "content": "Write two sentences about autumn in Stockholm."}]
ans_y, tm, wall = chat(y, 512)
rows.append({"step": "Y (other chat)", "ans": ans_y.strip()[:40], "prompt_n": tm.get("prompt_n"), "cached": tm.get("cache_n"), "wall_s": round(wall, 1)})
x.append({"role": "user", "content": "And the catalog number for Project Juniper? Reply with the code only."})
ans, tm, wall = chat(x)
rows.append({"step": "X turn 2", "ans": ans.strip()[:40], "prompt_n": tm.get("prompt_n"), "cached": tm.get("cache_n"), "wall_s": round(wall, 1)})
for r in rows:
    r["label"] = a.label
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")
print("INTERLEAVE_DONE", flush=True)
