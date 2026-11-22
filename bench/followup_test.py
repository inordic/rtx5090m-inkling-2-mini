#!/usr/bin/env python3
"""followup_test.py: a long document in a real multi-turn conversation. Turn 1 asks for one planted catalog
number; turns 2 and 3 ask for the others as new user turns (the earlier answers stay in the history). Reports
per turn: prompt tokens, cached tokens, time to first token, wall time, and whether the answer is exact.
Usage: followup_test.py --port 8080 --lengths 410000 [--haystack hay.txt] [--cpt 3.55] [--effort low]"""
import argparse, json, os, random, re, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--model", default=os.environ.get("AT_MODEL", "inkling2-mini"))
ap.add_argument("--lengths", default="410000")
ap.add_argument("--haystack", default="hay.txt")
ap.add_argument("--cpt", type=float, default=3.55)
ap.add_argument("--effort", default="low")
ap.add_argument("--keep-reasoning", action="store_true", help="send reasoning_content back with the assistant turns")
ap.add_argument("--out", default="followup.jsonl")
a = ap.parse_args()
URL = f"http://{a.host}:{a.port}/v1/chat/completions"
text = open(a.haystack, encoding="utf-8").read()
rnd = random.Random(7)
CODE = re.compile(r"[a-z]+-[a-z]+-\d{4}")


def chat(messages):
    body = {"model": a.model, "messages": messages, "max_tokens": 4096, "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": a.effort}}
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=14400) as r:
        d = json.load(r)
    return d, time.time() - t


for L in [int(x) for x in a.lengths.split(",")]:
    nchar = int(L * a.cpt)
    off = rnd.randrange(0, len(text) - nchar - 1)
    doc = text[off:off + nchar]
    names = ["Project Kestrel", "Project Juniper", "Project Halcyon"]
    codes = [f"{rnd.choice(['amber','cobalt','violet','saffron','teal'])}-{rnd.choice(['falcon','otter','lynx','heron','badger'])}-{rnd.randrange(1000, 9999)}" for _ in names]
    for depth, nm, k in sorted(zip([0.2, 0.5, 0.8], names, codes), reverse=True):
        cut = doc.rfind("\n", 0, int(depth * len(doc)))
        doc = doc[:cut] + f"\nNOTE: The catalog number for {nm} is {k}.\n" + doc[cut:]
    messages = [{"role": "user", "content": f"<document>\n{doc}\n</document>\n\nWhat is the catalog number for {names[0]}? Reply with the code only."}]
    for turn, (nm, k) in enumerate(zip(names, codes)):
        if turn > 0:
            messages.append({"role": "user", "content": f"And the catalog number for {nm}? Reply with the code only."})
        d, wall = chat(messages)
        m = d["choices"][0]["message"]
        ans = (m.get("content") or "").strip()
        tm = d.get("timings", {})
        row = {"L": L, "turn": turn + 1, "want": k, "ans": ans[:60], "exact": ans.strip("`'\". ") == k,
               "prompt_tokens": d.get("usage", {}).get("prompt_tokens"), "cached": tm.get("cache_n"),
               "prompt_n": tm.get("prompt_n"), "ttft_s": round((tm.get("prompt_ms") or 0) / 1000, 1),
               "wall_s": round(wall, 1), "tg": round(tm.get("predicted_per_second") or 0, 1)}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        asst = {"role": "assistant", "content": m.get("content") or ""}
        if a.keep_reasoning and m.get("reasoning_content"):
            asst["reasoning_content"] = m["reasoning_content"]
        messages.append(asst)
print("FOLLOWUP_DONE", flush=True)
