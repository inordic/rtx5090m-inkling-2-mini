#!/usr/bin/env python3
"""needle: long-context retrieval + prefill/decode speed at given context sizes.

For each target length L and depth d, builds a document of ~L characters x cpt from the Federal Register
haystack, inserts three key/value needles at depths d, (d+0.33)%1, (d+0.66)%1, and asks for one of
them. Reports accuracy, the actual prompt tokens, prefill tok/s and decode tok/s.
Scoring: a row passes only if the answer contains the wanted code and no other code of the same shape (asking
for one code and getting all three is a miss); "exact" also records whether the answer is the code alone.
--distractors N adds N near-miss notes (a revoked old code for the asked project, codes for similar names).
--multihop asks in two steps: the asked project's note names an alias, and only the alias's note holds the code.
Exit code 1 if any row fails.
"""
import argparse, os, json, random, re, sys, time, urllib.request

CODE = re.compile(r"\b[a-z]+-[a-z]+-\d{4}\b")

# Haystack: examples/cli/messages/long_niah_256k.json from the NInferno repository (github.com/Brontir/NInferno).
HAY = "long_niah_256k.json"
NOUN = "access code"   # --noun: Inkling 2 sometimes refuses "access code" as a credential; "catalog number" avoids that
EFFORT = "low"   # Inkling 2: chat_template_kwargs.reasoning_effort (none|minimal|low|medium|high|xhigh|max or 0.0-0.99)


def blob(path=HAY):
    if path.endswith(".txt"):   # plain-text haystack (hay.txt from make_hay.py, distinct text, no repeats)
        return open(path, encoding="utf-8").read()
    user = json.load(open(path))[-1]["content"]
    return user.split("<document>\n", 1)[1].split("\n</document>", 1)[0]


def ask(base, prompt, max_tokens=1500):
    body = {"model": os.environ.get("AT_MODEL", "x"), "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": EFFORT}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=14400) as r:
        out = json.load(r)
    tm = out.get("timings") or {}
    ch = out["choices"][0]
    return ch["message"].get("content") or "", tm, time.time() - t, ch.get("finish_reason"), ch["message"].get("reasoning_content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--label", required=True)
    ap.add_argument("--lengths", default="16000,64000")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--cpt", type=float, default=4.06)
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--multihop", action="store_true")
    ap.add_argument("--haystack", default=HAY, help="path to long_niah_256k.json")
    ap.add_argument("--out", default="needle.jsonl")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--noun", default="access code")
    ap.add_argument("--tag", default=None, help="fixed run tag (else a timestamp): same tag = same prompt prefix")
    ap.add_argument("--ask-all", action="store_true", help="also ask for the other two codes on the same document")
    ap.add_argument("--max-tokens", type=int, default=1500)
    a = ap.parse_args()
    global EFFORT, NOUN
    EFFORT = a.effort
    NOUN = a.noun
    base = f"http://{a.host}:{a.port}"
    text = blob(a.haystack)
    while len(text) < int(max(int(x) for x in a.lengths.split(",")) * a.cpt * 1.1):
        text = text + "\n\n" + text
    rnd = random.Random(42)
    rows = []
    for L in [int(x) for x in a.lengths.split(",")]:
        for d in [float(x) for x in a.depths.split(",")]:
            nchar = int(L * a.cpt)
            off = rnd.randrange(0, len(text) - nchar - 1)
            doc = text[off:off + nchar]
            code = lambda: f"{rnd.choice(['amber','cobalt','violet','saffron','teal'])}-{rnd.choice(['falcon','otter','lynx','heron','badger'])}-{rnd.randrange(1000, 9999)}"
            keys = [code() for _ in range(3)]
            names = ["Project Kestrel", "Project Juniper", "Project Halcyon"]
            depths = [d, (d + 0.33) % 1.0, (d + 0.66) % 1.0]
            notes = [f"NOTE: The {NOUN} for {nm} is {k}." for nm, k in zip(names, keys)]
            if a.multihop:   # the asked project's note only names an alias; the alias's note, elsewhere, holds the code
                notes[0] = f"NOTE: {names[0]} uses the {NOUN} filed under the alias Bluewater-7."
                notes.append(f"NOTE: The {NOUN} filed under the alias Bluewater-7 is {keys[0]}.")
                depths.append((d + 0.5) % 1.0)
            for j in range(a.distractors):   # near misses: a revoked old code, and codes for look-alike names
                notes.append(f"NOTE: The old {NOUN} for {names[0]} was {code()}; it was revoked and is no longer valid."
                             if j % 2 == 0 else f"NOTE: The {NOUN} for {names[0]} II is {code()}.")
                depths.append(rnd.random())
            pieces = sorted(zip(depths, range(len(notes)), notes))
            out_doc, last = [], 0
            for dep, _, note in pieces:
                cut = int(dep * len(doc))
                cut = doc.rfind("\n", last, cut) if doc.rfind("\n", last, cut) > last else cut
                out_doc.append(doc[last:cut])
                out_doc.append(f"\n{note}\n")
                last = cut
            out_doc.append(doc[last:])
            nm, k = names[0], keys[0]   # ask for the needle inserted at depth d
            head = f"[run {a.tag or time.time_ns()}]\n<document>\n" + "".join(out_doc) + "\n</document>\n\n"
            asks = [(nm, k)] + ([(names[1], keys[1]), (names[2], keys[2])] if a.ask_all and not a.multihop else [])
            for qi, (qn, qk) in enumerate(asks):   # follow-ups share the document prefix (prompt cache)
                prompt = head + f"What is the {'current ' if a.distractors else ''}{NOUN} for {qn}? Reply with the code only."
                ans, tm, wall, fin, reas = ask(base, prompt, a.max_tokens)
                found = set(CODE.findall(ans.lower()))
                ok = qk in found and len(found) == 1
                exact = ans.strip().strip("`'\".").strip() == qk
                r = {"L": L, "depth": d, "q": qi, "ok": ok, "exact": exact, "ptok": tm.get("prompt_n"),
                     "cached": tm.get("cache_n"), "pp": round(tm.get("prompt_per_second") or 0, 1),
                     "tg": round(tm.get("predicted_per_second") or 0, 1), "tn": tm.get("predicted_n"), "wall": round(wall, 1),
                     "finish": fin, "reasoning_chars": len(reas), "ans": ans.strip()[:60], "want": qk,
                     "reasoning_tail": reas[-300:] if not ok else ""}
                rows.append(r)
                print(json.dumps(r), flush=True)
    acc = sum(r["ok"] for r in rows)
    summary = {"label": a.label, "acc": f"{acc}/{len(rows)}", "rows": rows}
    with open(a.out, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print("NEEDLE", a.label, f"{acc}/{len(rows)}", flush=True)
    sys.exit(0 if acc == len(rows) else 1)


if __name__ == "__main__":
    main()
