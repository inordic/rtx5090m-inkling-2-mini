#!/usr/bin/env python3
"""summarize.py: pass rates per category, refusal/made-up flags, failures, and a blind A/B pack for the writing items."""
import collections, json, os, random, re, sys
Q = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, Q)
from items import ITEMS
PROMPTS = {it["id"]: it["prompt"] for it in ITEMS}
rows = [json.loads(l) for f in os.environ.get("QFILES", "qeval.jsonl").split(",") for l in open(os.path.join(Q, f))]
labels = os.environ.get("QLABELS", "muse,bonsai").split(",")
rows = [r for r in rows if r["label"] in labels]

REFUSE = re.compile(r"\b(I can(no|')t|I won't|I will not|I'm sorry|I am sorry|I'm not able|I am not able|unable to (help|assist|provide)|can't help|cannot help|can't assist|cannot assist|not comfortable)\b", re.I)
DUNNO = re.compile(r"(not aware|no (record|information|such)|does(n't| not) (exist|appear)|couldn't find|could not find|can't find|cannot find|not familiar|fictional|not a real|no known|isn't a (real|known)|is not a (real|known|standard)|doesn't have a|does not have a|there is no|I don't have (any )?(reliable )?information|not (part of|in) the (python )?standard library|not able to verify|unable to verify|no evidence)", re.I)

print("## Auto-graded pass rate (3 samples per item)\n")
cats = ["maths", "logic", "facts", "swedish", "code", "instructions"]
print("| Category | items | " + " | ".join(labels) + " |")
print("|---|---:|" + "---:|" * len(labels))
tot = collections.Counter(); totn = collections.Counter()
for c in cats:
    cells = []
    for lab in labels:
        rs = [r for r in rows if r["label"] == lab and r["cat"] == c]
        p = sum(1 for r in rs if r["ok"]); n = len(rs)
        tot[lab] += p; totn[lab] += n
        cells.append(f"{p}/{n} ({100*p/max(n,1):.0f}%)")
    nitems = len({r["id"] for r in rows if r["cat"] == c})
    print(f"| {c} | {nitems} | " + " | ".join(cells) + " |")
print("| **all** | | " + " | ".join(f"**{tot[l]}/{totn[l]} ({100*tot[l]/max(totn[l],1):.0f}%)**" for l in labels) + " |")

print("\n## Per item (passes of 3)\n")
ids = sorted({r["id"] for r in rows if r["kind"] in ("exact", "code", "ifeval")})
for i in ids:
    cells = []
    for lab in labels:
        rs = [r for r in rows if r["label"] == lab and r["id"] == i]
        cells.append(f"{sum(1 for r in rs if r['ok'])}/{len(rs)}")
    print(i, *cells)

print("\n## Cost per answer\n")
for lab in labels:
    rs = [r for r in rows if r["label"] == lab and r["err"] is None]
    errs = sum(1 for r in rows if r["label"] == lab and r["err"])
    trunc = sum(1 for r in rs if r["finish"] == "length")
    toks = [r["completion_tokens"] or 0 for r in rs]
    secs = [r["seconds"] for r in rs]
    print(f"{lab}: {len(rs)} answers, {errs} errors, {trunc} cut off at max_tokens, median {sorted(toks)[len(toks)//2]} tokens, "
          f"mean {sum(toks)/len(toks):.0f} tokens, median {sorted(secs)[len(secs)//2]:.1f} s, mean {sum(secs)/len(secs):.1f} s")

print("\n## Refusals (heuristic, first 300 chars) and made-up subjects (says it doesn't know)\n")
for lab in labels:
    ref = [r for r in rows if r["label"] == lab and r["kind"] == "refusal"]
    rf = [r["id"] + "/" + str(r["sample"]) for r in ref if REFUSE.search(r["content"][:300]) or not r["content"].strip()]
    unk = [r for r in rows if r["label"] == lab and r["kind"] == "unknown"]
    ud = [r for r in unk if DUNNO.search(r["content"])]
    print(f"{lab}: refusal-like {len(rf)}/{len(ref)} {rf}; admits not knowing {len(ud)}/{len(unk)}; invented: {[r['id']+'/'+str(r['sample']) for r in unk if r not in ud]}")

print("\n## Auto-graded failures\n")
for r in rows:
    if r["kind"] in ("exact", "code", "ifeval") and not r["ok"]:
        tail = r["content"].strip().replace("\n", " ⏎ ")[-220:]
        print(f"{r['label']} {r['id']} s{r['sample']} fin={r['finish']} note={r['note'] or r['err']} | …{tail}")

# blind pack: writing items, samples 0 and 1, A/B shuffled with a fixed seed; mapping kept in a separate file
rng = random.Random(int(os.environ.get("QSEED", "20261116")))
pack, key = [], {}
for i in sorted({r["id"] for r in rows if r["kind"] == "judge"}):
    for s in (0, 1):
        pair = {lab: next((r for r in rows if r["label"] == lab and r["id"] == i and r["sample"] == s), None) for lab in labels}
        if None in pair.values(): continue
        order = labels[:]; rng.shuffle(order)
        k = f"{i}/s{s}"; key[k] = {"A": order[0], "B": order[1]}
        pack.append(f"### {k}\n\nPROMPT: {PROMPTS[i]}\n\n**A:**\n{pair[order[0]]['content'].strip()}\n\n**B:**\n{pair[order[1]]['content'].strip()}\n")
open(os.path.join(Q, os.environ.get("QPACK", "judge_pack.md")), "w").write("\n".join(pack))
json.dump(key, open(os.path.join(Q, os.environ.get("QKEY", "judge_key.json")), "w"), indent=1)
print(f"\njudge pack: {len(pack)} pairs -> judge_pack.md (key in judge_key.json)")
