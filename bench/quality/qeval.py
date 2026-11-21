#!/usr/bin/env python3
"""qeval.py: run the graded items against one OpenAI-compatible endpoint, with the server's own default sampling.
Writes one JSON line per sample, auto-graded where possible (exact, code, ifeval)."""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
ITEMS = importlib.import_module(os.environ.get("QITEMS", "items")).ITEMS
from items import check_ifeval

WRONG = {"l01": ["ada", "bo", "cy", "di"], "l02": ["yes"], "l03": ["yes"], "l04": ["knave"]}


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def norm(s):
    s = s.lower().replace("*", "").replace("`", "")
    s = re.sub(r"[\"'“”‘’.,:;!?()\[\]]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def answer_line(text):
    lines = [l for l in text.splitlines() if re.search(r"answer\s*:", l, re.I)]
    if not lines: return None
    return re.split(r"answer\s*:", lines[-1], flags=re.I)[-1].strip()


def grade_exact(it, text):
    a = answer_line(text)
    if a is None: return False, "no ANSWER line"
    if "num" in it:
        s = re.sub(r"(?<=\d)[ ,  ](?=\d{3}\b)", "", a.replace("**", ""))
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return (m is not None and abs(float(m.group()) - it["num"]) < 1e-6), a
    n = " " + norm(a) + " "
    ok = any((" " + norm(x) + " ") in n for x in it["ans"])
    bad = any((" " + w + " ") in n for w in WRONG.get(it["id"], []))
    return ok and not bad, a


def grade_code(it, text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = blocks[-1] if blocks else text
    if f"def {it['fn']}" not in code:
        cands = [b for b in blocks if f"def {it['fn']}" in b]
        if not cands: return False, "no function"
        code = cands[-1]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code + "\n\n" + it["tests"].replace("; ", "\n") + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="x")
    ap.add_argument("--label", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = [it for it in ITEMS if not a.only or it["id"] in a.only.split(",")]
    with open(a.out, "a") as out:
        for s in range(a.samples):
            for k, it in enumerate(items):
                body = {"model": a.model, "messages": [{"role": "user", "content": it["prompt"]}],
                        "max_tokens": a.max_tokens, "seed": 1000 * s + k}
                t0 = time.time()
                try:
                    r = post(a.base, body)
                    msg = r["choices"][0]["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    fin = r["choices"][0].get("finish_reason")
                    usage = r.get("usage", {})
                    err = None
                except Exception as e:
                    content, reasoning, fin, usage, err = "", "", None, {}, str(e)[:200]
                dt = time.time() - t0
                ok, note = None, None
                if err is None:
                    if it["kind"] == "exact": ok, note = grade_exact(it, content)
                    elif it["kind"] == "code": ok, note = grade_code(it, content)
                    elif it["kind"] == "ifeval": ok = check_ifeval(it["check"], content)
                row = dict(label=a.label, id=it["id"], cat=it["cat"], kind=it["kind"], sample=s, ok=ok, note=note, err=err,
                           finish=fin, completion_tokens=usage.get("completion_tokens"), reasoning_chars=len(reasoning),
                           seconds=round(dt, 2), content=content)
                out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
                print(f"{a.label} s{s} {it['id']} ok={ok} {dt:.1f}s tok={usage.get('completion_tokens')} fin={fin} {note or err or ''}"[:200], flush=True)
    print("QEVAL_DONE", a.label, flush=True)


if __name__ == "__main__":
    main()
