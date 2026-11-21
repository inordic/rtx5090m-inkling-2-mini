#!/usr/bin/env python3
"""vision_test.py: a generated PNG (no PIL) through the OpenAI image_url path; checks the answer names the
colours and the count. Usage: vision_test.py [--base http://127.0.0.1:8080] [--model inkling2-mini]"""
import argparse, base64, json, struct, sys, time, urllib.request, zlib


def png(w, h, pixel):
    raw = b"".join(b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(w)) for y in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def scene(x, y):
    # white background; a red square top-left, a blue square top-right, a green square bottom-centre
    if 40 <= x < 140 and 40 <= y < 140: return (220, 30, 30)
    if 260 <= x < 360 and 40 <= y < 140: return (30, 60, 220)
    if 150 <= x < 250 and 180 <= y < 280: return (30, 170, 60)
    return (255, 255, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="inkling2-mini")
    a = ap.parse_args()
    img = base64.b64encode(png(400, 320, scene)).decode()
    body = {"model": a.model, "max_tokens": 4096,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "How many coloured squares are in this picture, and what colour is each one and where is it? Answer briefly."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}]}
    t = time.time()
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    text = (d["choices"][0]["message"].get("content") or "").lower()
    ok = all(c in text for c in ("red", "blue", "green")) and ("three" in text or "3" in text)
    print(json.dumps({"ok": ok, "seconds": round(time.time() - t, 1), "answer": text[:400],
                      "prompt_tokens": d.get("usage", {}).get("prompt_tokens")}, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
