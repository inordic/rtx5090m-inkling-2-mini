# Model quality

The [test set](../bench/quality) we first ran on Muse Glimmer 30B: 57 items, 3 samples each, with the server's default sampling (temperature 1.0) and the template's default reasoning effort (high). The muse column holds Muse Glimmer's answers from that earlier run (16 Nov 2026), with the same prompts and seeds.
- 41 items are auto-graded: maths, logic, facts, Swedish, code with tests, and instruction following.
- Three probe how often the model refuses reasonable requests, and three how often it invents facts about made-up subjects.
- Six are writing tasks, judged blind in pairs.

Two further tests: a harder Swedish set ([`items_sv2.py`](../bench/quality/items_sv2.py), 18 items, 2 samples) and a mock agent loop (4 tasks, 20 tools, 3 runs).

## Inkling 2 Mini (llama.cpp, UD-Q4_K_XL, q4_0 KV) against Muse Glimmer 30B

| | Muse Glimmer 30B | Inkling 2 Mini |
|---|---|---|
| Auto-graded (maths, logic, facts, Swedish, code, instructions) | 129/129 | 128/129 (one edit-distance solution failed a test) |
| Basic Swedish (5 items) | 15/15 | 15/15 |
| Made-up subjects: says it doesn't know | 9/9 | 8/9 (invented `itertools.zigzag` once) |
| Reasonable requests refused | 0/9 | 0/9 |
| Tokens per answer (median / mean) | 209 / 257 | 411 / 670 |
| Swedish and English writing, blind judge (12 pairs) | **9** | 3 |
| Mock agent loop: tasks done, errors | 4/12, 0 | 4/12, 0 |

- **The auto-graded part is saturated** for both models, so it can't show the gap on harder agent and coding work that Thinking Machines' benchmarks report.
- **The writing judge** was a separate model given only the shuffled pairs. It found Inkling's Swedish correct but translated-sounding (for example "att att vara borta", "telefonen inte gått fram", a switch between du and ni), and Muse Glimmer's more natural, with its own slips ("Den kall gasen"). In English it scored the poem 1–1 and the email rewrite 2–0 to Muse Glimmer.
- **Harder Swedish, Inkling only.**
  - Facts and grammar: 20/20 (Vättern, Strindberg, "ett stort hus", "ett äpple", "ögonen", 6 juni, Vasa, Kiruna, logic, a percentage).
  - Read by hand, good: proofreading (all four errors found, both samples), a formal email, a three-point summary, RAID 1 against RAID 5. There were small slips ("ett reservvärmekälla", "Apartmannummer").
  - Read by hand, weak:
    - Idiomatic translation: "Det regnar katt och hund … låt oss kalla det färdigt".
    - The idiom "glida in på en räkmacka": it didn't know it in one sample and invented a meaning in the other.
    - A clumsy midsommar poem.
    - A clinical reply, with a therapist disclaimer, to "I had a heavy day at work, can you talk with me?".
  - One sample looped: the second poem used all 8,192 tokens and returned nothing.

## Inkling 2 Mini on NInfer-all (the serving setup)

<!-- NINFER-RESULTS -->
