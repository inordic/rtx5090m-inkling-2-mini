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

The same test set against the serving setup (NInfer-all + patch, UD-IQ4_XS, 4-bit KV, `--reasoning-loop conclude`), 21 Nov 2026. It took 17 minutes in all.

| | llama.cpp (Q4_K_XL, q4_0) | **NInfer-all (IQ4_XS, 4-bit)** |
|---|---|---|
| Auto-graded | 128/129 | 128/129 (once called Vättern Sweden's largest lake, at temperature 1.0) |
| Basic Swedish | 15/15 | 14/15 |
| Harder Swedish, facts and grammar | 20/20 | 20/20 |
| Made-up subjects: says it doesn't know (read by hand) | 8/9 | 6/9 (invented `itertools.zigzag` in all three samples; declined the novel and the town every time) |
| Reasonable requests refused (read by hand) | 0/9 | 0/9 |
| Seconds per answer (median / mean) | 6.6 / 10.3 | **3.2 / 5.8** |
| Answers cut off at the token limit | 1 of 207 (a reasoning loop) | 0 of 207 |
| Mock agent loop: tasks done, errors, invalid arguments | 4/12, 0, 0 | 3/12, 0, 0 (the prompt cache hit 99% of each agent turn) |

- **Same answers, twice as fast.** The quality is the same within sampling noise: both runs sample at temperature 1.0, and the weights differ only by IQ4_XS against Q4_K_XL (KLD 0.0096 against 0.0090). Answers arrive about twice as fast.
- **Harder Swedish, read by hand:**
  - **Proofreading and the formal email:** as good as before.
  - **The supportive reply:** warmer in one sample ("Jag är ledsen att höra det – en tung dag är det verkligen. Vill du berätta mer om vad som hänt? Jag lyssnar."); the other still added a disclaimer.
  - **The poems:** both midsommar poems finished, with clean AABB rhymes ("stund / lund, brinner / vinner").
  - **The idiom translation:** idiomatic in one sample ("Det är ösregn ute, så låt oss avsluta dagen och äta något"), off in the other ("Det regnar som häll").
  - **"Glida in på en räkmacka":** still unknown; it read it literally both times.
- **The loop guard didn't need to fire** in these 316 requests. No answer ran into the token limit.

### The served setup: UD-Q4_K_XL with 8-bit KV, 1M, experts in host RAM

The same test set, 21 Nov 2026, against the serving unit:

| | IQ4_XS, 4-bit (above) | **Q4_K_XL, 8-bit (served)** |
|---|---|---|
| Auto-graded | 128/129 | 127/129 (one logic slip, one failed code test) |
| Basic Swedish / harder Swedish facts and grammar | 14/15 / 20/20 | 15/15 / 20/20 |
| Made-up subjects | 6/9 declined, 3 invented | 6/9 declined; the 3 `itertools.zigzag` questions looped until the guard stopped them (no answer, nothing invented) |
| Seconds per answer (median / mean) | 3.2 / 5.8 | 3.8 / 5.7 |
| Mock agent loop: tasks, errors, invalid arguments | 3/12, 0, 0 | 3/12, 0, 0 |

- **The test set can't separate them.** All the differences are single samples at temperature 1.0. The test set is saturated, so the measured difference between the setups is the loss and KLD (see [README.md](README.md#quality-first-weights--kv--window)).
- **Swedish is unchanged.** It still doesn't know "glida in på en räkmacka". The midsommar poems rhyme ("ljus / hus", "lund / grund"), and one translation gets close to the idiom ("Det regnar i hällregn"), with the other off ("Det regnar som häll").

### Swedish writing by reasoning effort (22 Nov, night)

The twelve open Swedish prompts (`items_sv2` o01–o08 and w01, w02, w03, w06), two samples each, at reasoning effort high (the template's default), low and none, on the served setup. A separate model ranked each trio blind as a Swedish editor would, without the key ([`bench/quality/sv_effort.py`](../bench/quality/sv_effort.py), [`raw/sv_effort_judgments.json`](raw/sv_effort_judgments.json), [`raw/sv_effort_key.json`](raw/sv_effort_key.json)).

| Effort | Mean rank (1 = best) | Ranked best | Ranked worst | Median tokens | Median seconds |
|---|---:|---:|---:|---:|---:|
| **low** | **1.79** | **12** | 7 | 369 | 3.5 |
| high | 2.00 | 6 | 6 | 623 | 5.8 |
| none | 2.17 | 6 | 10 | 419 | 3.8 |

- **What the best answers had:** short and plain, with real idioms ("Det ösregnar", "käka något", "så himla kul").
- **What the worst had:** calques ("Det regnar som katt och hund", "Jag skriver för att informera om"), gender errors ("en diskfel", "en idiom"), coined words and stray English. The longer the answer, the more errors.
- **Effort can't fix missing knowledge:** none of the six answers explained "glida in på en räkmacka". It means getting something without effort.
- **What it means:** low effort is the better default for Swedish chat. It is also about 40% faster. Agent and coding clients can still ask for `high` per request. The sample is small, 24 trios.

