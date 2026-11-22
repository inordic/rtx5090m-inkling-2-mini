# 6. Swedish quality of Inkling 2 Mini: evidence, evals, settings, fine-tuning, alternatives

Night run 2, 21–22 Nov 2026. Sources were read on 21 Nov 2026. Anything marked **GUESS** is my inference, not a sourced fact.

The starting point is our own tests (`bench/quality/RESULTS.md`):
- Facts and grammar are correct: 20/20 on the sv2 set, and proofreading is perfect.
- The writing sounds translated: "Det regnar katt och hund"; "glida in på en räkmacka" unknown or invented.
- Supportive replies are clinical and add therapist disclaimers.
- A blind judge preferred Muse Glimmer 9 to 3.

## 0. Bottom line

- **No public Swedish scores exist** for Inkling 2 Mini or Muse Glimmer on EuroEval or any other Nordic board.
  - Inkling 2 Mini was released yesterday.
  - EuroEval evaluation requests for Inkling (#2018), Inkling-NVFP4 (#2019), Inkling-Small (#2112) and Muse Glimmer (#2135) are all still open.
- **Thinking Machines (TM) says the weakness itself.**
  - Model card: "Output quality can be lower outside English" and "In testing in Chinese we observed clipped phrasing and mixed languages".
  - Blog: "not the strongest small model for multi-turn chat" (MultiChallenge 50.0%, behind Qwen3.8-27B).
  - The card has no multilingual benchmark and no writing or chat benchmark.
  - Our finding (correct but translationese) fits this.
- **No source shows that reasoning effort, temperature or a "write natural Swedish" system prompt fixes translationese.**
  - The closest evidence:
    - High temperature raises language confusion.
    - Reasoning models think in English.
    - Prompted *rewriting* reduces translationese in MT.
  - So these must be measured on our side. A one-hour matrix is in §6.
- **Fine-tuning is cheap on Tinker, but the data is the real risk.**
  - Tinker trains Inkling 2 Mini with LoRA at $0.75 per million training tokens.
  - Kunz 2026 shows that instruction tuning on *machine-translated* Swedish **erodes** idiomatic preference. Most public Swedish SFT sets are translated.
  - So use native-written data and translationese-targeted DPO.
- **Practical fix without training:** keep the companion and Swedish chat traffic on a Swedish-strong model, and keep Inkling for agent and long-context work.
  - The Swedish-strong options are Muse Glimmer, which won our blind test, or the Gemma 4 family, which is the best open family on EuroEval-sv at ≤32B and is already built on another container.
  - The catch is that the shared 24 GB GPU holds only one of them at a time.

---

## 1. Leaderboards

### 1.1 EuroEval (formerly ScandEval), Swedish

- **Board:** https://euroeval.com/leaderboards/Monolingual/swedish/
  - The page is a JS app. The data comes from the bundle module `swedish_generative-*.js`, pulled 21 Nov 22:15 UTC: 504 rows.
  - Repo: https://github.com/EuroEval/EuroEval
- **Official Swedish generative tasks** (`src/euroeval/dataset_configs/swedish.py`, docs `src/frontend/md/datasets/swedish.md`):

| Task | What it measures | Metric |
|---|---|---|
| SweReC | sentiment | MCC / macro-F1 |
| SUC3 | NER | micro-F1 |
| ScaLA-sv | linguistic acceptability, from corrupted UD sentences | MCC |
| MultiWikiQA-sv | reading comprehension | F1 / EM |
| SweDN | summarisation | now chrF3++ / chrF4++ (`tasks.py`) |
| Skolprov | högskoleprov-style knowledge | MCC |
| SwedishFacts | Sweden-specific facts | |
| Winogrande-sv | common sense | MCC |

- **Also configured:** MultiIFEval-sv, ValEU-sv, ZebraPuzzle-sv, RAGTruth-sv, MultiBFCL-sv (tool calling) and translation WMT24++ en↔sv / FLORES en↔sv (chrF).
- **Nothing on the board measures idiomaticity, tone or naturalness.**
  - ScaLA-sv is the closest, but it is grammaticality, which Inkling already handles.
  - The FAQ mentions a separate "Chat" ranking. No Swedish chat CSV exists in the bundle.
- **Ranking:** the rank score is lower = better, and 1 = tied with the best. The table shows the first metric. "(val)" means validation split only.

| Model (open unless noted) | Params | Rank | ScaLA-sv | SweDN | Skolprov | SwedishFacts | Winogrande-sv |
|---|---|---|---|---|---|---|---|
| gpt-6.2-astra (closed, reference #1) | ? | 1.25 | 79.8 | 38.7 | 85.9 | 91.3 | 94.1 |
| gemini-3.7-flash (closed) | ? | 1.29 | 80.8 | 37.6 | 81.6 | 95.0 | 86.1 |
| Qwen/Qwen3.6-27B-FP8 | 27.8B dense | 1.58 | 64.0 | 37.3 | 81.8 | 35.1 | 80.5 |
| Qwen/Qwen3.8-27B | 27.8B dense | 1.60 | 67.0 | 38.1 | 78.6 | 23.7 | 75.3 |
| **google/gemma-4-31B-it** | 31.3B dense | **1.64** | **71.4** | 39.6 | 58.0 | 36.6 | 64.7 |
| NbAiLab/borealis2-31b-preview (Gemma 4 31B + Nordic CPT/SFT) | 31.3B | 1.66 | 64.7 | **40.9** | 50.7 | 28.7 | 64.1 |
| claude-sonnet-4-6 (closed) | ? | 1.66 | 71.3 | 36.5 | 53.3 | 61.5 | 67.1 |
| Qwen/Qwen3.5-35B-A3B-FP8 | 35B MoE A3B | 1.69 | 66.0 | 38.4 | 82.2 | 22.5 | 77.9 |
| mistralai/Mistral-Small-3.2-24B-2506 | 24B | 1.83 | 61.3 | 37.2 | 61.8 | 34.2 | 50.0 |
| **google/gemma-4-26B-A4B-it** | 26B MoE A4B | 1.81 | 63.5 | 39.1 | 50.3 | **41.3** | 45.7 |
| NbAiLab/borealis2-26b-a4b-preview | 26B A4B | 1.87 | 49.6 | 40.3 | 54.0 | 34.6 | 41.0 |
| google/gemma-4-12B-it | 12B | 1.85 | 59.8 | 38.7 | 45.6 | 32.9 | 47.3 |
| nvidia Nemotron-3-Nano-30B-A3B | 31.6B | 1.97 | 53.0 | 33.4 | 72.9 | 33.4 | 52.0 |
| openai/gpt-oss-20b (medium) | 20.9B | 2.06 | 52.4 | 34.5 | 74.9 | 23.9 | 40.6 |
| AI-Sweden-Models/Llama-3-8B-instruct | 8B | 2.14 | 48.8 | 38.9 | 26.4 | 33.1 | 25.3 |
| utter-project/EuroLLM-22B-Instruct-2512 | 22.6B | 2.32 | 61.9 | 37.8 | 50.1 | 30.5 | 29.9 |
| mistralai/Ministral-3-14B-Instruct-2512 | 13.9B | 2.23 | 49.7 | 35.8 | 50.7 | 27.9 | 39.8 |

- **Reading the table:**
  - Qwen ranks high on reasoning and knowledge-MC (Skolprov, Winogrande) but knows little Sweden-specific (SwedishFacts 22–35).
  - Gemma 4 leads open ≤32B on grammar (ScaLA) and summarisation, and Gemma 4 26B-A4B has the best open SwedishFacts.
  - **GUESS:** for idiomatic, culturally grounded Swedish, the Gemma 4 family is the best open bet at this size. OpenEuroLLM also chose Gemma-4-31B-it to *write* its native Swedish SFT data (§4.1).
- **Nordic-specific models:**
  - **AI Sweden** has no GPT-SW3 successor. The org only re-uploaded GPT-SW3 GGUFs in June 2026. GPT-SW3 is near the bottom (instruct 1.3B rank 40). Its best LLM on the board is still Llama-3-8B-instruct (2024).
  - **LumiOpen** Viking-13B/33B and Poro-2-70B only have old NLU rows.
  - **Borealis 2** (National Library of Norway, Aug–Sep 2026) is Gemma 4 + "aurora" CPT. Its data is 24.3B words Bokmål, 11.1B Nynorsk and only 2.47B Swedish words of 47.6B (https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview). **GUESS:** risk of Norwegianisms in Swedish.
  - DFM-Mimir (Danish, 1.8B) is too small.
- **Inkling / Muse:** neither is on any EuroEval board (Swedish, Scandinavian, all-models). The requests are https://github.com/EuroEval/EuroEval/issues/2018, /2019, /2112 and /2135.

### 1.2 Other Nordic boards and human preference

- **No live Swedish or Scandinavian human-preference arena** was found for 2026.
  - The 2024 "Swedish Chatbot Arena" (Moell, https://arxiv.org/abs/2405.14006) never published a leaderboard that I could find.
- **SweSAT-1.0** (NoDaLiDa 2025, https://aclanthology.org/2025.nodalida-1.36): verbal and quantitative reasoning from the university entrance exam. Not fluency.
- **Swedish Medical LLM Benchmark** (Frontiers AI 2025): domain-specific.
- **Superlim** (Språkbanken, https://spraakbanken.gu.se/en/resources/superlim): NLU suite (SweWiC, SweNLI, DaLAJ, SweFAQ, SweSAT synonyms …). Not generation.

---

## 2. Swedish eval sets we can run locally against the OpenAI-compatible endpoint (< 1 h)

Endpoint: `http://<host>:8080/v1`, model `inkling2-mini`, no API key, `reasoning_effort` per request.

### 2.1 Directly about our failure mode (idioms and translationese): run these first

| Set | Size | Link | How to run | Scoring |
|---|---|---|---|---|
| **liu-nlp/swedish-idioms** (Kunz 2026, TACL) | 478 idioms; `Challenge Set`="x" marks idioms with no EN/DE counterpart | https://huggingface.co/datasets/liu-nlp/swedish-idioms, code https://github.com/jekunz/idiomatic-language | (a) **Generative:** the `Question (Generative Setup)` column, e.g. "Vilka djur anar man i mossen …?" → expected "Ugglor". (b) **Forced choice:** show `Positive`/`Negative (Minimal Pairs Setup)` as A/B, randomised. (c) Minimal-pair log-prob, as in the paper, if the engine exposes prompt logprobs | (a) Normalised exact match or lemma-contains; LLM judge for synonyms. (b) Accuracy, swap order and average. (c) Mean per-token logprob, lower PPL wins |
| **liu-nlp/translationese-opensubtitles** (Kunz, Jarochenko, Bollmann 2026) | 600 EN→SV subtitle lines with `swedish_opus` (MT), `swedish_human` (idiomatic fix), `swedish_gpt`, `error_tags`, `context` | https://huggingface.co/datasets/liu-nlp/translationese-opensubtitles, https://github.com/jekunz/translationese, paper https://arxiv.org/abs/2603.08450 | (a) A/B: which is more natural Swedish, human vs opus, randomised. (b) Generative: translate `english_source` with `context` | (a) Accuracy. In the paper even Gemma-12B-it prefers the human line only 58% (log-prob). (b) Pairwise LLM judge vs `swedish_human`, or count error-tag categories |
| **Own companion/tone set** (extend `bench/quality/items_sv2.py`) | 25–40 prompts: tung dag, tröst, grattis, smalltalk, sms to a friend, explain an idiom, rewrite stiff text into everyday Swedish, du-tilltal | local | Generate 2 samples per config | Blind pairwise judge vs stored Muse answers (existing `judge_pack` harness), plus a 1–5 rubric (§2.3) |

- **What the Kunz papers found:**
  - Idiomatic competence "emerges more slowly than other linguistic abilities".
  - Instruction tuning on machine-translated Swedish (OpenHermes-sv) lowered idiom accuracy:
    - AI Sweden Llama: 94.1 → 88.9.
    - SmolLM continued-pretrain: 81.8 → 68.4.
    - Translationese preference fell to chance.
  - See https://arxiv.org/abs/2602.03484.
- **Minimal-pair log-probs on our engines (GUESS):**
  - llama-server's OpenAI API gives logprobs only for *generated* tokens, so a prompt-logprob scorer needs vLLM `prompt_logprobs`, a small llama.cpp tool (or `llama-perplexity` multiple-choice mode with a converted task file), or NInfer's `ninfer-perplexity`.
  - Skip this tonight: generative + forced choice cover recall and recognition.

### 2.2 EuroEval's Swedish suite against our server

- **Package:** `pip install euroeval` (18.4.0). Docs: https://euroeval.com/python-package (source `src/frontend/md/python-package.md`).
- **Command:**
  ```
  euroeval --model inkling2-mini --api-base http://<host>:8080/v1 --generative-type reasoning \
           --language sv --evaluate-val-split --num-iterations 1 \
           --dataset scala-sv --dataset swedn --dataset skolprov --dataset swedish-facts \
           --dataset winogrande-sv --dataset wmt24pp-en-sv
  ```
  - The flags `--api-base`, `--generative-type reasoning`, `--evaluate-val-split` and `--num-iterations` are in `cli.py`.
  - The default is 10 iterations, so set 1 for a quick look. Then rows are not comparable to the "± CI" on the board, only roughly comparable to its "(val)" rows.
  - Val sizes: ScaLA 256, SweDN 256, Skolprov 32, SwedishFacts 64, Winogrande 128, WMT24++ 128.
- **Cost (GUESS):** ~860 requests. That is 15–30 min at low effort and 1.5 h+ at high effort (6.6 s median per answer).
  - EuroEval cannot pass `reasoning_effort` for a custom endpoint, so put a LiteLLM proxy alias in front, e.g. `inkling2-mini-low` with `reasoning_effort: low`. GUESS on the exact LiteLLM key.
  - Or start the engine with a default effort.
- **Value:** it gives a number comparable to Gemma 4 / Qwen on the board, but it will **not** see the idiom or tone problem. Worth one run at low effort for positioning, not for tuning.

### 2.3 Scoring open-ended Swedish: LLM-as-judge

- **Judges:**
  - Best: a frontier judge (Claude or GPT-6 class). On EuroEval-sv, gpt-6.2 and gemini-3.7-flash lead.
  - Open alternative: **M-Prometheus** 3B/7B/14B (Unbabel 2025, https://arxiv.org/abs/2504.04953, https://huggingface.co/Unbabel/M-Prometheus-7B). It does direct assessment and pairwise, and is trained on natively multilingual (not translated) feedback.
  - CE-Judge "checklist engineering" (https://arxiv.org/abs/2507.06774) is a training-free multilingual rubric approach.
- **Biases to design against:**
  - Pairwise judges favour English answers, and the answer's language matters more than the question's (https://arxiv.org/abs/2601.13649).
  - Position bias: present both orders and average.
- **Rubric I propose** (1–5 each, Swedish instructions to the judge):
  1. *Idiomatik:* no calques or anglicisms, natural set phrases.
  2. *Register:* consistent du/ni, everyday tone where asked.
  3. *Värme/ton:* warm without clinical boilerplate or disclaimers unless risk is present.
  4. *Korrekthet* (facts and grammar).
  5. *Koncishet.*
  - Plus an overall pairwise preference vs Muse Glimmer's stored answer.
  - Ask the judge to **quote** each unnatural phrase. The count of quoted phrases per 100 words is a cheap translationese metric to track across configs. GUESS, but it is objective enough to compare configs.

### 2.4 Others (not about fluency; for completeness)

- **liu-nlp/swedish-facts-v1:** 1,292 Sweden-specific QA, Swedish+English, https://huggingface.co/datasets/liu-nlp/swedish-facts-v1, paper https://arxiv.org/abs/2510.21360.
- **Ekgren/swedish_skolprov:** https://huggingface.co/datasets/Ekgren/swedish_skolprov
- **ScandiQA-sv, MultiLoKo-sv** (local knowledge) and **IFEval-sv:** EuroEval "unofficial" datasets.
- **SweDN:** summaries, chrF.

---

## 3. Do settings help? Evidence for reasoning effort, sampling and a light system prompt

**No study found measures translationese or naturalness as a function of reasoning effort.** The relevant evidence follows.

- **Reasoning models think in English.**
  - LRMs default to English or Chinese reasoning regardless of input language. Forcing the user's language in the trace improves readability but "reduce[s] answer accuracy".
  - 100 post-training examples reduce the mismatch.
  - Sources: Qi et al., EMNLP Findings 2025, https://arxiv.org/abs/2505.22888; "Language Matters", https://arxiv.org/abs/2505.17407; "Reasoning Lingua Franca", https://arxiv.org/abs/2510.20647; "Budget Alignment" (ICLR 2026), https://huggingface.co/blog/shanchen/mcot-rl.
  - English-hub thinking helps reasoning tasks, while non-hub-language thinking helps cultural and safety tasks ("Language Matters", 2505.17407; attribution from the search snippet, not re-read).
  - **GUESS (main hypothesis):** at high effort, Inkling plans the answer in English and then renders it in Swedish. That is exactly the translationese pattern. Lower effort (none/low) or "think in Swedish" should give more native phrasing for *conversational* turns, at little cost since those turns need no reasoning. **Test it (§6).**
- **Temperature.**
  - Marchisio et al., EMNLP 2024 (https://arxiv.org/abs/2406.20052): "high sampling temperatures" aggravate language confusion. In the Command R ablation, T=1 gave only 83.5% word-level pass rate on average. Nucleus (top-p) size had a weaker effect. Few-shot prompting, multilingual SFT and preference tuning mitigate it.
  - Inkling's official default is **T=1.0, top_p=1.0, top_k=0, min_p=0** (TM generation_config / Unsloth). That is an untruncated tail, which is where stray anglicisms and odd words live (GUESS).
  - Muse Glimmer's card recommends T=1.0, top_p=0.95, top_k=64.
  - Test top_p 0.95 / min_p 0.05 and T 0.7.
- **Creative writing vs thinking.** Matched pairs show tiny gaps, e.g. HelloBench Qwen3-30B-A3B thinking 80.4 vs 79.8 non-thinking. So high effort buys nothing measurable for writing (weak evidence, English).
- **System prompt / rewrite.**
  - No direct evidence that "Svara på naturlig svenska" changes naturalness.
  - Evidence that a **separate rewrite/refine pass** works: iterative LLM refinement reduces translationese, and native speakers preferred refined outputs for fluency (Chen et al., EAMT 2024, https://arxiv.org/abs/2306.03856).
  - Lost in Literalism (ACL 2025, https://arxiv.org/abs/2503.04369): translationese comes from SFT bias, is in more than 40% of GPT-4 translations, and polishing references / filtering unnatural data reduce it. Code: https://github.com/yafuly/LLM_Translationese.
  - Valentini et al., COLM 2026 (https://arxiv.org/abs/2608.17399): translationese is present in LLM generations in all languages and is elevated in non-English.
- **Quantization.** It is not a plausible cause here. The experts are native NVFP4 and bit-exact in UD-Q4_K_XL, and the measured KLD vs Q8 is at the noise floor. Marchisio et al. 2024 (https://arxiv.org/abs/2407.03211) found that quantization hurts non-Latin scripts most, and that human evaluations show bigger drops than automatic metrics.
- **Model card.** "Setting reasoning effort to its minimum does not fully disable reasoning". Loops need output caps.

---

## 4. Fine-tuning

### 4.1 Swedish data. Licences ignored; native vs translated noted, because translated data hurts idioms (Kunz 2026)

**Native-written or localized (preferred):**

| Dataset | Size | Notes |
|---|---|---|
| openeurollm/EuroMultiSynth-Instruct, config `sv` | 104,862 single-turn | Written **natively** in Swedish by Gemma-4-31B-it, judged ≥7/10 by Qwen3.6-27B, deduplicated. https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct |
| jonasaise/dpo-swedish-interpreted | 14,986 DPO pairs | Chosen = localized, idiomatic Swedish. **Rejected = deliberate translationese / Swenglish / US-centric**. From UltraFeedback, made with kimi-k3. Exactly our failure mode. https://huggingface.co/datasets/jonasaise/dpo-swedish-interpreted |
| nicher92/magpie_llama70b_260k_filtered_swedish (also 200k, 100k) | 265,912 | Magpie, native-generated by Llama-3.3-70B, ArmoRM-filtered. Older generator, so Swedish quality is medium (GUESS). |
| matsten/Magpie-Llama-3.3-70B-Instruct-Swedish-SFT-20K | 20K | Gated / auth needed |
| jonasaise/kimi-kr-synth-sv | 382 | Swedish reasoning traces + answers (Kimi-K3) |
| openeurollm/reasoning-traces-multilingual | 3,102 (30+ languages) | Native-language traces pilot |
| skvarre/swedish-instruct-data-chatgpt4 | small | Synthetic |
| OASST1/OASST2 Swedish subset (e.g. golden-eaglet/oasst1-multilingual-conversations) | small | **Human-written** chats. GUESS: a few hundred Swedish messages |
| jbe/flashback-samhalle-8k | 150,000 rows (threads, ShareGPT format) | Real colloquial Swedish from the Flashback forum. Style source, not assistant behaviour |
| alexandrainst/scandi-reddit | multi-GB, needs an sv filter | Colloquial Reddit comments, fastText-filtered da/sv/no/is |
| FineWeb-2 `swe_Latn`, HPLT 3.0 sv | huge | For continued pretraining only, which is not a LoRA job |

**Translated (avoid for style, OK for skills):**
- timpal0l/OpenHermes-2.5-sv (seamless-m4t). Kunz used it and saw idiom erosion.
- AI-Sweden-Models/Dolci-Instruct-SFT-translated (494,841, Gemma-3-27B translation).
- openeurollm/Dolci-Instruct-SFT-translated(-decontaminated), Dolci-Instruct-DPO-translated and Dolci-Think-SFT-translated (sv reasoning traces).
- birgermoell/openeurollm-reasoning-instruct-v1 (1.16M mix; target-language traces for 12 languages including sv).
- saillab/alpaca_swedish_taco, jeremycochoy/Alpaca-Lora-GPT4-Swedish, neph1/Alpaca-Lora-GPT4-Swedish-Refined, neph1/truthy-dpo-v0.1-swe, tellarin-ai/ntx_llm_inst_swedish.

**Best data, which we can make ourselves (GUESS but standard):**
- Take Inkling's *own* Swedish answers to 1–3K realistic prompts as **rejected**.
- Rewrite each one with a Swedish-strong model (Muse Glimmer locally, or a frontier model) as **chosen**. Keep content, fix idiom and tone, and drop disclaimers.
- Train DPO on these pairs plus jonasaise/dpo-swedish-interpreted.
- On-policy negatives target exactly this model's habits.
- Keep liu-nlp idiom/translationese sets **out** of training (they are eval).

### 4.2 Can we train Inkling 2 Mini at all? Frameworks

- **Tinker (TM's hosted LoRA service)** lists Inkling 2 Mini (https://tinker-docs.thinkingmachines.ai/tinker/models/):

  | Variant | Prefill | Sample | Train |
  |---|---|---|---|
  | 64K train / 1M sample | $0.15/M ($0.015 cached) | $0.50/M | **$0.75/M** |
  | 256K train | | | $1.50/M |

  - LoRA only. `LoraConfig` has `rank`, `train_attn`, `train_mlp` (incl. MoE) and `train_unembed` (https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/loraconfig/).
  - Export: `weights.download` → `weights.build_hf_model` (merge), or a PEFT adapter (https://tinker-docs.thinkingmachines.ai/cookbook/deployment/export-hf/). The example is Qwen. Nothing is said about NVFP4: the only quantize option is `experts-fp8` for vLLM.
  - **Big advantage:** we can evaluate the adapter with Tinker's sampler (same eval scripts) before downloading anything.
  - **Inkling 2 Small** is also on Tinker ($1.00/M sample). GUESS: it shares the tokenizer, which would allow TM-style on-policy distillation Small→Mini on Swedish prompts, if Small's Swedish is clearly better. Test Small's Swedish on Tinker first, for a few dollars.
- **Cost example (GUESS):**
  - 10K conversations × ~1K tokens × 2 epochs = 20M tokens ≈ **$15** of training, plus sampling for eval of a few dollars.
  - DPO doubles the forward work.
- **Other frameworks:**
  - The TM blog names RL support in **SkyRL, Miles and NVIDIA NeMo AutoModel**.
  - NeMo AutoModel has Inkling-2-Mini recipes: full SFT, LoRA (rank 8, alpha 32 on attention + routed experts), and 128K packed SFT. They use **1 node × 4 GB200**, with peak about 44 GiB/GPU for LoRA. The loader "dequantizes the NVFP4 and MXFP8 expert weights", and experts train in BF16. https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini
  - transformers support is PR #51050 (open). Unsloth's Inkling page covers inference only, with no training docs as of 21 Nov.
- **One 24 GB GPU locally: GUESS, not supported today.**
  - Params are hidden 2304, 24 layers, 128 experts × 1152.
  - Experts ≈ 24.5B params: 13.8 GB in NVFP4, 49 GB in BF16. The rest is ≈ 1.4–1.8B (attention ~0.45B, embeddings and LM head ~0.9B).
  - Attention-only QLoRA with frozen NVFP4 experts would be ≈ 17 GB of weights + ~1 GB of activations at 4K tokens. That assumes checkpointing per layer visit (48 visits × 2304 × 2 B ≈ 0.22 MB/token) and a chunked CE over the 201K vocab: an unchunked fp32 logits tensor at 4K is 3.3 GB. So it fits on paper.
  - But no framework found does NVFP4 grouped-GEMM forward/backward with frozen experts on SM120.
  - LoRA on *all* 128 experts at rank 32 is ≈ 1B trainable params. With Adam that needs >10 GB of state, so it does not fit.
  - The looped core means each shared layer gets gradients from 3 passes. That is fine for LoRA, but it triples activation memory for layers 6–17.
- **Renting (GUESS):** one H200 141 GB or B200 holds the BF16 model (52 GB) + LoRA + activations at 4–8K, with NeMo AutoModel or transformers+PEFT once #51050 lands. That is a few GPU-hours, but Tinker is cheaper and needs no setup.

### 4.3 Getting a tuned model back into our engines: the hard part

- **Option A, attention-only LoRA** (`train_mlp=False`):
  - Merge only the attention deltas into the original checkpoint. The **NVFP4 experts stay bit-exact**, then run the same Unsloth GGUF / NInfer conversion.
  - Cost: TM's own "LoRA Without Regret" (https://thinkingmachines.ai/blog/lora/) finds attention-only LoRA "underperforms even when we match the number of trainable parameters". Style may still move, since tone is a small change (GUESS).
- **Option B, all-linear LoRA:**
  - Merge to BF16, then re-quantize the experts to NVFP4 with our GPTQ NVFP4 quantizer (built for Muse Glimmer: hybrid KLD 0.053) or NVIDIA ModelOpt. Then make a new GGUF/NInfer file.
  - That loses the "native NVFP4" advantage. Measure KLD on English and agent text, and rerun the agent and picture tests.
- **Option C, runtime LoRA** (llama.cpp `--lora`): GUESS, untested for `inkling2` (looped shared layers, 3D expert tensors). NInfer LoRA support is unknown.
- **Order:** A/B on Tinker (eval via Tinker sampling) → pick → convert → our eval + regression (agent, picture, needle, qeval).

---

## 5. Practical alternatives without training

1. **Route by use, not per token.**
   - Swedish companion and chat (a companion assistant, the owner's everyday chat) goes to a Swedish-strong model.
   - Agentic, long-context and code goes to Inkling: it wins LongBench v2, MRCR and SWE-bench-Multilingual, but TM says it is not the strongest for multi-turn chat.
   - **Constraint:** one GPU, 24 GB. Inkling uses 23.6 GB, so Muse, Gemma 4 and Inkling cannot be co-resident. Per-turn routing needs a second GPU host or engine swapping, which takes 8 s warm and up to 2–3 min cold.
2. **Per-turn routing, if a second host exists:**
   - Language ID with `lingua-py` or GlotLID: fastText lid.176 confuses sv/no/da on short turns (GUESS).
   - Plus "no tools in request" → Swedish model; else Inkling.
   - Can be done as a LiteLLM pre-call hook or a tiny proxy (GUESS on the LiteLLM mechanism).
3. **Rewrite pass:**
   - Inkling answers, then a second call (`reasoning_effort: none`, T 0.7) rewrites into natural everyday Swedish, keeping facts.
   - Self-refinement works for MT translationese (EAMT 2024), and Inkling *recognises* errors well (proofreading perfect).
   - Costs one extra short call (~1–2 s at none effort). It needs no extra GPU, so it is **testable tonight**.
   - Risk: content drift. Check facts with a judge.
   - A different, Swedish-strong rewriter would be better but needs memory we don't have on this GPU.
4. **Strongest small/open models for idiomatic Swedish today** (evidence is indirect, since no benchmark scores idioms at scale):
   - **Muse Glimmer 30B:** our blind judge, 9:3 vs Inkling. Not on EuroEval. Card: ">100 languages", no multilingual numbers.
   - **Gemma 4 31B-it:** best open ≤32B on ScaLA-sv (71.4), rank 1.64, and OpenEuroLLM's choice for native Swedish generation. Already built on another container (NVFP4).
   - **Gemma 4 26B-A4B-it:** rank 1.81, best open SwedishFacts 41.3, fast MoE, fits 24 GB at 4-bit.
   - **Qwen3.6-27B / 3.8-27B:** rank 1.58–1.60, strong on reasoning-MC but weak Sweden knowledge (SwedishFacts 24–35). GUESS: less idiomatic.
   - **Borealis2-31B / 26B-A4B:** Gemma 4 + Nordic CPT, best SweDN chrF, but Norwegian-centric.
   - **AI Sweden Llama-3-8B:** strongest *idiom* preference in Kunz (94% before SFT) but weak overall (rank 2.14).
   - **Gemma-12B-it:** best of the small models on translationese preference (58%) in Kunz.

---

## 6. Proposed test for tonight: about 1 h of GPU on our container, no restarts, no model changes

- **Item set (~210 requests per config):**
  - 120 idioms: the challenge subset first, then random fill. Generative + A/B forced choice.
  - 60 translationese A/B items (human vs opus).
  - 30 companion prompts × 1 sample.
- **Configs:**

| # | Effort | Sampling | Prompt |
|---|---|---|---|
| C0 | high | T 1.0, top_p 1.0 | none (baseline) |
| C1 | low | same | none |
| C2 | none | same | none |
| C3 | low | T 1.0, top_p 0.95, min_p 0.05 | none |
| C4 | low | T 0.7, top_p 0.95 | none |
| C5 | low | best sampling | light system prompt: `Svara på naturlig, vardaglig svenska.` (one line, no pressure) |
| C6 | | | C1 output + rewrite pass at effort none |

- **Time (GUESS):** at low/none ≈ 1–2 s per request → 5–7 min per config. C0 at high ≈ 25 min, so trim C0 to the companion prompts plus 60 idioms.
- **Scoring:**
  - Auto: exact match / A-B accuracy.
  - Companion: blind pairwise vs stored Muse answers + rubric (§2.3), both orders.
  - Also log reasoning tokens and the trace language for each config. It tests the "thinks in English → translationese" hypothesis.
- **Decision rule:**
  - If C1/C2/C5/C6 close most of the gap to Muse on the companion set, set `reasoning_effort: low` (+ the light prompt if it helps) for the chat alias and keep high for agents.
  - If nothing moves, the gap is in the weights. Then it is routing (now) or Tinker DPO (project).

## 7. Worth a larger project (daytime, with the owner)

1. **EuroEval run for Inkling and Muse** at low effort through a LiteLLM alias. It gives the first public-comparable Swedish numbers. Also add a comment on issues #2018 and #2135. Ask the owner before posting anything public.
2. **Tinker DPO "anti-translationese" adapter:**
   - Data: Inkling's own answers as rejected, a Swedish-strong rewrite as chosen, plus jonasaise/dpo-swedish-interpreted, with SFT on EuroMultiSynth-sv.
   - Budget: <$50.
   - Evaluate on Tinker's sampler first, then attention-only vs all-linear export (§4.3).
3. **Inkling 2 Small Swedish check on Tinker** (a few dollars). If clearly better, try on-policy distillation Small→Mini on Swedish chat prompts.
4. **Second inference host for a Swedish chat model** (Gemma 4 26B-A4B or Muse) to enable per-turn routing. This is a hardware decision for the owner.

---

## Sources (all accessed 21 Nov 2026)

**EuroEval**
- Board: https://euroeval.com/leaderboards/Monolingual/swedish/
- Repo: https://github.com/EuroEval/EuroEval (`src/euroeval/dataset_configs/swedish.py`, `src/euroeval/tasks.py`, `src/euroeval/cli.py`, `src/frontend/md/{python-package,faq,datasets/swedish}.md`)
- Issues: #2018, #2019, #2112, #2135

**Inkling 2 Mini, Tinker, NeMo AutoModel**
- Card: https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Blog: https://thinkingmachines.ai/news/inkling-2-mini/
- Unsloth: https://unsloth.ai/docs/models/inkling-2-mini
- Tinker models/pricing: https://tinker-docs.thinkingmachines.ai/tinker/models/
- LoraConfig: https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/loraconfig/
- Export: https://tinker-docs.thinkingmachines.ai/cookbook/deployment/export-hf/
- NeMo AutoModel: https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini
- LoRA Without Regret: https://thinkingmachines.ai/blog/lora/

**Other models**
- Muse Glimmer card: https://huggingface.co/meta-models/Muse-Glimmer-30B
- Borealis2: https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview

**Swedish datasets**
- https://huggingface.co/datasets/liu-nlp/swedish-idioms
- https://huggingface.co/datasets/liu-nlp/translationese-opensubtitles
- https://huggingface.co/datasets/liu-nlp/swedish-facts-v1
- https://huggingface.co/datasets/Ekgren/swedish_skolprov
- https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct
- https://huggingface.co/datasets/jonasaise/dpo-swedish-interpreted
- https://huggingface.co/datasets/nicher92/magpie_llama70b_260k_filtered_swedish
- https://huggingface.co/datasets/timpal0l/OpenHermes-2.5-sv
- https://huggingface.co/datasets/AI-Sweden-Models/Dolci-Instruct-SFT-translated
- https://huggingface.co/datasets/birgermoell/openeurollm-reasoning-instruct-v1
- https://huggingface.co/datasets/jbe/flashback-samhalle-8k
- https://huggingface.co/datasets/alexandrainst/scandi-reddit

**Papers**
- Idioms and translationese (Kunz): https://arxiv.org/abs/2602.03484, https://arxiv.org/abs/2603.08450
- Translationese: https://arxiv.org/abs/2503.04369, https://arxiv.org/abs/2608.17399, https://arxiv.org/abs/2306.03856
- Language confusion and quantization: https://arxiv.org/abs/2406.20052, https://arxiv.org/abs/2407.03211
- Reasoning language: https://arxiv.org/abs/2505.22888, https://arxiv.org/abs/2505.17407, https://arxiv.org/abs/2510.20647
- Judges: https://arxiv.org/abs/2504.04953, https://arxiv.org/abs/2507.06774, https://arxiv.org/abs/2601.13649
- Swedish benchmarks: https://arxiv.org/abs/2405.14006, https://aclanthology.org/2025.nodalida-1.36
