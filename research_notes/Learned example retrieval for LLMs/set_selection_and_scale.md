# Set-level (combinatorial) demonstration selection and sensitivity of strong LLMs to demonstrations

Context: we rerank a 10-candidate similarity shortlist of stored (question, answer, critique) examples and show the top 1 or top 3 to a frontier LLM. Top 3 by independent score did not beat top 1. Similarity top-5 helped a user-preference task (Steam) more than any single chosen example.

## Q1. Do set-level selectors (DPP/CEIL, Se2, Set-BSR/coverage, diversity/MMR, ordering) beat independent top-k, and on which tasks?

### Takeaway
Selecting the set as a whole gives large gains mainly on **compositional / structured-output tasks**, where the needed sub-structures are spread across several examples: +17 to +49 points over cosine top-k with Codex on semantic-parsing compositional splits. On i.i.d. classification and simple QA the gains are near zero, or negative: Set-BSR fell from 90.9 to 61.5 on SST2. Applying DPP/MAP inference to a fixed scorer adds only about 0 to 2 points. Most of CEIL's gain over top-k comes from training the scorer with LM feedback, not from the set structure.

### Cited Findings
**CEIL (Ye et al., ICML 2023; DPP + contrastive training with LM feedback)**
- **Setup:** GPT-Neo 2.7B, 12 datasets / 7 tasks, up to 50 in-context examples (truncated to fit context), KNN prefilter n=100 — [CEIL](https://arxiv.org/html/2302.05698)
- **12-task average:**
  - CEIL 56.76 vs EPR (independently trained retriever) 53.37 (+3.39)
  - TopK-BERT 45.65
  - TopK-BM25 45.84
  - untrained DPP-BERT 45.43
  - Random 30.68 — [CEIL](https://arxiv.org/html/2302.05698)
- **Where gains concentrate:**
  - NLI: MNLI 71.74 vs TopK-BERT 42.15; QNLI 85.41 vs 64.65
  - semantic parsing: SMCalFlow 60.73 vs 44.63; MTOP 67.43 vs 52.13
  - commonsense: almost nothing (CMSQA 37.18 vs TopK-BM25 36.12; HellaSwag 43.20 vs 42.20) — [CEIL](https://arxiv.org/html/2302.05698)
- **The set structure alone adds little (Table 6, same scorer):**
  - TopK-CEIL vs DPP-CEIL: SST-5 45.78→47.05, MRPC 81.37→80.15, MNLI 71.25→71.74, MTOP 66.62→67.43, SMCal 59.95→60.73
  - TopK-BERT vs DPP-BERT: SST-5 37.24→36.78, MNLI 42.15→39.60 (diversity alone hurt)
  - TopK-EPR vs DPP-EPR: MRPC 75.98→80.39, SMCal 54.30→57.64 — [CEIL](https://arxiv.org/html/2302.05698)
- **Compositional splits, Codex, CEIL vs TopK-BERT:**
  - SMCalFlow-CS 32-C: 55.28 vs 49.72
  - SMCalFlow-CS 8-C: 42.78 vs 40.83
  - GeoQuery TMCD: 63.64 vs 61.36
  - With the larger model the gains shrink to +1 to +6 points. — [CEIL](https://arxiv.org/html/2302.05698)
- **Fewer shots:** CEIL with 4 examples mostly beats EPR with 32, and CEIL with 1 example mostly beats TopK-BERT with 32 (figures only, no table values) — [CEIL](https://arxiv.org/html/2302.05698)
- **Cost:** DPP-MAP latency 36s vs TopK 30s (SST-5, 50 examples) — [CEIL](https://arxiv.org/html/2302.05698)

**Coverage-based selection / Set-BSR (Gupta, Gardner, Singh, EMNLP Findings 2023)**
- **Setup:** 15 datasets, 6 tasks, 7 LLMs, k=8. Set-BSR is a training-free greedy set objective that covers the test input's salient tokens (BERTScore-Recall). — [Gupta et al.](https://arxiv.org/html/2305.14907)
- **Semantic parsing average, Codex (Table 1):**

  | Selector | Score |
  |---|---|
  | Random | 20.7 |
  | Cosine | 53.4 |
  | BM25 | 60.9 |
  | EPR | 58.5 |
  | CEIL | 64.0 |
  | BSR (independent) | 61.2 |
  | Set-BSR | 70.3 |

  - Set-BSR is +16.9 over cosine and +9.1 over independent BSR. — [Gupta et al.](https://arxiv.org/html/2305.14907)
- **Set-BSR minus BSR by model:**

  | Model | BSR → Set-BSR | Gain |
  |---|---|---|
  | GPT-Neo | 34.1 → 35.8 | +1.7 |
  | LLaMA-7B | 40.1 → 43.8 | +3.7 |
  | LLaMA-13B | 46.5 → 51.4 | +4.9 |
  | Cushman | 52.6 → 59.5 | +6.9 |
  | StarCoder | 54.8 → 61.6 | +6.8 |
  | GPT-3.5-Turbo | 52.7 → 60.1 | +7.4 |
  | Codex | 61.2 → 70.3 | +9.1 |

  - In this setting the set-level gain **grows** with model strength. — [Gupta et al.](https://arxiv.org/html/2305.14907)
- **SMCalFlow-CS, Codex:**
  - compositional 32-C: Set-BSR 61.2 vs Cosine 11.9, BSR 31.5, CEIL 40.1
  - i.i.d. 8-S: Set-BSR 75.7 vs CEIL 77.5, EPR 76.3 — [Gupta et al.](https://arxiv.org/html/2305.14907)
- **Non-compositional tasks (GSM8K/DROP with Codex; MNLI/PAWS/SST2 with GPT-Neo):**

  | Task | BSR (independent) | Set-BSR | Random |
  |---|---|---|---|
  | GSM8K | 68.1 | 67.4 | 60.6 |
  | DROP | 68.1 | 66.4 | — |
  | MNLI | 76.7 | 78.6 | — |
  | PAWS | 75.0 | 74.9 | — |
  | SST2 | 90.9 | 61.5 | 86.9 |

  - Set selection does not help on i.i.d. tasks, and on sentiment it hurt badly. — [Gupta et al.](https://arxiv.org/html/2305.14907)
- **Adding coverage to BM25, Codex:**
  - BM25[4-gram]: ALL 59.1→64.5, COMP 51.0→60.2
  - plain unigram BM25: ALL 60.9→56.4 — [Gupta et al.](https://arxiv.org/html/2305.14907)

**Diverse demonstrations (Levy, Bogin, Berant, ACL 2023)**
- **Setup:** Codex, k=24, no finetuning — [Levy et al.](https://arxiv.org/html/2212.06800v3)
- **Top-K similarity vs best diverse method:**

  | Split | Top-K | Best diverse | Method |
  |---|---|---|---|
  | SMCalFlow-CS 32-C | 50.3 | 73.5 | Cover-LS |
  | SMCalFlow-CS 16-C | 35.7 | 58.3 | Cover-LS |
  | SMCalFlow-CS 8-C | 34.0 | 53.3 | Cover-LS |
  | COVR-10 | 61.8 | 78.1 | Cover-Utt |
  | GeoQuery Length | 64.3 | 74.3 | DPP |
  | GeoQuery TMCD | 71.8 | 79.4 | Cover-LS |
  | GeoQuery i.i.d. | 86.3 | 88.7 | — |
  | SMCalFlow i.i.d. | 81.7 | 86.0 | — |

  - Diverse beats Top-K on 7 of 8 compositional splits.
  - Exception: Cover-LS scored 0.3 vs Top-K 17.0 on 0-C, because its predicted local structures were poor. — [Levy et al.](https://arxiv.org/html/2212.06800v3)
- **DPP is weaker than coverage here:** e.g. 32-C 59.7 vs Cover-LS 73.5 — [Levy et al.](https://arxiv.org/html/2212.06800v3)
- **Efficiency:** "Cover-LS requires just four demonstrations in order to obtain roughly the same results as Top-K with 24 demonstrations." — [Levy et al.](https://arxiv.org/html/2212.06800v3)

**Se2 (Liu et al., 2024; sequential beam-search selection conditioned on previously chosen examples)**
- **Setup:** GPT-Neo-2.7B, K=3 shots, 23 tasks — [Se2](https://arxiv.org/html/2402.13874)
- **Claimed gain:** "over 42% average relative improvement over random"
  - My recomputation from the category means gives about 37% (55.3 vs 40.4).
  - Se2 is about 2 points absolute over UPRISE (an independent trained retriever): 55.3 vs 53.3 unweighted.
  - NLI: 70.8 vs 66.2. Paraphrase: 75.3 vs 72.3. QA: 48.9 vs 48.9. — [Se2](https://arxiv.org/html/2402.13874)
- **Beam size:** greedy w=1 is nearly as good as w=3 (Paraphrase 74.96 vs 75.34; NLI 70.96 vs 70.84). — [Se2](https://arxiv.org/html/2402.13874)
- **No ablation:** the paper has no clean sequential-vs-independent ablation with the same scorer. — [Se2](https://arxiv.org/html/2402.13874)
- **Order:** the original order vs all permutations gave HellaSwag 54.62 vs 54.55 and ARC-E 62.92 vs 62.59, so order mattered little for this 3-shot set. — [Se2](https://arxiv.org/html/2402.13874)

**Ordering (Lu et al., ACL 2022)**
- Order alone moves GPT-3-family few-shot classification between "near state-of-the-art and random guess performance". Good orders do not transfer across models. Entropy-based ordering gives a 13% relative improvement on 11 classification tasks. — [Lu et al.](https://arxiv.org/abs/2104.08786)

**Stronger-scorer independent baselines (Peng et al., "Revisiting Demonstration Selection Strategies", 2024)**
- Llama2-7B, 7-task NLU average:
  - Random 71.2
  - TopK 76.1
  - TopK+MDL 76.7
  - TopK+ConE 77.9
- Refinements beyond similarity top-k add only about 1 to 2 points. The best demonstrations differ between Llama2-7B and 13B. — [Peng et al.](https://arxiv.org/html/2401.12087)

### Inferences
- The set-level advantage depends on the task. It is large when the answer is assembled from parts that no single example contains (compositional parsing, multi-rule outputs). It is about zero or negative for single-label classification and arithmetic. Here coverage or diversity pushes out the most similar example, as with SST2 −29 for Set-BSR.
- For our setting, reranked top-3 not beating top-1 fits the evidence:
  - Independent scores pick redundant neighbours, which is the redundancy problem Gupta et al. describe.
  - The 10-candidate shortlist leaves little room for coverage.
  - A frontier model may extract the critique or rule from one good example.
- A set objective (coverage of the test question's salient aspects, or MMR over the shortlist) is the documented fix. Expect benefit only if our tasks are compositional or rule-assembly-like. That the Steam preference task gained from similarity top-5 suggests it behaves like "more evidence about the user/item distribution" rather than single-exemplar transfer.
- Most of CEIL's reported margin over top-k comes from LM-feedback training of the scorer (EPR→CEIL is +3.4, and DPP inference on a fixed scorer adds about 0 to 2). Our learned reranker is already that kind of scorer, so adding DPP on top would likely add only a small amount.

### Gaps
- **Influence-based selection** (Nguyen & Wong 2023, "In-context example selection with influences"): I did not retrieve its numbers in this pass.
- **MMR specifically:** no primary MMR-vs-top-k numbers were retrieved for frontier models. Levy et al. report DPP and coverage, not MMR.
- **Lu et al. per-dataset ranges** (accuracy spread across permutations) were not retrieved, only the abstract-level claims.
- **Model coverage:** none of the set-selection papers above evaluate GPT-4-class, Claude or Gemini models. The strongest model is Codex / GPT-3.5-Turbo.

## Q2. Does demonstration choice matter less as models get stronger and with many-shot / long-context ICL?

### Takeaway
The trend is that selection gains shrink as the number of shots grows and in long-context models:
- Random comes within about 1 to 5 points of retrieval at 1000+ shots.
- Sophisticated selection beats random in under 15% of comparisons on Gemini 1.5 at 64 shots.
- Order sensitivity drops by more than 2x at 1000 shots.

But choice still matters in the few-shot regime and on label-heavy or compositional tasks. Stronger models do not uniformly shrink the gap: Set-BSR's gain grew with model strength. Reasoning models add a separate wrinkle: few-shot CoT can hurt or help depending on the setup.

### Cited Findings
**Bertsch et al. 2024, "In-context learning with long-context models"**
- **Setup:** Llama-2 variants (4k/32k/80k), Mistral-7B, Qwen2.5-7B; Claude 3.5 Sonnet and Llama 3.1 405B on Clinic-150, figure only — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- **Retrieval advantage collapses with k:** on Banking-77, BM25 retrieval over random goes from +51.5 points at 1-shot to +4.9 at 1500-shot. At max context, a single random set is "never more than 5 points" worse than retrieval, and only 1.8 points worse at 2000-shot TREC. — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- **Best-score gaps for the strongest model tested (Qwen2.5-7B), BM25 vs random:**

  | Dataset | BM25 | Random |
  |---|---|---|
  | TREC | 95.60 | 94.68 |
  | Banking-77 | 92.80 | 88.60 |
  | Clinic-150 | 95.20 | 93.16 |
  | SAMSum (BERTScore) | 81.90 | 82.01 |

  - On summarization, random is equal to or better than retrieval for every model. — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- **The gap also shrinks with longer context:** Llama2-4k on Banking-77 shows random 56.36 vs BM25 93.20; Llama2-80k shows random 88.08 vs BM25 94.00. — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- **Scaling shots:** 10→1000 demonstrations gives an average of +36.8 points (up to +50.8) for Llama2-80k across 5 datasets. — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- **Order:** shuffling flips less than half as many labels at 1000 shots as at 10 shots. But label-sorted ordering at 1169 shots (Clinic-150, Llama2-32k) costs 25.7 points, so structured or blocked order still hurts. — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)

**Baek et al. 2024, "Revisiting In-Context Learning with Long Context Language Models"**
- **Setup:** Gemini 1.5 Pro, Gemini 1.5 Flash, Llama 3.1 70B; 18 datasets, 4 task types — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Many-shot averages (64 examples):**
  - Gemini Pro: random 0.574 vs best sophisticated selector 0.586 (+0.012); data augmentation 0.601
  - Gemini Flash: 0.520 vs 0.528 (+0.008) — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Significance vs random:** each selector beats random significantly in only a few of 54 comparisons (t-test, 95%):
  - relevance 5/54
  - diversity 7/54
  - curriculum 3/54
  - hard examples 3/54
  - Diversity was the best of these at about 13%. — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Advanced selectors vs random:**
  - Translation: Random 0.551; Auto-ICL 0.544; IDS 0.547; ICCL 0.553
  - Reasoning: Random 0.650; best advanced 0.653 — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Ordering:** random 0.310 vs ascending 0.307 vs descending 0.309 (summarization) — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Few-shot vs many-shot:** relevance selection helps most with few examples, and the gap between selectors shrinks as k grows. 64 examples already span more than 80% of the full dataset's convex-hull volume. — [Baek et al.](https://arxiv.org/html/2412.16926)
- **Noise robustness:** robust below 25% noisy examples, sharp drops above that (especially low-resource translation). — [Baek et al.](https://arxiv.org/html/2412.16926)

**Agarwal et al. 2024, "Many-Shot In-Context Learning" (NeurIPS 2024)**
- **Setup:** Gemini 1.5 Pro as the main model; GPT-4-Turbo, Claude-3-Opus and Gemini 1.5 Flash also tested — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- **Gains from many shots:**
  - Translation: 997-shot vs 1-shot gives +15.3% chrF2++ on English→Bemba and +4.5% on Kurdish
  - BBH (8 tasks): Reinforced ICL 83.0% vs human 3-shot CoT 72.1%; Unsupervised ICL 77.1%
  - Logistics planning: 42%→62% success — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- **Order sensitivity even for Gemini 1.5 Pro:** 10 random orderings of the same 50 MATH examples give significantly varying per-subarea performance, though the averaged variation is smaller. — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- **Diversity matters:** repeating 25 examples up to 1000 times gives nearly flat performance, well below the same number of distinct examples. — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)

**Gradient-matching many-shot selection (Zhang et al., ACL Findings 2025)**
- Selection still helps at scale: about +4% over random on Qwen2.5-72B and Llama3-70B, and about +2% on five closed-source LLMs, across 4- to 128-shot settings on 9 datasets. The abstract does not name the closed models or say whether the gains are absolute or relative. — [Zhang et al. 2025](https://arxiv.org/abs/2506.04579)

**Scale direction is mixed in the few-shot regime**
- Set-BSR's gain over BSR rises from +1.7 (GPT-Neo) to +7.4 (GPT-3.5-Turbo) to +9.1 (Codex) — [Gupta et al.](https://arxiv.org/html/2305.14907)
- CEIL's gain over TopK on compositional splits is smaller with Codex than its gains with GPT-Neo on NLI — [CEIL](https://arxiv.org/html/2302.05698)
- Peng et al. say advanced ICL methods "usually achieve better performance when we scale up," while random ICL is unstable — [Peng et al.](https://arxiv.org/html/2401.12087)

**Reasoning models**
- **"Innate Reasoning is Not Enough" (2025):** 1.5B–32B reasoning LLMs.
  - CoT prompting usually improves performance and cuts excessive reflection by up to about 90%.
  - **One-shot CoT consistently beats few-shot CoT.**
  - Large models gain little on simple tasks but substantially on complex ones. — [Ge et al. 2025](https://arxiv.org/abs/2503.19602)
- **DeepSeek-R1 report:** said to state that few-shot prompting degrades R1 and to recommend zero-shot. I could only confirm this via secondary summaries. — [secondary summary](https://www.prompthub.us/blog/deepseek-r-1-model-overview-and-how-it-ranks-against-openais-o1)
- **Absurd World (2026):** reports DeepSeek-R1-0528 dropping from 1.00 to 0.88–0.98 with few-shot, and says more expensive models show more severe few-shot degradation. — [Absurd World 2026](https://arxiv.org/pdf/2605.09678)

### Inferences
- The scale and many-shot evidence predicts what we see. With a frontier model and few examples, which single example you pick matters somewhat. But adding more independently top-scored examples gives diminishing returns, and a reranker's marginal value over plain similarity shrinks as k grows.
- For reasoning or frontier models, one good worked example (with critique) is a defensible default: one-shot beat few-shot for reasoning LLMs.
- Selection still matters in two cases: few-shot with large label or structure spaces (Banking-77 at 1-shot: +51.5 for retrieval), and compositional tasks (Set-BSR +9 over independent BSR even on GPT-3.5-Turbo/Codex).

### Gaps
- No primary paper retrieved gives a clean head-to-head of retrieved vs random few-shot demos on GPT-4o / Claude 3.5+ / Gemini 2.x at small k (1–5). Bertsch's Claude 3.5 Sonnet result is figure-only.
- Primary DeepSeek-R1 and o1 few-shot statements were not verified directly.

## Q3. When does showing more examples beat picking one good one, and when do extra examples hurt?

### Takeaway
More examples win:
- when the task needs distributional or label-space evidence (large-label classification, preference/style modeling, translation, planning);
- when the extra examples are diverse or complementary rather than redundant.

More examples hurt:
- when they are redundant or noisy (more than 25% noise);
- when they crowd out the most relevant example;
- when they are blocked by label;
- past task-specific saturation points: MATH ~125 shots, GPQA 250, XSum >50, and decline beyond about 25% context utilization;
- for reasoning models, where one-shot beats few-shot.

### Cited Findings
**More helps**
- Bertsch: on large-label classification (Banking-77, Clinic-150), going from 10 to 1000 shots gives an average of +36.8 points — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- Agarwal: translation +15.3 chrF2++ (Bemba), planning 42→62% — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- Agarwal: distinct examples beat 25 repeated examples at the same length — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- Levy: 4 coverage-chosen demos match 24 top-k demos, so a well-composed small set can stand in for a much larger similar set — [Levy et al.](https://arxiv.org/html/2212.06800v3)

**More hurts**
- MATH ICL peaks around 125 shots, then declines. GPQA degrades at 250 shots. XSum declines beyond 50 shots. Linear classification drops beyond 512 shots at higher dimensions. — [Agarwal et al.](https://arxiv.org/html/2404.11018v3)
- Performance plateaus, then declines beyond about 25% context utilization. Augmented data peaks at under 3% of context. More than 25% noisy demos causes notable drops. — [Baek et al.](https://arxiv.org/html/2412.16926)
- Label-sorted order at 1169 shots costs 25.7 points — [Bertsch et al.](https://arxiv.org/html/2405.00200v2)
- Set-BSR on SST2 61.5 vs independent BSR 90.9: diversifying a set for a simple task removed the most useful nearest neighbours — [Gupta et al.](https://arxiv.org/html/2305.14907)
- DPP-BERT on MNLI 39.60 vs TopK-BERT 42.15: diversity hurt here too — [CEIL](https://arxiv.org/html/2302.05698)
- Reasoning LLMs: one-shot CoT beats few-shot CoT — [Ge et al. 2025](https://arxiv.org/abs/2503.19602)

### Inferences
- For our pipeline, use a per-task-type policy.
  - **Rule or critique transfer tasks:** show the single best reranked example. Optionally add one more chosen for coverage of uncovered aspects (MMR or Set-BSR-style greedy over the 10-candidate shortlist), not the #2 by independent score.
  - **Preference or distributional tasks like Steam:** show more similar examples (top-5 or more). The model is inferring a user/item distribution, and Bertsch and Baek show breadth beats precise selection in that regime.
- A cheap test of "redundancy vs. composition": compare top-3 by score against a top-1 + 2 MMR-diverse set. If the diverse set beats top-3 by score, the set objective is worth learning.

### Gaps
- No retrieved paper studies demonstrations that include critiques/feedback in a (question, answer, critique) format under set-level selection.
- No retrieved paper studies preference/recommendation ICL specifically. The Steam-style finding is consistent with, but not directly tested by, the cited work.
