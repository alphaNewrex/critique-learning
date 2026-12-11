# Techniques Beyond Better Example Choice: Raising Accuracy for a Frontier LLM with Retrieved Critique Memory

Setting for context: a frontier LLM answers multiple-choice questions. Task 1 is Multi-Condition Ranking (pick 1 of 4 orderings). Task 2 is Steam purchase preference (pick 1 of 2 games). The prompt includes 1–5 stored (question, answer, critique) examples written by gpt-4o-mini. Repeat runs of the same prompt flip 7–16% of answers. The best result so far is 70.8% on ranking with one chosen example.

## Self-consistency / majority voting, universal self-consistency, cost vs gain, interaction with few-shot

### Takeaway
On multiple-choice tasks that need reasoning, self-consistency (40 sampled CoT paths, majority vote) gains +2 to +18 points absolute. Gains are largest on math and symbolic tasks and smallest on commonsense MC tasks. Most of the gain comes in the first 5–10 samples. The gain holds across different few-shot exemplar sets and even recovers losses from imperfect prompts. MedPrompt's version for MC tasks (choice-shuffle ensembling, 5 runs) adds about +2.2 points on top of kNN few-shot plus CoT.

### Cited Findings
- Self-consistency vs greedy CoT, PaLM-540B, 40 paths: GSM8K 56.5→74.4 (+17.9), SVAMP 79.0→86.6 (+7.6), AQuA (MC) 35.8→48.3 (+12.5), StrategyQA 75.3→81.6 (+6.3), ARC-challenge (MC) 85.2→88.7 (+3.5), CommonsenseQA (MC) 79.0→80.7 (+1.7) — [Wang et al., Self-Consistency (ICLR 2023)](https://arxiv.org/abs/2203.11171)
- The same comparison on GPT-3 code-davinci-002: GSM8K 60.1→78.0 (+17.9), SVAMP +11.0, AQuA 39.8→52.0 (+12.2), StrategyQA +6.4, ARC-c 83.6→87.5 (+3.9), CSQA 79.0→81.5 (+2.5) — [Wang et al.](https://arxiv.org/html/2203.11171)
- Scaling with number of paths (UL2-20B, AQuA): 1 path 19.7, 5 paths 24.9, 10 paths 25.3, 20 paths 26.7, 40 paths 26.9. The gain saturates quickly. Values for the large models appear only in figures — [Wang et al.](https://arxiv.org/html/2203.11171)
- Interaction with few-shot prompts: across three different exemplar sets on GSM8K (PaLM-540B), greedy CoT scored 56.5 / 54.6 / 54.0 and self-consistency scored 74.4 / 72.1 / 70.4, a gain of about +16–18 for every set. With an imperfect prompt (LaMDA-137B), greedy accuracy fell from 17.1 to 14.9 and self-consistency recovered it to 23.4. Zero-shot CoT plus self-consistency (PaLM-540B GSM8K) went from 43.0 to 69.2 — [Wang et al.](https://arxiv.org/html/2203.11171)
- Universal Self-Consistency (the LLM itself picks the most consistent answer among samples) matches standard self-consistency on math reasoning and matches execution-based voting on code without running the code. It also applies to free-form outputs. Exact numbers were not retrieved — [Chen et al., USC (2023)](https://arxiv.org/abs/2311.17311)
- MedPrompt's choice-shuffle ensemble shuffles the answer options across 5 runs (5 API calls) and takes a majority vote. It contributes +2.2% on MedQA in the ablation. Going to 11 ensemble steps plus k=20 exemplars raised the score from 90.2% to 90.6% — [Nori et al., MedPrompt (2023)](https://arxiv.org/html/2311.16452v1)

### Inferences
- With a 7–16% flip rate between runs, majority voting over 5 samples should remove much of the per-run noise. Expect an accuracy gain of roughly +2–5 points on MC tasks (ARC/CSQA/MedQA-like regime). The ranking task is symbolic and rule-based, so it may land closer to the AQuA/StrategyQA range (+6–12). That estimate is an extrapolation, not a measured number.
- Choice-shuffle is especially relevant for 4-way ordering and 2-way game MC because it also cancels position bias. It costs about 5x calls.
- Wang et al. show the gain is roughly constant across exemplar sets. That suggests voting is complementary to (additive with) example selection rather than a substitute for it.

### Gaps
- Exact USC numbers (benchmarks, sample counts) were not retrieved.
- No source found that measures self-consistency on frontier 2025–2026 reasoning models specifically. Gains may be smaller when the model already reasons at length internally.

## Rewriting or regenerating demonstrations/critiques for the target model (self-generated ICL, Auto-CoT, Reinforced ICL)

### Takeaway
Rationales written by the target model itself (filtered for correctness) match or beat human or expert rationales. MedPrompt gained +3.1 points (86.9 vs 83.8) on MedQA by swapping expert CoT for GPT-4's own CoT. Reinforced ICL on Gemini 1.5 Pro beat human 3-shot CoT on BBH (83% vs 72.1%) and beat ground-truth rationales on MATH by about 5 points. This strongly suggests regenerating the gpt-4o-mini critiques with the target frontier model, keeping only the ones that reach the correct answer.

### Cited Findings
- MedPrompt Table 2 (fixed 5-shot, no ensemble, MedQA): GPT-4 self-generated CoT scored 86.9 vs 83.8 for expert-written CoT from Med-PaLM 2, a gain of +3.1 — [Nori et al.](https://arxiv.org/html/2311.16452v1)
- MedPrompt builds its pool by storing only training questions where GPT-4's generated answer matched the ground truth, keeping the CoT and an embedding for each. This is a correctness filter on model-written rationales — [Nori et al.](https://arxiv.org/html/2311.16452v1)
- MedPrompt ablation on MedQA: CoT +3.4% (largest component), kNN few-shot +2.2%, choice-shuffle ensemble +2.2%. The final score is 90.2%, up from 81.4% with random 5-shot. The authors say the component ordering is subjective. The increments sum to 7.8, not the full 8.8-point gap — [Nori et al.](https://arxiv.org/html/2311.16452v1)
- Reinforced ICL (model-generated, correctness-filtered rationales) vs human rationales, Gemini 1.5 Pro, BIG-Bench Hard (8 tasks): human 3-shot CoT 72.1%, Unsupervised ICL (questions only) 77.1%, Reinforced ICL 83%. Reinforced ICL improves monotonically from 3 to 100 shots on 7 of 8 tasks — [Agarwal et al., Many-Shot ICL (NeurIPS 2024)](https://arxiv.org/html/2404.11018)
- MATH500: Reinforced ICL plateaus at about 25 shots, roughly 5% above ground-truth-rationale ICL. Ground-truth ICL peaks around 125 shots and then declines. GPQA diamond (198 questions): zero-shot 38.8%. Reinforced ICL beats ground-truth up to 25 shots and is similar beyond that — [Agarwal et al.](https://arxiv.org/html/2404.11018)
- Human/ground-truth rationales have lower negative log-likelihood under the model, yet model-generated ones often give higher accuracy. Accuracy also varies significantly across example orderings, and the best ordering on one split can be poor on another — [Agarwal et al.](https://arxiv.org/html/2404.11018)
- In DSPy, "bootstrapped" demos are the program's own correct traces. Optimizing them was judged "key" to top performance — [Opsahl-Ong et al., MIPRO (EMNLP 2024)](https://arxiv.org/html/2406.11695v2)

### Inferences
- The current critiques come from a weaker model (gpt-4o-mini). Three methods (MedPrompt self-CoT, Reinforced ICL, DSPy bootstrapping) independently find that correctness-filtered rationales from the target model beat rationales from another source. Regenerating each memory entry's critique with the target model is probably the single cheapest high-expected-gain change, with an anticipated +3 to +10 points.
- Because ordering sensitivity is significant, fixed-order prompts may contribute to the 7–16% flip rate. Randomizing order across voting runs combines naturally with self-consistency.

### Gaps
- Primary numbers for Self-Generated ICL (Kim et al. 2022) and Auto-CoT (Zhang et al. 2022) were not retrieved in this pass.
- No source found that directly tests rewriting *critiques* (as opposed to CoT rationales) from a weaker model to a stronger one.

## Learned scorer over full memory vs fixed shortlist; two-stage recall ceilings

### Takeaway
Learned retrievers that score candidates by the LM's likelihood of the correct output (EPR) are reported to substantially beat unsupervised baselines. Primary numbers were not retrieved here. MedPrompt shows that plain embedding kNN (k=5, cosine, ada-002) over a correctness-filtered pool already accounts for about +2.2 points.

### Cited Findings
- EPR (Rubin et al., NAACL 2022) labels training examples as positive or negative by the probability the LM assigns to the correct output, then trains a dense retriever on those labels. It "substantially outperforms prior work and multiple baselines across the board" on three semantic-parsing tasks (BREAK, MTOP, SMCalFlow) — [Rubin et al., Learning to Retrieve Prompts](https://arxiv.org/abs/2112.08633)
- MedPrompt's dynamic few-shot step embeds training and test questions with text-embedding-ada-002 and retrieves the top-k (k=5) by cosine similarity. It contributes about +2.2% on MedQA — [Nori et al.](https://arxiv.org/html/2311.16452v1)

### Inferences
- A two-stage retrieve-then-rerank system is bounded by stage-1 recall. If the best example for a query is not in the shortlist, no reranker can select it. This is a logical property, not a cited measurement. Given the measured gains in the sections above, retrieval improvements look likely to be smaller (about +2 points on MedQA) than rationale regeneration (+3.1) and CoT (+3.4).

### Gaps
- Exact EPR numbers vs BM25/SBERT, and any primary paper quantifying reranker ceilings in ICL demo retrieval, were not retrieved (tool-call budget). Recommend fetching the EPR full text and LLM-R (Wang et al. 2023) for numbers.

## Prompt optimization methods that also choose demos (DSPy MIPRO/BootstrapFewShot, OPRO, MedPrompt)

### Takeaway
In DSPy's MIPRO study, optimizing demos alone beats optimizing instructions alone on most tasks. Optimizing both jointly is best on 5 of 7 tasks, with gains up to 13 points. The one exception is a task with conditional rules, where instructions mattered more than demos. That exception is directly relevant to multi-condition ranking.

### Cited Findings
- MIPRO results on Llama-3-8B (test set, average of 5 runs), comparing MIPRO (instructions + demos), Bootstrap Random Search (demos only), 0-shot MIPRO (instructions only) and module-level OPRO:
  - ScoNe: 79.4 / 75.4 / 71.5 / 73.5
  - HotPotQA: 46.4 / 45.8 / 36.8 / 39.0
  - HoVer: 39.0 / 37.2 / 33.1 / 32.5
  - HotPotQA-Conditional: MIPRO 23.3 / Bootstrap RS 10.4 / 0-shot MIPRO 14.6

  Source: [Opsahl-Ong et al., MIPRO](https://arxiv.org/html/2406.11695v2)
- MIPRO beats baseline optimizers on 5 of 7 programs, by as much as 13% accuracy — [MIPRO abstract](https://arxiv.org/abs/2406.11695)
- On HotPotQA-Conditional, instruction-only optimization beat demo-only optimization (14.6 vs 10.4). The paper attributes this to rules that a few examples cannot convey — [Opsahl-Ong et al.](https://arxiv.org/html/2406.11695v2)
- MedPrompt (kNN few-shot + self-generated CoT + 5-way choice-shuffle ensemble) brought GPT-4 to 90.2% on MedQA (from 81.4% random 5-shot). It cut error by 27% vs prior specialist SOTA (Med-PaLM 2), reached SOTA on all 9 MultiMedQA datasets, and used an order of magnitude fewer calls than Med-PaLM 2 — [Nori et al.](https://arxiv.org/abs/2311.16452)

### Inferences
- For the ranking task, the conditions are rules. MIPRO's conditional-task result suggests that writing or optimizing an explicit rule-restating instruction may beat further demo selection. The best result being with *one* example (70.8%) fits that picture.

### Gaps
- OPRO primary numbers were not fetched. My recollection is that the abstract reports up to +8% on GSM8K and up to +50% on BBH over human-designed prompts, but this is unverified here and should not be cited without checking [arXiv:2309.03409](https://arxiv.org/abs/2309.03409).
- DSPy BootstrapFewShot numbers for frontier models (rather than Llama-3-8B) were not found.

## Rule-following / constraint-satisfaction ranking: does tool use or reasoning effort dominate example choice?

### Takeaway
CoT and intermediate computation give large gains on symbolic and logical tasks: +14.2 symbolic, +12.3 math, +6.9 logical on average in a meta-analysis of 1,218 comparisons. On other task types the gain is under 1 point. Offloading execution to a solver (Python/PAL, Z3/SatLM) beats CoT execution in most settings. Constraint-puzzle accuracy degrades sharply with complexity even with more inference compute. Together, these suggest that for multi-condition ranking, programmatic checking of the 4 candidate orderings against the conditions likely dominates example choice. For Steam preference (a soft task), CoT and tools probably help little.

### Cited Findings
- Meta-analysis of 110 papers / 1,218 comparisons: average CoT gain is symbolic +14.2, math +12.3, logical +6.9. In the top three categories accuracy is 56.9 with CoT vs 45.5 without. In other categories it is 56.8 vs 56.1 — [Sprague et al., To CoT or not to CoT (ICLR 2025)](https://arxiv.org/html/2409.12183v3)
- In their own experiments (20 datasets, 14 models), CoT gave little or no gain on commonsense (CSQA, PIQA, SiQA) and reading comprehension. Up to 95% of CoT's MMLU gain comes from questions or responses containing "=" — [Sprague et al.](https://arxiv.org/html/2409.12183v3)
- An external symbolic solver (PAL Python for GSM8K, Z3-based SatLM for logic datasets) outperformed CoT execution in most settings. A plan alone, without execution, accounts for little of the gain — [Sprague et al.](https://arxiv.org/html/2409.12183v3)
- ZebraLogic (logic-grid constraint satisfaction) finds a "curse of complexity": accuracy declines significantly as the search space and number of constraints grow. The decline persists with larger models and more inference-time compute. Best-of-N, backtracking and self-verification prompts were tested, along with o1-series and DeepSeek-R1 — [Lin et al., ZebraLogic (2025)](https://arxiv.org/abs/2502.01100)

### Inferences
- With 5 items and 4 candidate orderings, each option can be checked against every condition deterministically. Asking the model to translate the conditions into code or a checklist and verify each option (PAL/SatLM style) could plausibly push ranking accuracy well past 70.8%. Raising reasoning effort is the next-best lever.
- The Steam preference task resembles commonsense or soft reasoning, where CoT gains are about 0.7 points on average. There, retrieved user-history examples and voting are likely the better levers.

### Gaps
- Exact ZebraLogic numbers (per-size accuracy, Best-of-N gains, reasoning-token effects) were not retrieved.
- No primary study found that directly compares "better example selection" with "code execution" on the same constraint-ranking task.

## Evaluation: repeats and statistical tests for noisy LLM evaluations

### Takeaway
Report the mean ± CLT standard error clustered by question. Compare variants with *paired* per-question differences. Resample each question K times: K=4 halves the sampling-variance component and the maximum reduction is 2/3. Use answer-token probabilities where available. Do not lower temperature to reduce variance. Detecting a 3-point difference at 80% power needs about 1,000 questions.

### Cited Findings
- SE = √(Var(s)/n); for binary scores, √(p(1−p)/n). 95% CI = mean ± 1.96·SE. Bootstrapping is unnecessary for large n — [Miller, Adding Error Bars to Evals (2024)](https://arxiv.org/html/2411.00640v1)
- Clustered SEs are needed when questions are dependent. On DROP the clustered SE is 1.34 vs naive 0.44 (3.05x); on MGSM it is 1.62% vs 0.86% (1.88x) — [Miller](https://arxiv.org/html/2411.00640v1). Anthropic's companion post says clustered errors on popular evals can exceed 3x naive errors, and Inspect's `epochs` parameter computes this correctly — [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Resampling K answers per question reduces the conditional variance to σ²/K. In the paper's example, K=2 cuts total estimator variance by 1/3, K=4 by 1/2 and K=6 by 5/9, with a ceiling of 2/3. Do not treat K×N answers as independent; cluster by question — [Miller](https://arxiv.org/html/2411.00640v1)
- Scoring by the next-token probability of the correct answer (non-CoT MC) removes sampling variance entirely, matching the 2/3 ceiling in the example. Lowering temperature can bias the mean or shift variance. In one example variance rose from 1/12 to 1/4 — [Miller](https://arxiv.org/html/2411.00640v1)
- Paired SE = √(SE_A² + SE_B² − 2·SE_A·SE_B·Corr). In the paper's example with correlation 0.5, variance falls by a third (1/6 → 1/9) — [Miller](https://arxiv.org/html/2411.00640v1)
- Sample-size formula: n = (z_{α/2}+z_β)²·(ω² + σ_A²/K_A + σ_B²/K_B)/δ². Example: ω²=1/9, δ=0.03, α=0.05, 80% power gives n ≈ 969, so about 1,000 questions is recommended. With n=198 and correlation 0.5, raising K from 1 to 10 shrinks the minimum detectable effect from 13.2% to 7.5% — [Miller](https://arxiv.org/html/2411.00640v1)

### Inferences
- The observed 7–16% flip rate means single-run comparisons between example-selection variants can easily differ by several points from noise alone. Run K≈4–10 repeats per question, compute per-question mean accuracy, and test variants with a paired t-test on question-level differences. McNemar's test is also suitable for single-run paired binary outcomes, though it is standard statistics and not from the cited sources.
- On a test set of a few hundred questions, the minimum detectable effect is roughly 7–13 points (Miller's n=198 example). Claims of 1–3 point gains over 70.8% need either more questions or many more repeats.

### Gaps
- No primary source found giving a recommended fixed number of repeats for frontier models specifically. Miller's guidance is formula-based.
