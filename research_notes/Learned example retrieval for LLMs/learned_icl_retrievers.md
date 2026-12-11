# Learned In-Context Example Retrievers for LLMs: Methods, Label Sources, Gains, Transfer

Scope note: I read the full texts of EPR, LLM-R, UDR, CEIL, Se2 and Dr.ICL (arXiv PDFs converted to text). Every number below comes from those papers' tables unless marked otherwise. GenICL (2025), the "Unraveling the Mechanics" paper (2024) and the selection-algorithm comparison (2024) were read only at abstract or HTML-summary level.

## Q1. Methods: labels, objectives, gains over BM25/SBERT kNN, transfer

### Takeaway
Every major learned retriever (EPR, UDR, CEIL, LLM-R, Se2, Dr.ICL) builds labels the same way. A scoring LM computes P(gold y | candidate demo(s), x) for each candidate in a BM25 shortlist (L≈50–100). The methods differ mainly in the objective: InfoNCE on top-k/bottom-k for EPR and Dr.ICL, LambdaRank-style listwise for UDR, a pairwise margin over sampled subsets with a DPP for CEIL, cross-encoder reward model plus KL distillation for LLM-R, and sequential beam selection for Se2. Gains over BM25/SBERT are roughly +4 to +8 points when the scoring LM and the inference LM are the same small model (2.7B–7B). Gains shrink a lot on strong instruction-tuned models: LLM-R gains only +0.4 on gpt-3.5-turbo, and Dr.ICL gains +0.2 few-shot on PaLM-540B.

### Cited Findings
**EPR (Rubin, Herzig, Berant, NAACL 2022)**
- Labels: the BM25 retriever pulls L=50 candidates, using the *gold output* y as the query at training time. Each candidate is scored independently as s(e)=Prob_ĝ(y | e, x) under a scoring LM (GPT-Neo 2.7B). The top-k=5 candidates are positives and the bottom-k=5 are negatives. A BERT bi-encoder is trained contrastively (DPR-style). — [EPR](https://arxiv.org/abs/2112.08633)
- Dev results with GPT-Neo as both scorer and inference LM (Break LF-EM / MTOP EM / SMCalFlow EM): SBERT 21.6/48.7/43.6; BM25 26.0/52.9/46.1; CBR 25.7/57.0/51.4; **EPR 31.9/64.2/54.3**. The LM-oracle upper bound is 43.1/71.6/73.7. EPR beats BM25-Oracle, which uses the test gold output, on MTOP and SMCalFlow. — [EPR](https://arxiv.org/abs/2112.08633)
- One-shot on Break (closest to the "one chosen example" setting): BM25 15.2 → EPR 23.0. LM-oracle is 33.3, and "any-correct oracle" is 53.6. — [EPR](https://arxiv.org/abs/2112.08633)
- Transfer with GPT-Neo 2.7B as scorer, 1,000 dev samples (BM25 → EPR):
  - GPT-3 175B: Break 20.1→25.3, MTOP 52.5→62.6, SMCal 35.3→46.5
  - Codex: 24.5→29.5, 60.6→66.1, 45.1→50.3
  - GPT-J: 26.7→31.5, 56.6→65.4, 50.4→57.4
  - Gains hold at 175B for these older non-instruction-tuned models.
  - — [EPR](https://arxiv.org/abs/2112.08633)

**UDR (Li et al., ACL 2023)**
- Labels: the candidate score is p_G(y | z, x) for generation, and the label-normalized likelihood for classification (scoring LM G = GPT-Neo-2.7B). Candidates are ranked, and a LambdaRank-style pairwise loss is weighted by w=max(0, 1/r(z_i) − 1/r(z_j)), plus an in-batch contrastive loss L = λ·L_rank + (1−λ)·L_ib. Candidates are re-mined iteratively by the retriever itself; the paper calls this "self-guided". The model is multi-task, covering about 30 tasks. — [UDR](https://arxiv.org/abs/2305.04320)
- Example gains, with GPT-Neo-2.7B as inference LM (BM25 / SBERT / EPR / UDR):
  - Break 26.0/22.4/31.9/35.2; MTOP 52.9/48.6/64.4/66.8; SMCalFlow 46.1/43.1/54.3/60.4
  - SST-2 74.1/84.3/87.9/92.4; SST-5 38.3/40.0/46.9/50.5
  - — [UDR](https://arxiv.org/abs/2305.04320)
- Ablation (avg over SMCalFlow/SST-2/Java): UDR 58.4. Without the rank loss it drops to 55.7 (−2.7); without self-guided mining, 56.5 (−1.9). Listwise graded targets beat binary contrastive. — [UDR](https://arxiv.org/abs/2305.04320)
- Transfer on SMCalFlow (BM25 / EPR / UDR), scorer GPT-Neo-2.7B:
  - Text-Davinci-003: 55.0/58.9/64.7
  - Code-Davinci-002: 50.9/55.2/62.9
  - GPT-J: 49.0/55.9/64.0
  - GPT-Neo-2.7B: 46.5/53.7/62.2
  - On E2E the margins are small at every size: Davinci-003 31.3/31.5/34.3.
  - — [UDR](https://arxiv.org/abs/2305.04320)

**CEIL (Ye et al., ICML 2023)**
- Labels are at the *subset* level: s = P_LM(y | S, x) for M randomly sampled subsets drawn from n precomputed relevant candidates (scoring LM = inference LM, GPT-Neo). The model is a conditional DPP (relevance × diversity) trained with a pairwise margin loss. The margin ξ = γ·(rank(S−)−rank(S+)) is a rank-normalized graded target, and scores are normalized by the per-instance score range c_i. The model is initialized from EPR. — [CEIL](https://arxiv.org/abs/2302.05698)
- 12-dataset averages with GPT-Neo: TopK-BM25 45.84; TopK-BERT 45.65; DPP-BERT 45.43; EPR 53.37; **CEIL 56.76** (+3.39 over EPR, +10.9 over BM25).
  - Gains are small on commonsense QA: CMSQA +0.41 and HellaSwag +0.59 over EPR, with BM25 itself at only 36.12/42.20.
  - — [CEIL](https://arxiv.org/abs/2302.05698)
- Transfer to Codex 175B (retriever trained on GPT-Neo), GeoQuery standard split: TopK-BERT 91.79, EPR 91.70, CEIL 93.21. The authors note "TOPK-BERT already performs well on Codex", and EPR does not beat plain kNN there. — [CEIL](https://arxiv.org/abs/2302.05698)

**LLM-R (Wang, Yang, Wei, EACL 2024)**
- Labels: BM25 retrieves the top-100 candidates, which are ranked by log p(y | x, x_i, y_i) under frozen LLaMA-7B. A cross-encoder reward model sees (x, y, x_i, y_i), including the gold y. It is trained with InfoNCE on one positive from the top of the ranking and hard negatives from the bottom. A bi-encoder (initialized from E5-base) is trained by KL(p_reward ‖ p_retriever) plus InfoNCE. Training iterates: retriever i mines candidates for round i+1. Evaluation uses top-8 demos. — [LLM-R](https://arxiv.org/abs/2307.07164)
- 30-task average with LLaMA-7B: BM25 61.3; E5-base 61.4; SBERT 62.1; EPR 63.5; LLM-R 1 iter 65.7; **2 iter 66.5**; 3 iter 66.4. That is about +4–5 points over similarity kNN.
  - Gains concentrate in NLI (BM25 54.7 → 72.5) and Coref (62.9 → 70.4).
  - The sentiment category goes *down* versus E5 (94.4 → 93.6).
  - — [LLM-R](https://arxiv.org/abs/2307.07164)
- Ablations, avg 65.7 for 1 iter:
  - No reward model (contrastive only on LLM-ranked candidates): 64.9 (−0.8).
  - Raw LLM log-likelihood as the distillation target: 65.2 (−0.5). The stated reason is that "feedback scores for some training examples are concentrated in a very narrow range, while other scores are more dispersed".
  - Reward model without access to y+: 63.8 (−1.9).
  - — [LLM-R](https://arxiv.org/abs/2307.07164)
- Held-out tasks (QNLI/PIQA/WSC273/Yelp avg): E5 76.3 vs LLM-R 81.7. On Yelp, LLM-R is worse than E5 (95.9 vs 97.3). — [LLM-R](https://arxiv.org/abs/2307.07164)
- Transfer (trained on LLaMA-7B), BM25 → LLM-R avg:
  - GPT-Neo-2.7B: 54.4 → 61.8 (+7.4)
  - LLaMA-13B: 64.6 → 68.8 (+4.2)
  - **gpt-35-turbo: 74.7 → 75.1 (+0.4)**. Coref 65.0→63.8 and Paraphrase 78.0→76.0 *decline* on gpt-35-turbo.
  - — [LLM-R](https://arxiv.org/abs/2307.07164)
- Scorer vs evaluator swap (avg):

  | Eval \ Rank LLM | GPT-Neo-2.7B | LLaMA-7B | Both |
  |---|---|---|---|
  | GPT-Neo-2.7B | 61.7 | 61.3 | 61.6 |
  | LLaMA-7B | 66.0 | 65.7 | 66.3 |

  The authors write: "the quality of the evaluation LLM is the primary determinant… the choice of ranking LLM has a relatively minor impact." — [LLM-R](https://arxiv.org/abs/2307.07164)

**Se2 (Liu et al., Microsoft, 2024)**
- Labels: frozen GPT-Neo-2.7B scores candidates *conditioned on the previously selected examples*, giving sequence-aware feedback. Training is contrastive with hard negatives, and inference uses beam search (w=3). The paper reports a 42% relative gain over random across 23 tasks. — [Se2](https://arxiv.org/abs/2402.13874)
- Example category averages (Paraphrase / Commonsense):
  - BM25 58.0/61.4; SBERT 58.4/61.0; UPRISE 72.3/63.2; **Se2 75.3/65.3**
  - "Best-of-10" random is 64.7/64.2
  - — [Se2](https://arxiv.org/abs/2402.13874)
- Transfer, 17 NLU tasks, 1-shot (BM25 / UPRISE / Se2):
  - GPT2-XL 51.4/64.3/67.2
  - GPT-Neo-2.7B 51.7/66.9/69.1
  - LLaMA2-7B 57.3/69.4/71.8
  - At 16-shot on LLaMA2-7B: 65.4/72.4/73.7. The margin over BM25 shrinks from +14.5 to +8.2 as shots increase on the larger model.
  - — [Se2](https://arxiv.org/abs/2402.13874)

**Dr.ICL (Luo et al., Google, 2023)**
- Labels: candidates come from an off-the-shelf retriever. Each is scored by p_LM(y_q | d, x_q); top-n are positives and bottom-n hard negatives. GTR is fine-tuned with contrastive loss (in-batch plus hard negatives). — [Dr.ICL](https://arxiv.org/abs/2305.14128)
- PaLM-540B results (GTR → Demo-GTR):
  - NQ 37.8→39.2 one-shot, 43.9→43.9 few-shot
  - ANLI-r3 54.0→54.8 / 59.0→59.0
  - GSM8K 57.7→59.3 / 61.0→61.5
  - Avg **+1.3 one-shot, +0.2 few-shot**
  - — [Dr.ICL](https://arxiv.org/abs/2305.14128)
- Off-the-shelf BM25/GTR retrieval already beats random demonstrations for PaLM and Flan-PaLM. — [Dr.ICL](https://arxiv.org/abs/2305.14128)

**Later work**
- GenICL (ACL Findings 2025) argues that metric-learning surrogates misalign with the ICL objective. It proposes generative preference learning from LLM feedback and reports superiority on 19 datasets / 11 categories. I did not obtain its exact numbers. — [GenICL](https://arxiv.org/abs/2505.19966)
- "Unraveling the Mechanics of Learning-Based Demonstration Selection" finds that learned selectors mostly capture multi-level input text similarity, plus label/output similarity for task-specific gains. It proposes cheap similarity-based substitutes that need no LLM inference. — [Unraveling](https://arxiv.org/abs/2406.11890)
- A 2024 comparison on LLaMA3-8B (CBDS, RD, LLM-R, UPRISE, TopK, Random) found that sophisticated selectors do not reliably beat random. RD-direct scored 34.0 vs random 62.3 on MRPC at k=20. Gains on easy binary tasks (SST-2) were small. — [Comparative Analysis](https://arxiv.org/html/2410.23099v1)

### Inferences
- The +4–8 point "learned over kNN" gains are measured almost entirely with small base LMs (GPT-Neo 2.7B, LLaMA-7B) on classic NLP tasks where label and format copying matter. With instruction-tuned frontier models the gains are near zero or mixed: gpt-3.5 +0.4, PaLM-540B few-shot +0.2, Codex on GeoQuery about 0. This fits your result of no gain on Steam preference prediction, and suggests the 70.8 vs 60.8 rule-following gain is task-specific, with the demo carrying a reusable rule or pattern.
- Your setup (rerank a 10-candidate shortlist and choose one demo) is closest to EPR one-shot and Dr.ICL one-shot. In both, one-shot gains exceeded few-shot gains (Break 15.2→23.0; PaLM +1.3 vs +0.2).

### Gaps
- No paper I read evaluates a learned demo retriever on GPT-4-class or 2025–2026 frontier models with a controlled BM25/embedding baseline. I also did not find results for one-of-10 reranking specifically.
- I could not obtain GenICL's numbers or label LLM.

## Q2. Answering-LLM feedback labels vs separate LLM-judge helpfulness labels

### Takeaway
Every primary learned-retriever paper uses outcome-style labels from an LM: likelihood of the gold answer given the demo. None of them uses an LLM judge's opinion of helpfulness, and I found no direct head-to-head comparison of judge labels and likelihood labels for demonstration selection. The closest evidence comes from RAG "utility" work. LLM utility judgments recover measured utility only moderately (selection F1 ≈50–54). Utility is model-specific: a model's own utility-defined passages beat human-gold passages, which beat another LLM's passages.

### Cited Findings
- The candidate score is P_LM(gold y | demo, x) in EPR, UDR, CEIL, LLM-R and Dr.ICL. Se2 uses a sequence-conditioned version of the same score. No paper uses accuracy-of-generated-answer or judge ratings as the main label. — [EPR](https://arxiv.org/abs/2112.08633), [UDR](https://arxiv.org/abs/2305.04320), [CEIL](https://arxiv.org/abs/2302.05698), [LLM-R](https://arxiv.org/abs/2307.07164), [Dr.ICL](https://arxiv.org/abs/2305.14128), [Se2](https://arxiv.org/abs/2402.13874)
- EPR's LM-scored labels beat a "BM25-Oracle" that retrieves by the gold *output*. The authors conclude that "the signal provided by the scoring LM for training goes beyond surface text similarity". — [EPR](https://arxiv.org/abs/2112.08633)
- In LLM-R, a teacher (cross-encoder reward model) trained on LLM-likelihood rankings is a better target than raw likelihoods: 65.7 vs 65.2. The reward model must see the gold answer y+, otherwise performance drops to 63.8. — [LLM-R](https://arxiv.org/abs/2307.07164)
- RAG utility study (2025), covering Llama3.1-8B and Qwen3-8B/14B/32B:
  - LLM self-judgments of which retrieved passages are useful score selection F1 49.8–54.1 against measured utility (answer gain for that LLM), and ranking NDCG@5 of about 60–65 (initial retrieval: about 51–52).
  - Judges *over-select* when no passage is truly useful.
  - Each LLM's own utility set beats human gold, e.g. Llama3.1-8B on NQ 80.30 vs 70.46. Only about half of human-gold passages are in the LLM-specific utility sets.
  - Cross-family overlap of utility sets is lower than within-family overlap.
  - Weaker models often do better with passages selected by stronger LLMs.
  - — [LLM-Specific Utility for RAG](https://arxiv.org/html/2510.11358v2)
- Earlier work found LLMs can distinguish utility from relevance, and that utility judgments guide evidence selection better than relevance judgments. — [Are LLMs Good at Utility Judgments?](https://ar5iv.labs.arxiv.org/html/2403.19216)

### Inferences
- Three frontier judges ranking "helpfulness" produce a *perceived-utility* signal. The RAG evidence suggests this agrees with measured utility only moderately (F1 ~0.5) and is biased toward finding something helpful even when nothing is. Averaging ranks from three judges reduces noise but does not fix this shared bias toward labeling something helpful.
- Measured-outcome labels (the answering model's accuracy or gold likelihood with each candidate vs a no-demo baseline) are the label type that every successful paper uses. Collecting a sample of these labels to check the judge labels against would directly test whether the Steam-task failure comes from mismatched labels.

### Gaps
- I found no paper that trains a demo retriever on LLM-judge helpfulness ratings and compares it with likelihood or accuracy labels on the same task.

## Q3. Transfer from a small scoring LM to much larger or stronger LLMs

### Takeaway
Retrievers trained with small scorers transfer to other models in the same pre-instruction-tuning family: GPT-Neo-trained retrievers help GPT-J, GPT-3, Codex and Davinci-003. The gain shrinks or vanishes on chat-tuned and strongest models: +0.4 on gpt-3.5-turbo, about 0 on Codex GeoQuery for EPR, +0.2 few-shot on PaLM-540B. LLM-R finds the choice of *ranking* LLM matters much less than the *evaluation* LLM.

### Cited Findings
- EPR (GPT-Neo scorer): GPT-3 MTOP 52.5→62.6 and Codex 60.6→66.1. The gains survive at 175B. — [EPR](https://arxiv.org/abs/2112.08633)
- UDR (GPT-Neo-2.7B scorer): Text-Davinci-003 SMCalFlow 55.0 (BM25) → 64.7, a +9.7 gain, about as large as on GPT-Neo itself (+15.7). E2E gains are small at every size (+3.0 on Davinci-003). — [UDR](https://arxiv.org/abs/2305.04320)
- LLM-R (LLaMA-7B scorer) gains over BM25 fall with model strength: +7.4 on GPT-Neo-2.7B, +4.2 on LLaMA-13B, +0.4 on gpt-35-turbo (with some categories negative). — [LLM-R](https://arxiv.org/abs/2307.07164)
- CEIL: on Codex, TopK-BERT 91.79 vs EPR 91.70 vs CEIL 93.21 (GeoQuery standard). The kNN baseline is already strong. — [CEIL](https://arxiv.org/abs/2302.05698)
- Se2's margin over BM25 at 1-shot is +15.8 on GPT2-XL, +17.4 on GPT-Neo and +14.5 on LLaMA2-7B. At 16-shot on LLaMA2-7B it is +8.2. — [Se2](https://arxiv.org/abs/2402.13874)
- Dr.ICL on PaLM-540B: +1.3 one-shot, +0.2 few-shot over GTR. — [Dr.ICL](https://arxiv.org/abs/2305.14128)
- A secondary source states that RL-based example-selection gains faded on larger GPT-3 models, attributed to emerging capabilities. This is not verified against the primary paper. — [Emergent Mind overview](https://www.emergentmind.com/topics/in-context-exemplar-selection), [Active Example Selection](https://arxiv.org/pdf/2211.04486)

### Inferences
- Gains survive transfer best on structured-output tasks (semantic parsing), where demos supply copyable output structure. They are weakest on tasks a strong model already does well zero-shot. A rule-following ranking task looks more like the first case, and preference prediction (Steam) more like the second, or like a task where per-user signal matters more than any demo.
- Your scorers are trained on frontier-judge labels and the answering model is a frontier LLM, so the small-scorer transfer gap does not directly apply. The relevant gap is judge-perceived helpfulness versus the answerer's actual benefit (Q2).

### Gaps
- No controlled study I found measures learned-retriever gains on GPT-4o, Claude or Gemini-class models against embedding kNN.

## Q4. Graded vs binary vs rank-normalized targets; cases where no demo helps

### Takeaway
Graded or listwise targets consistently beat binary top-k/bottom-k contrastive labels, by about 0.5–2.7 points in ablations. Rank-normalized targets (UDR's rank weights, CEIL's rank-scaled margins, LLM-R's reward-model distillation) beat raw likelihoods, because raw likelihood scales vary widely across queries. None of the main papers explicitly handles "no demo helps": labels are relative rankings within each query's shortlist. Utility-based RAG work shows this produces over-selection.

### Cited Findings
- UDR: removing the listwise LambdaRank-style loss drops the average from 58.4 to 55.7. Weights are w = max(0, 1/r_i − 1/r_j), so the ranking is based on ranks, not raw scores. — [UDR](https://arxiv.org/abs/2305.04320)
- CEIL: a pairwise margin with ξ = γ·rank gap (γ=1/|C_i|, ξ∈[0,1]), with scores normalized by the per-instance range c_i. It was motivated by InfoNCE treating all negatives the same. — [CEIL](https://arxiv.org/abs/2302.05698)
- LLM-R ablations: binary contrastive on LLM-ranked candidates 64.9; raw log-likelihood as soft target 65.2; reward-model soft target 65.7. Raw scores are "concentrated in a very narrow range" for some queries. — [LLM-R](https://arxiv.org/abs/2307.07164)
- EPR uses binary top-5/bottom-5 out of 50. Its one-shot oracle analysis shows a large headroom between EPR and the LM-oracle (23.0 vs 33.3 on Break one-shot), and some correct candidate exists for 53.6%. — [EPR](https://arxiv.org/abs/2112.08633)
- A per-query "best-of-10 random" baseline in Se2 (64.7 paraphrase avg) beats BM25 (58.0). Variance among candidates is large, but a learned selector (75.3) captures more than random best-of-10. — [Se2](https://arxiv.org/abs/2402.13874)
- Utility study: when a query has no truly useful passage, listwise LLM judges over-select. For queries the model already knows, gold passages give no benefit and can slightly hurt. On NQ, Llama3.1-8B with top-20 retrieval scores 85.41 on known queries vs 42.62 on unknown ones. — [LLM-Specific Utility for RAG](https://arxiv.org/html/2510.11358v2)
- GenICL's abstract motivates a generative objective by the mismatch between surrogate objectives and the true ICL objective. A search summary attributed to it the claim that only a minority of candidates actually improve ICL; I did not verify that in the paper. — [GenICL](https://arxiv.org/abs/2505.19966)

### Inferences
- Averaged judge ranks over 10 candidates are a rank-normalized target, which fits the best-performing objectives (listwise/LambdaRank or KL to a softmax over ranks). But rank targets *always* name a "best" candidate, even when every candidate is useless or harmful. Adding a "no-demo" option to the list, or an absolute utility margin (score of a demo minus the no-demo baseline), would let the scorer abstain. This would likely matter most on tasks like Steam preference, where demos from other users may not help.
- Measuring per-query variance in answer accuracy across the 10 candidates would show whether there is headroom to learn. If outcomes barely vary across candidates, no reranker can win. EPR's LM-oracle and Se2's best-of-10 are the reference analyses.

### Gaps
- I found no paper that trains a demo selector with an explicit "abstain/no-demo" class or a margin against the zero-shot baseline.
- I found no study comparing averaged multi-judge ranks against single-judge or outcome labels.
