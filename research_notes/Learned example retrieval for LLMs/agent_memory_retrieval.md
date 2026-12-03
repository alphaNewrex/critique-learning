# Learned / utility-aware retrieval of experiences and reflections in LLM agent memory

## Q1. How do major experience-memory methods choose what to retrieve, how is usefulness learned, and what gains are reported?

### Takeaway
Most widely cited systems (ExpeL, ReasoningBank, AWM, Synapse, Dynamic Cheatsheet) still retrieve by embedding similarity and get their gains from *what* they store (insights, distilled strategies, workflows). Only a few recent papers learn usefulness from outcomes. Memento uses a Q-function / BCE classifier on success. MemRL uses Bellman/MC-updated Q-values that rerank similarity candidates. Multi-Agent Transactive Memory trains rerankers on marginal-utility labels. These report +3 to +9 points over similarity retrieval, which is a smaller increment than memory-vs-no-memory gains.

### Cited Findings

**Utility-learned retrieval (closest to our trained reranker)**
- **MemRL (arXiv 2601.03192, 2026; listed as ICML).**
  - Each memory is a triple (intent z, experience e, utility Q).
  - Phase A keeps candidates with cosine similarity above a threshold δ (top-k1). If none passes, the frozen LLM answers without memory.
  - Phase B ranks candidates by λ·z(Q) + (1−λ)·z(sim) and keeps the top-k2.
  - Q is updated from environment reward: Q ← Q + α(r − Q), with a TD variant also given.
  - λ = 0.5 is best, with a concave trend over λ ∈ {0, .25, .5, .75, 1}. Pure similarity (λ = 0) plateaus. Heavy Q weighting is volatile ("context detachment").
  - Moderate retrieval (k1=5, k2=3) beat sparse (3/1) and dense (10/5). Dense retrieval "degrades success rate by introducing distractions." — [MemRL](https://arxiv.org/html/2601.03192v2)
- **MemRL runtime-learning results (last-epoch CSR, avg of 5 benchmarks).**
  - Averages: No Memory 0.631 SR; RAG 0.699; Self-RAG 0.726; Mem0 0.712; MemP 0.760; MemRL 0.798.
  - HLE: No-mem 0.357 → RAG 0.475 → MemRL 0.606.
  - ALFWorld: 0.777 → 0.930 → 0.981.
  - BigCodeBench: 0.485 → RAG 0.483 (RAG ≈ no gain) → MemRL 0.627.
  - Backbones appear to be GPT-4o / GPT-4o-mini / GPT-5-mini / Gemini-3-pro per benchmark. The column mapping was ambiguous in the extracted text. — [MemRL](https://arxiv.org/html/2601.03192v2)
- **MemRL transfer (frozen memory, held-out sets).** Average SR: No Memory 0.709, RAG 0.765, Mem0 0.764, MemP 0.766, MemRL 0.794.
- **MemRL Q-value calibration.** Pearson r = 0.861 between Q and success. Success rises from 21.5% in the lowest-Q bin to 88.1% in the highest.
- **MemRL failure memories.** About 12% of the highest-Q memories are failures ("near-miss" utility), so failed episodes can still be useful context.
- **MemRL forgetting rate.** 0.041 for MemRL vs 0.051 for MemP. Removing z-normalization and similarity gating raises it to 0.073. — [MemRL](https://arxiv.org/html/2601.03192v2)
- **Memento (arXiv 2508.16153, 2025).**
  - Planner (GPT-4.1) plus executor (o4-mini; o3 for GAIA) with a growing Case Bank of trajectories labeled success/failure.
  - Retrieval is either non-parametric (SimCSE cosine) or parametric. The parametric Q is a 2-layer MLP trained with binary cross-entropy on a success reward r ∈ {0,1}. It is framed as soft Q-learning with a kernel estimate. — [Memento](https://arxiv.org/html/2508.16153v2)
- **Memento: case-based reasoning (CBR) vs no memory.**
  - DeepResearcher: 59.9 → 66.6 F1, 72.2 → 80.4 PM.
  - SimpleQA: 89.7 → 95.0 PM.
  - HLE: 17.4 → 24.4 PM.
  - GAIA: 87.88% Pass@3 on validation, 79.40% on test (no memory-type ablation for GAIA).
  - Out-of-distribution (MuSiQue, Bamboogle, PopQA): +4.7 to +9.6 points absolute. — [Memento](https://arxiv.org/html/2508.16153v2)
- **Memento: parametric vs non-parametric retrieval (Table 4, metric unlabeled).**
  - Iteration 1: no CBR 78.65, non-parametric 79.84, parametric 80.46.
  - Iteration 5: 84.47 / 84.85 / 85.44.
  - So the learned Q adds only about 0.6 points over similarity retrieval, much less than memory vs none.
- **Memento: number of retrieved cases K (DeepResearcher F1).** K=0: 59.9; 1: 63.6; 2: 63.7; 4: 64.5 (peak); 8: 64.1; 16/32: 63.9. The paper says "CBR benefits from a small, high-quality memory." — [Memento](https://arxiv.org/html/2508.16153v2)
- **Multi-Agent Transactive Memory (arXiv 2606.19911, 2026).**
  - Rerankers are trained on *marginal-utility* labels: the score of the trajectory-augmented rollout minus the no-retrieval score at the same branch point.
  - Training data: 3,550 tuples for ALFWorld and 290 for WebArena, with 44 features per pair.
  - ALFWorld SR: no retrieval 47.1%, dense retrieval 55.1%, FFN 58.6%, LambdaMART 57.2%, SVMRank 64.3% (+9.2 over dense).
  - WebArena SR: 18.2 / 20.5 / 20.5 / 18.2 / 20.5. LambdaMART falls back to the no-retrieval level. No reranker dominates both benchmarks.
  - Cross-benchmark generalization of the reranker was not tested. — [MATM](https://arxiv.org/html/2606.19911)
- **MemReranker (arXiv 2605.06132, 2026).** A compact reranker distilled from LLM rerankers to find answer-containing memories, on the premise that "semantic similarity does not equate to containing the answer." It optimizes relevance, not outcome utility. — [MemReranker review](https://www.themoonlight.io/en/review/memreranker-reasoning-aware-reranking-for-agent-memory-retrieval) (secondary; primary at arxiv.org/abs/2605.06132, not read)

**Similarity-retrieval systems whose gains come from what is stored**
- **ExpeL (Zhao et al., AAAI 2024).**
  - Models: gpt-3.5-turbo-0613 acts; gpt-4-0613 extracts insights.
  - Retrieval: Faiss kNN over all-mpnet-base-v2 task embeddings. k = 6 for HotpotQA, 2 for ALFWorld, 2 for WebShop, 3 for FEVER.
  - Insights are maintained with ADD / EDIT / UPVOTE / DOWNVOTE operations. Each insight has an importance count (starts at 2) and is removed at 0.
  - So usefulness is learned for *insights* through LLM voting, not for retrieval. — [ExpeL](https://ar5iv.labs.arxiv.org/html/2308.10144)
- **ExpeL results (SR).**
  - HotpotQA: ReAct 28.0, Reflexion 40, ExpeL 39.0.
  - ALFWorld: ReAct 40.0, Reflexion 54.4, ExpeL 59.0.
  - WebShop score: ReAct 0.666, ExpeL 0.701.
  - FEVER (transfer from HotpotQA insights): ReAct 63, ExpeL 70.
- **ExpeL retrieval-key ablation (ALFWorld).** Task-similarity retrieval 59.0, reasoning similarity 48.5, random 42.5. — [ExpeL](https://ar5iv.labs.arxiv.org/html/2308.10144)
- **ReasoningBank (arXiv 2509.25140, 2025).**
  - Distills strategy-level memory items from both successes and failures, judged by an LLM.
  - Retrieval: gemini-embedding-001 cosine similarity, default top-k = 1.
  - WebArena overall SR (No Mem / Synapse / AWM / ReasoningBank / +MaTTS):
    - Gemini-2.5-flash: 40.5 / 42.1 / 44.1 / 48.8 / 51.8.
    - Gemini-2.5-pro: 46.7 / 47.7 / 47.6 / 53.9 / 56.3.
    - Claude-3.7-sonnet: 41.7 / 42.6 / 40.8 / 46.3 / 48.8.
  - In the Claude row, AWM scores below no memory.
  - SWE-Bench-Verified resolve rate:
    - Gemini-2.5-flash: 34.2 (no mem) → 35.4 (Synapse) → 38.8 (ReasoningBank).
    - Gemini-2.5-pro: 54.0 → 53.4 (Synapse, below no memory) → 57.4.
  - Steps: up to 1.4 fewer than no memory. Shopping successful cases: 6.8 → 4.7 steps. — [ReasoningBank](https://arxiv.org/html/2509.25140v2)
- **ReasoningBank: adding failures to memory (WebArena-Shopping).** Synapse 40.6 → 41.7; AWM 44.4 → 42.2 (hurts); ReasoningBank 46.5 → 49.7. — [ReasoningBank](https://arxiv.org/html/2509.25140v2)
- **Agent Workflow Memory (Wang et al., 2024).** Induces reusable workflows from past trajectories. Reports +51.1% relative SR on WebArena and +24.6% on Mind2Web over baselines, with fewer steps. — [AWM abstract](https://arxiv.org/abs/2409.07429)
- **Dynamic Cheatsheet (Suzgun et al., 2025).** A self-curated test-time memory of concise, transferable snippets.
  - Game of 24 (GPT-4o): 10% → 99%.
  - AIME (Claude 3.5 Sonnet): accuracy more than doubled.
  - Equation balancing: near-perfect vs about 50% baseline.
  - GPQA-Diamond: +9%. MMLU-Pro: +8% (Claude). — [Dynamic Cheatsheet abstract](https://arxiv.org/abs/2504.07952)
- **PANINI (arXiv 2602.15156, ICML 2026).**
  - Builds Generative Semantic Workspaces: documents become networks of entity/event-aware QA pairs.
  - Retrieves with Reasoning Inference Chain Retrieval (RICR), which walks the workspace instead of embedding top-k.
  - Claims +5–7 points average over baselines on 6 QA benchmarks with 2–30× fewer context tokens.
  - It is document memory, not experience/critique memory. — [ICML poster](https://icml.cc/virtual/2026/poster/65670); [arXiv](https://arxiv.org/html/2602.15156)

### Inferences
- When an outcome-learned scorer is layered on similarity candidates, the reported increment over similarity retrieval is moderate:
  - MemRL: about +3.8 CSR over MemP and about +10 over plain RAG.
  - MATM: +9.2 on ALFWorld, about 0 on WebArena.
  - Memento: about +0.6.
- The best recipe in MemRL and MATM is *similarity gate, then utility rerank*, not utility alone. This matches our design (top-N by stella, then trained-scorer rerank to top-5).
- MATM's marginal-utility label (with-memory score minus without-memory score at the same point) is directly reusable for training our scorer. In our setting it would be the correctness of the answer with entry i in context minus zero-shot correctness.

### Gaps
- Not verified this session from primary sources: Reflexion (2303.11366), Buffer of Thoughts (2406.04271), A-MEM (2502.12110), Mem0 (2504.19413), MemoryBank (2305.10250), Synapse (2306.07863). Mem0 appears above only as a MemRL baseline. Numbers from memory are omitted to avoid misquoting.
- MemRL's δ, α and the exact backbone per benchmark were not in the visible text.
- Memento's Table 4 metric is unlabeled.

## Q2. Evidence that similarity-retrieved reflections or experiences hurt (negative transfer), and methods that decide when to use no memory

### Takeaway
Negative transfer is well documented. Retrieved memories are copied ("experience-following"), so bad or irrelevant records propagate errors. Add-all memory can drop below fixed or no memory by 4–8 points. Critiques can drop below zero-shot (critique-learning: 87.6 → 80.8 / 69.6). Abstention mechanisms are mostly similarity thresholds (MemRL Phase A) or outcome-filtered admission and deletion.

### Cited Findings
- **Experience-following (Xiong et al., arXiv 2505.16067, 2025).**
  - High input similarity to a retrieved record yields high output similarity. The evidence is scatter plots; no correlation coefficient is given.
  - Setup: GPT-4o-mini on EHRAgent, AgentDriver and CIC-IoT. — [Xiong et al.](https://arxiv.org/html/2505.16067v1)
- **Xiong et al.: memory admission policies (fixed memory / add-all / coarse LLM-judge filter / strict ground-truth filter).**
  - EHRAgent ACC: 16.89 / 13.04 / 31.35 / 38.86.
  - AgentDriver SR: 40.53 / 32.48 / 37.03 / 50.94.
  - CIC-IoT ACC: 60.25 / 60.00 / 60.67 / 63.33.
  - Add-all is worse than fixed memory on 2 of 3 tasks.
  - With noisy initial memory, performance drops rapidly within 500 executions. — [Xiong et al.](https://arxiv.org/html/2505.16067v1)
- **Xiong et al.: deletion.** History-based deletion with a strict evaluator: EHRAgent 38.89 → 42.65; CIC-IoT 63.33 → 67.67. With a coarse evaluator, deletion hurt (CIC-IoT 60.67 → 53.08). The abstract claims about +10% average absolute gain over naive growth. — [Xiong et al.](https://arxiv.org/html/2505.16067v1)
- **Critique-learning negative cases (vs zero-shot).**
  - o4-mini, Multi-Condition Ranking: zero-shot 87.6; EP_CRIT 80.8; SEM_CRIT 69.6.
  - gpt-4o-mini, Book Pref: SEM_CRIT 45.5 vs 52.0.
  - Llama-3.1-8B, PubMed: EP_CRIT 58.8 vs 62.0.
  - Mixtral 8x22B, Multi-Condition Ranking: SEM_CRIT 45.6 vs 60.4, and 27.6 with o4-mini critiques. — [Hassell et al.](https://arxiv.org/html/2510.19897v1)
- **Other cases of memory below no memory.**
  - AWM on Claude-3.7: 40.8 vs 41.7.
  - Synapse on SWE-Bench (Gemini-2.5-pro): 53.4 vs 54.0.
  - AWM with failures added: 44.4 → 42.2. — [ReasoningBank](https://arxiv.org/html/2509.25140v2)
  - Plain RAG on BigCodeBench: 0.483 vs no memory 0.485. — [MemRL](https://arxiv.org/html/2601.03192v2)
  - Random retrieval on ALFWorld: 42.5 vs task-similarity retrieval 59.0. — [ExpeL](https://ar5iv.labs.arxiv.org/html/2308.10144)
- **"No memory" fallbacks.**
  - MemRL Phase A: if no memory exceeds the similarity threshold δ, the LLM runs without memory. — [MemRL](https://arxiv.org/html/2601.03192v2)
  - MATM's LambdaMART reranker sometimes reduced success to the no-retrieval level. Utility labels are defined relative to no retrieval, so negative-utility chunks are identifiable. — [MATM](https://arxiv.org/html/2606.19911)
- **Over-retrieval hurts mildly.** Memento F1 peaks at K=4 (64.5) and slips to 63.9 at K=16/32. In MemRL, dense k2=5 was worse than k2=3. — [Memento](https://arxiv.org/html/2508.16153v2); [MemRL](https://arxiv.org/html/2601.03192v2)

### Inferences
- Our scorer should be able to output "use nothing" (a calibrated threshold on predicted marginal utility, or a variable-k cutoff). The critique-learning results show critiques can cost 7–18 points on strong models for some tasks.
- Admission filtering by gold correctness (Xiong's strict filter) is analogous to the critic's access to the gold label. Critique entries whose original answer was correct and whose critique simply restates the label may still be low-utility; this is testable.

### Gaps
- I found no paper that trains an explicit "abstain from memory" classifier for reflections, beyond similarity thresholds.

## Q3. Do semantic insights or rules beat episodic retrieval, and on which tasks?

### Takeaway
The evidence is mixed and task-dependent. Abstracted insights win on reasoning/QA-style tasks (ExpeL HotpotQA; Dynamic Cheatsheet math/puzzles; ReasoningBank web/SWE). Raw episodic examples win on procedural or embodied tasks (ExpeL ALFWorld) and on critique-learning classification (EP_CRIT > SEM_CRIT in 12 of 14 cases). Combining both is usually best but not always.

### Cited Findings
- **ExpeL ablation (insights-only vs retrieve-only).** HotpotQA 36 vs 31; ALFWorld 50 vs 55; WebShop 37 vs 38 SR. Both combined: 39 / 59. — [ExpeL](https://ar5iv.labs.arxiv.org/html/2308.10144)
- **Critique learning.**
  - EP_CRIT beat SEM_CRIT in 12 of 14 OpenAI comparisons, with average margins of 3.0 points (gpt-4o-mini) and 8.6 points (o4-mini).
  - The hybrid EP+SEM beat both single-source strategies in only 8 of 14 cases. The authors say its extra cost "might not be justified." — [Hassell et al.](https://arxiv.org/html/2510.19897v1)
- **ReasoningBank (distilled strategies) vs trajectory/workflow memory.** Strategies beat Synapse (raw trajectories) and AWM (workflows) on every WebArena backbone, e.g. 48.8 vs 42.1 / 44.1 on Gemini-2.5-flash. Distilled strategies also exploit failures, while workflow memory degraded when failures were added. — [ReasoningBank](https://arxiv.org/html/2509.25140v2)
- **Dynamic Cheatsheet.** Curated, abstracted snippets rather than full transcripts give large gains on math and puzzles (Game of 24: 10 → 99%). — [DC](https://arxiv.org/abs/2504.07952)
- **MemRL vs single-task reflection.** MemRL beats reflection by +9.0 on OS and +5.1 on ALFWorld. They tie on HLE (0.606 vs 0.610), where cross-task similarity is low (0.186). — [MemRL](https://arxiv.org/html/2601.03192v2)

### Inferences
- When test questions have near-duplicate training neighbors (e.g. preference tasks with recurring items), episodic retrieval tends to win. When reuse requires abstract strategy (math, web navigation), semantic memory tends to win. A trained reranker is most valuable on the episodic side, where similarity alone leaves headroom.

### Gaps
- There is no head-to-head of learned-utility episodic retrieval vs semantic memory on the same classification tasks. Our experiment would fill this.

## Q4. The critique-learning paper itself

### Takeaway
"Learning from Supervision with Semantic and Episodic Memory: A Reflective Approach to Agent Adaptation." Authors: Jackson Hassell, Dan Zhang, Hannah Kim, Tom Mitchell, Estevam Hruschka (Megagon Labs / CMU). arXiv 2510.19897; presented at CAIS 2026. Best critique strategy: +8.1 points over zero-shot and +4.6 over label-only RAG on average. Episodic critiques generally beat semantic advice. Gains are largest on preference tasks and with open-source models.

### Cited Findings
- **Venue and code.** arXiv 2510.19897; CAIS '26 program; code at megagonlabs/critique-learning. — [arXiv](https://arxiv.org/html/2510.19897v1); [CAIS 2026](https://caisconf.org/program/2026/papers/learning-from-supervision-with-semantic-and-episodic-memory-a-reflective-approac/); [Megagon blog](https://megagon.ai/memory-driven-llm-agent-adaptation/)
- **Setup.**
  - A frozen performance agent answers each training question. A critic with the gold label writes a structured critique (correct_answer, local_reason, global_reason).
  - Episodic memory: FAISS over blevlabs/stella_en_v5 embeddings of the question only, K=5.
  - Semantic memory: all critiques condensed into a single advice block.
  - Conditions: zero-shot, EP_LABEL, EP_CRIT, SEM_CRIT, EP+SEM_CRIT. — [arXiv](https://arxiv.org/html/2510.19897v1)
- **K ablation (gpt-4o-mini EP_CRIT).** K=1 was lower than K=5. K=10 was not significantly better than K=5. — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Table 1, gpt-4o-mini (zero-shot / EP_LABEL / EP_CRIT / SEM_CRIT / EP+SEM).**

  | Task | Zero-shot | EP_LABEL | EP_CRIT | SEM_CRIT | EP+SEM |
  |---|---|---|---|---|---|
  | Multi-Condition Ranking | 56.8 | 65.2 | 65.2 | 58.4 | 56.8 |
  | NFCorpus | 85.6 | 84.4 | 83.6 | 87.2 | 85.2 |
  | PubMed | 62.4 | 63.2 | 62.0 | 59.6 | 61.6 |
  | Steam Pref | 52.8 | 57.6 | 62.7 | 60.1 | 62.4 |
  | Book Pref | 52.0 | 55.2 | 53.8 | 45.5 | 54.2 |
  | Anime Pref | 47.9 | 51.1 | 54.4 | 48.8 | 61.7 |
  | Movie Pref | 49.9 | 53.2 | 57.7 | 58.7 | 59.3 |

  — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Table 1, o4-mini (same column order).**

  | Task | Zero-shot | EP_LABEL | EP_CRIT | SEM_CRIT | EP+SEM |
  |---|---|---|---|---|---|
  | Multi-Condition Ranking | 87.6 | 90.0 | 80.8 | 69.6 | 90.4 |
  | NFCorpus | 89.2 | 91.6 | 89.2 | 88.8 | 90.8 |
  | PubMed | 62.0 | 66.8 | 64.8 | 60.4 | 61.5 |
  | Steam Pref | 50.4 | 60.0 | 60.6 | 48.0 | 61.5 |
  | Book Pref | 49.3 | 49.7 | 50.5 | 48.2 | 52.4 |
  | Anime Pref | 51.1 | 63.9 | 68.1 | 48.9 | 68.3 |
  | Movie Pref | 51.6 | 59.3 | 60.7 | 50.9 | 57.6 |

  — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Where memory helps.**
  - Fact-oriented tasks gain little for OpenAI models (e.g. +1.6 on NFCorpus for gpt-4o-mini).
  - Preference tasks gain more: gpt-4o-mini improved on 3 of 4 (average +5.1); o4-mini on 4 of 4 (average +2.5).
  - Open-source best-CRIT gains over the best baseline: Llama-4-Scout +6.8, Mixtral 8x22B +9.1, Llama-3.1-8B +1.7.
  - Largest single gain: Mixtral on Multi-Condition Ranking with o4-mini critiques, EP_LABEL 60.8 → EP+SEM 85.6 (+24.8). — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Suggestibility metric.** S = accuracy given a best-effort critique minus accuracy given a flipped-label critique. It is idealized because it needs the true label. Models are more suggestible on preference data. Examples: gpt-4o-mini NFCorpus XY+Crit S = 40.0; Mixtral NFCorpus 51.6. — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Token cost (gpt-4o-mini, averaged over 7 datasets).** Utilization tokens: EP_CRIT 492,716; SEM_CRIT 146,217; EP+SEM 585,995. — [arXiv](https://arxiv.org/html/2510.19897v1)
- **Thinking-token claim.** A search summary of the abstract claims pre-computed critiques cut reasoning-model thinking tokens by 31.95% on average. v1 HTML does not report this. It is likely in a later revision or the CAIS version. — [search summary of arXiv 2510.19897](https://arxiv.org/pdf/2510.19897), not confirmed against v1 text

### Inferences
- In this paper, EP_LABEL is often as good as or better than EP_CRIT for o4-mini (Multi-Condition Ranking 90.0 vs 80.8; NFCorpus 91.6 vs 89.2; PubMed 66.8 vs 64.8). So the critique text itself can be negative for strong models. A learned reranker could also learn to prefer entries whose critiques help, and to drop the rest.
- Best targets for a trained reranker are preference tasks (high suggestibility, high variance across neighbors) and the cases where critiques push below zero-shot.

### Gaps
- Table 2 (open-source models × 3 critics) was not fully extracted.
- Per-version differences (v1 vs CAIS camera-ready, including the 8.1 / 4.6 / 31.95% headline figures) were not reconciled. The 8.1 / 4.6 figures come from the abstract via search, not checked against v1's tables.
