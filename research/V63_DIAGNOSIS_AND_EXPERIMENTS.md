# V6.3 diagnosis, changes and research experiment plan

## Why V4 reports higher accuracy

**Observed source artifacts:** `CRAG_V4a_Full_Project.zip` contains a complete 40/40 benchmark. Its summary reports 33/40 CRAG passes (**82.5%**) and 31/40 Linear passes (**77.5%**), with mean CRAG latency **14,990 ms**. It uses **Groq `openai/gpt-oss-20b` to grade evidence**, not local Qwen 3B. Its default text-chunk size was **500 characters / 50 overlap**. Later V6.2 20-query runs used **local Qwen 3B** plus 250/25 child chunks and a smaller budget; the latest complete repeated 20-query run scored 14/20 CRAG (**70%**) and 17/20 Linear (**85%**), with mean CRAG latency **4.08 seconds**.

**Interpretation:** Data corpus, 40/20 query populations, grading model, retrieval budget and prompt/routing logic all changed. Therefore the difference is **not attributable to chunk size alone**. V6.2 traces show missing answer-bearing passages, some unwanted rewrites or web searches, unsupported refusals, and search-provider failures. Historical source-hit is file-level and may overstate actual answer-span coverage. More rigid verification can reduce apparent correctness by refusing claims that Linear RAG answers from unsupported parametric knowledge; correctness and grounding must be reported separately.

## V6.3 hypotheses (unvalidated)

1. **H1: Restoring 500/50** and retaining larger coherent evidence will improve answer-span recall versus 250/25 with similar context budgets.
2. **H2: Soft-evidence retention** (Qwen positive passages + top two cross-encoder candidates) will prevent local Qwen false negatives from causing answerable refusals, at the cost of some noise.
3. **H3: Selective large-grader escalation** only for uncertain local project evidence will recover part of V4's accuracy advantage without the cost of calling the cloud grader for every question.
4. **H4: Cross-encoder reranking of web snippets** will reduce irrelevant web references produced by shallow lexical matching (e.g., ambiguous “One Piece” results) without more cloud calls. Logit cutoff is not calibrated and must be evaluated.
5. **H5: Precise answer-first generation + completeness-oriented verification** will reduce “grounded but incomplete” responses.

## Controlled tests

| Experiment | Chunk config | Grader escalation | Local web reranking | What it isolates |
|---|---|---|---|---|
| A | 500/50, k 4/5/6 | off | on | Larger evidence, local-only grading |
| B | 500/50, k 4/5/6 | project_only | on | Cost/benefit of selective larger grader |
| C | 250/25, k 6/6/8 | project_only | on | Fine vs coarse chunks, with neighbor context |
| D | 500/50, k 4/5/6 | project_only | off | Benefit of semantic filtering on public web excerpts |

These experiments must use the **same** query list and corpus. Web-provider availability, cached model versions, judge, hardware, failure handling, and API quotas must be recorded. A test-dependent optimization or tuning on the 20 cases is insufficient to claim novelty or generalization. Add an independent blind test set and multi-hop benchmark before publication.

## Research risks and next evaluation metrics

- For each question, measure **answer-bearing span recall** in retained evidence, not only source filename hit, and label it with independent evidence annotations.
- Report **correctness**, **groundedness**, **complete response rate**, **safe refusal precision and recall**, **query complexity**, **web provider success/error**, **rewrite usefulness**, **API calls** and **token usage** separately.
- Compare against *dense-only Linear RAG*, *hybrid-only RAG*, *V4 historical architecture when re-run under the same corpus/queries*, and *V6.2* with the same judging criteria.
- Test run-to-run variance and inspect disagreements manually. A single judge using the same model as answer generation is not independent.
- Avoid claiming that a high chunk rejection percentage implies efficient or correct evidence filtering.

Potential research framing: **Evidence-aware, complexity-conditioned corrective retrieval with selective grader escalation under a constrained context and API budget**. This is a hypothesis combining established methods, not yet a confirmed novel result. Adaptive-RAG and self-corrective RAG already explore complexity-aware routing and correction.
