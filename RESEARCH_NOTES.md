# Research workbook — agentic_crag V6.1 (12 December 2026)

## Baseline evidence (not a published result)

The existing **V6 benchmark completed 82/100 queries** with 76.8% Agentic CRAG versus 91.5% Linear RAG judged passes, 4.509s versus 0.688s mean pipeline latency, 69.9% candidate chunk removal, and zero web searches among completed cases. **18 queries were unscored** due to infrastructure/model output errors. Those percentages use only successfully completed queries and are not a complete 100-query performance estimate. The original 78-query V5 result used a different subset and cannot be compared directly without pairing IDs. The V6 82-query outcome motivated the changes but **does not validate V6.1**.

## Uploaded papers studied

1. **Jeong et al., Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity**, NAACL 2024, pp. 7036–7050. The paper learns a query-complexity classifier to select among zero, single, and multi-step retrieval. Its **Limitations** section notes automatic labels may be wrong and an ideal-vs-trained classifier gap remains. We do not reproduce its trained classifier. We test an *explainable, zero-cloud-call* routing rule first, then plan a learned ablation with held-out labels. https://aclanthology.org/2024.naacl-long.389/
2. **Agrawal et al., SCMRAG: Self-Corrective Multihop Retrieval Augmented Generation System for LLM Agents**, AAMAS 2025, pp. 50–58. Figure 1 and Algorithms 1–2 describe graph-based claim/entity retrieval and corrective evidence acquisition. The multihop graph retrieval section explicitly selects top-n=6 after navigating bridge topics/targets. Its ablation reports the importance of the knowledge graph on MRAG. This package does **not** claim to implement SCMRAG or its dynamic knowledge graph. A lightweight, optional provenance/entity graph is a *future research experiment* only. https://ifaamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p50.pdf

## Additional related work to avoid overstating novelty

- **Corrective Retrieval Augmented Generation (CRAG)** (Yan et al., 2024): retrieval-evaluator confidence and correction routing are already established; our grading/router combination is not inherently new. https://arxiv.org/abs/2401.15884
- **Late Chunking** (Günther et al., 2024): contextualized embeddings before chunk pooling; warns that short independent chunks lose discourse context. Our neighboring-window recovery is a simpler alternative, **not a reimplementation of late chunking**. https://arxiv.org/abs/2409.04701
- **Decompose, Estimate, Select: Coverage-Aware Context Construction for Long-Form RAG** (Oct. 2026 preprint): directly explores coverage-aware subquestion selection. Thus, claim-level coverage selection alone is unlikely to be novel. https://arxiv.org/abs/2610.40314
- **GRASP: GRanularity-Aware Search Policy for Agentic RAG** (2026): retrieval-granularity-aware control is an active research line. https://aclanthology.org/2026.findings-emnlp.1226/

## Main testable hypotheses — NOT findings

**H1: Granularity at a fixed evidence budget.** Indexing 250-character chunks and selecting six may improve **gold passage recall** and preserve useful evidence relative to 500/3, but small chunks may split facts, increase index size and increase per-chunk grading cost. Test 500/3 vs 250/6 with the same corpus, frozen judge and matched query IDs. Compare average context length actually sent, query-level accuracy, source retention, hallucination rate, and p95 latency.

**H2: Adjacency rescue.** When the small selected span lacks sentence closure, neighboring passage recovery on the same file/page may improve multi-fact completeness. Test 250/6 with neighbor window 0 vs 1. **Record the number of added chunks and context tokens**; do not claim the method reduces tokens by default.

**H3: Separate answer completeness from document relevance.** A query-specific coverage decision (facts/slots requested) may prevent false rejection and unnecessary web calls. Test an optional coverage-ledger (e.g., asked-for facts -> supported source IDs, missing facts) against a binary sufficiency flag. A robust implementation will need held-out labels; this iteration only introduces the necessary source-retention metrics and flagged lexical rescue.

**H4: Authority-aware fallback.** Original-query source intent (public, project-specific, restricted) should govern web permission, not a weak grader's scope label. Test web answer recovery and incorrect **web-attributed project facts** separately. A source URL or citation is *not* independent authentication.

**H5: Conditional verification.** Cheap citation/numeric checks may predict which answers need a full semantic verifier. V6.1 records them in SHADOW mode and **never skips verification**. Before permitting a fast path, independently label verifier false negatives on a held-out set including adversarial and web cases.

## Research gaps worth investigating, with novelty caveats

1. **Joint evidence budget + source authority + completeness**: optimization of *answer-critical coverage at bounded total characters*, with public-web source provenance and an SLM grader. Related methods already cover several individual elements; originality would require a clearly new control objective and strong ablation gains.
2. **Calibrated SLM abstention rather than binary relevance**: distinguish malformed JSON, missing evidence, partial support, and model uncertainty. Test whether these calibrated states improve correctness under a fixed number of GPU seconds/API tokens.
3. **Hierarchical evidence without a full graph**: optional chunk-to-parent/neighbor links versus a costly LLM-generated graph, especially on multi-hop questions. Compare with SCMRAG and late-chunking alternatives rather than claiming the approach is new.
4. **Risk-aware verification calibration**: measure empirical false-negative rate of lightweight checks under document distribution shift; no accuracy sacrifice without out-of-sample safety evidence.

## Study protocol / minimum scientific standard

- Freeze `test_queries.json` (existing 100) for regression. **Do not use these 100 reference answers to tune a classifier or prompts and then claim independent test performance**.
- Use a separately labelled development set for thresholds/complexity rules, and a fresh held-out set for publication. For realistic research add at least one external multihop benchmark, diverse domains, fact recall and paraphrased/adversarial queries.
- **Coverage warning:** Under the current V6.1 zero-training rules, the existing 100-question suite classifies about **84 simple, 16 moderate, and zero complex** questions. This suite cannot validate the complex/multihop branch. Add genuinely complex independent queries before asserting adaptive gains. These counts are a classifier diagnostic, not ground-truth complexity labels.
- A/B/C/D chunk ablations defined in README; index every configuration independently, with corpus hashes and a fixed reranker/generator.
- Report matched IDs, completed and unscored counts, per-category task+grounding accuracy, safe refusal, local/web citation support, before-grade retrieval hit, after-grade retained gold, source coverage, latency mean/p50/p95, API calls, and input/output tokens. Multiple random seeds or reruns and confidence intervals when possible.
- **Manual or independent blind judging** is essential: the present Groq GPT-OSS-20B generates and judges responses, so automated scores may be biased. Do not interpret automatic source-hit as proof that claims are supported.
- Test privacy/prompt-injection boundaries separately; do not put real confidential documents or unredacted API keys in public GitHub or send them through the cloud benchmark baseline.

## What this edition actually implements

- Six nodes preserved; public web fallback route fixed independently of Qwen scope.
- 250/25 local character chunks, default six selected (8 for complex), 24 hybrid candidate pool, cross-encoder reranking.
- Qwen returns short JSON for evidence selection/completeness/refinement; fallback kept explicitly marked degraded/partial; lexical rescue never asserts full support.
- Optional adjacent evidence expansion inside the same source/page; full LLM verification still active; lightweight checks logged only.
- 100-query dataset unchanged; ablation parameters fingerprinted; standalone paired run comparison script; no model training, knowledge graph, verifier-skipping, or proven improvement claimed.
