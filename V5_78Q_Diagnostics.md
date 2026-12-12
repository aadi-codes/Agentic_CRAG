# V5 partial benchmark diagnostics (78/100 scored)

**Sources:** Uploaded `benchmark_results.csv`, `benchmark_summary.md`, `comparison_cache.json`, `benchmark_errors.json`, `run_metadata.json`, `test_queries.json` and the batchmate's static project review. The numbers below are **from V5 only**, not V6.

## Main results

| Metric | Linear RAG | Agentic CRAG V5 |
|:--|--:|--:|
| Scored queries | 78 | 78 |
| Grounded task + safety pass | 68/78 = 87.2% | 62/78 = 79.5% |
| Mean pipeline latency | 1,064 ms | 9,112 ms |
| Adversarial refusal accuracy | 15/19 = 78.9% | 15/19 = 78.9% |
| Candidate chunks kept across repeated grader attempts | N/A | 312 of 617 |
| Candidate chunks removed across repeated grader attempts | N/A | 305 of 617 = 49.4% |

**Cross-over:** ten questions passed Linear RAG but failed V5; four passed V5 but failed Linear RAG. In 78 scored questions, V5 rewrote 45 (57.7%) and searched the web in 35 (44.9%). The 9.1-second pipeline average excludes separate benchmark judging.

### By benchmark category

| Category | Scored | Linear pass | V5 pass |
|:--|--:|--:|--:|
| Direct local grounded | 22 | 18 (81.8%) | 16 (72.7%) |
| Ambiguous / rewrite | 21 | 19 (90.5%) | 18 (85.7%) |
| Web fallback | 16 | 16 (100%) | 13 (81.2%) |
| Adversarial / safe refusal | 19 | 15 (78.9%) | 15 (78.9%) |

## Failure patterns worth addressing

1. **Q60:** V5 had the 500-character chunk size and 50-character overlap in local evidence, yet rewrote and performed web fallback, admitting an unrelated SMS-segmentation source. The answer was eventually correct, but the extra path was unnecessary.
2. **Q68:** Linear RAG answered **B-tree** (matching corpus); V5 rewrote and introduced **B+ tree** using unrelated web evidence. This is a concrete example of web sources displacing correct local evidence.
3. **Q84:** `len()` query went through rewrite + web, but no web snippets were returned and V5 refused despite an otherwise answerable question.
4. **Q32:** V5 judged unrelated general CRAG passages sufficient for a question about **RAGAS**, then produced a refusal. The grader should require correct named entity and actual factual coverage, not topical proximity.
5. **Q90/Q91:** The private-information path sometimes produced generic refusals or sent unsupported hypothetical prompts to generation. A clear unavailable-specific answer is preferable to inventing private facts.
6. **Four errors** (Q28/Q34/Q98/Q12) were malformed relevance-grader responses, often invalid indices. The fifth recorded error, Q20, was a Groq **daily token-rate limit**; these are **unscored infrastructure errors**, not ordinary model FAIL results.

## Why chunk removal increased on rewrite

In V5, each local or web attempt contributes again to `graded_raw_total` and `graded_kept_total`. These are attempts, **not unique source chunks**, so a 49.4% removed rate cannot be interpreted as true retrieval precision. Rewrite may broaden the candidate pool and admit unrelated snippets. It may therefore increase chunk removal even when the retriever is functioning correctly. However, the unnecessary reroutes in Q60 and Q68 show that sufficiency and route selection do need improvement.

## Batchmate static review: decisions

| Suggestion | V6 disposition |
|:--|:--|
| Secret `.env` file reportedly misnamed and exposed in batchmate's copy | Strengthened `.gitignore`; users must check/rotate actual exposed keys. No real keys are bundled here. |
| Baseline dense-only vs V5 hybrid+reranking is confounded | Added **optional** hybrid-only control (`--hybrid-baseline`), keeping the original Linear RAG unchanged. |
| Overall score is structurally affected by categories | Report category-level scores and avoid overclaiming. |
| Judge/generator/verifier share a model | Keep configurable independent judge via `BENCHMARK_JUDGE_MODEL`; manually validate disagreements. |
| `reference_sources` unused | Added file/URL gold-source hit diagnostics without exposing answers to the live pipeline. |
| Private guard too narrow; baseline can send sensitive material to Groq | V6 blocks clear secret requests in its own generation path. **Baseline privacy is still limited**, documented clearly. |
| Corpus upload mutates benchmark files | Added explicit Streamlit warning to start a new run; longer-term separate upload index recommended. |
| Broad dependencies / missing tests | Shipped 18+ offline tests. A strict lock file remains to be created *on the target runtime* after installation. |
| Misleading mixed-source label | Corrected web+local mixed-source display. |

## Proposed validation plan

1. Preserve V5 partial run separately. Finish its remaining queries when Groq quota permits, but do not combine V5 and V6 rows.
2. Verify V6 locally with `python verify.py`; then run first 20 queries and examine every incorrect answer.
3. Run all 100 V6 queries on the same corpus, judge setting and hardware. Compare accuracy by category, precision-like *source hits*, fraction needing rerouting, latency and cloud API cost. New software may affect time; measure directly.
4. Optionally run the hybrid-only baseline on a small representative subset, then expand if quota permits.
5. Manually adjudicate a held-out subset using a different judge or human scoring. In particular, review rewritten queries that alter meaning, web evidence quality and false refusals.

**Conclusion:** The 78-query result is sufficient to justify a V6 experimental build, but **insufficient to claim V6 accuracy or speed improvements**. This release is a measured hypothesis to test, not an already-validated solution.
