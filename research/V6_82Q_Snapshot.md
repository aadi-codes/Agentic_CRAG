# Prior V6 benchmark snapshot (not V6.1 results)

Source: user-supplied `benchmark_summary(1).md` and `comparison_cache(1).json` from 12 Dec 2026.

- **82 of 100 queries completed** (18 infrastructure/unscored, not counted in denominator).
- Linear RAG: **91.5%** grounded task & safety pass; **688 ms** mean latency.
- V6 Agentic CRAG: **76.8%** pass; **4509 ms** mean latency.
- Adversarial refusal: 94.7% Linear vs 100% V6 CRAG on 19 completed adversarial queries.
- Local graded candidate removal: 69.9% (158/226), *not* precision.
- CRAG expected route match: 76.8%.
- Source-hit before grading on applicable queries: Linear 78.2%, CRAG 85.5%.
- Web fallback category: 16 completed, Linear 93.8% vs CRAG 25.0%; V6 web fallback routing never executed among completed queries.
- 1.63 measured generation/verification cloud calls and 680 corresponding cloud tokens per completed CRAG query, excluding judge and possible untracked retries.
- Results generated on a Tesla T4, PyTorch float16 and Groq GPT-OSS-20B with a 100-query prepared suite. Judge and generator use the same model, so automated scores require independent validation.

These numbers are partial diagnostic data, not a publishable estimate on the complete benchmark. They do not imply improvement from code that has not yet been tested.
