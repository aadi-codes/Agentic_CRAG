# V6.2 — Accuracy/Latency Balance (Unvalidated Research Build)

## Diagnosed from V6.1 20-query benchmark

- 20/20 queries completed, empty error JSON. Linear RAG 17/20, CRAG 12/20.
- 0/5 web-category passes; DDGS returned no useful evidence in multiple cases.
- Q67: top evidence contained circuit breaker / 2% but Qwen kept unrelated experiment protocol. Protected top-ranked evidence addresses this *failure mode*, not guaranteed a pass.
- Q47: wrong component names were accepted as verified. Tighter exact-terminology instructions and parent context aim to reduce this; an independent evaluator remains necessary.
- Q57: final answer omitted the requested technical name. Generator prompt now emphasizes named entities.

## Architecture

Keep the original **six LangGraph nodes**. Dense + BM25 and cross-encoder reranking unchanged. Query complexity remains rule-based; cloud generation/verifier still Groq GPT-OSS-20B; local grader still Qwen2.5-3B-Instruct. No training performed. Corpus and 100 query IDs/answers unchanged.

## New controls

- `CRAG_PROTECT_TOP_EVIDENCE=1`: preserve top cross-encoder hit as partial evidence when Qwen rejects it.
- `CRAG_MAX_PARENT_PASSAGES=5`: budgeted fine-chunk -> parent evidence reconstruction.
- `CRAG_WEB_PROVIDER=auto`: optional `TAVILY_API_KEY` or keyless DDGS supported engines.
- `CRAG_GENERATION_MAX_TOKENS=768`, `CRAG_VERIFY_MAX_TOKENS=320`, `CRAG_GRADER_MAX_TOKENS=128`.
- Web provider/result diagnostics in each per-query row.

## Evaluation required

1. Run 20-query smoke after confirming web search works.
2. Compare the **same query IDs** against V6.1, review Q67/Q47/Q57/Q74/Q84 by hand.
3. If stable, benchmark all 100 and report correctness, groundedness, refusal, web result success, P95 latency, cloud/local calls, and tokens.
4. Ablate: (i) 500/3, (ii) 250/6, (iii) 250/6+parent, (iv) protection on/off, (v) optional Tavily vs DDGS.
5. A promising future research direction is *evidence-retention-aware correction under a fixed context budget*. This is a hypothesis, not a novelty claim.
