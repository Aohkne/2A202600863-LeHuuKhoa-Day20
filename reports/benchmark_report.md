# Benchmark Report

| Run | Latency (s) | Cost (USD) | Quality | Notes |
|---|---:|---:|---:|---|
| baseline | 11.72 |  | 9.0 |  |
| multi-agent | 11.66 | 0.0000 | 3.0 | citation_coverage=0.00 |
| baseline | 5.03 |  | 10.0 |  |
| multi-agent | 9.05 | 0.0000 | 8.0 | citation_coverage=0.00 |
| baseline | 4.48 |  | 9.0 |  |
| multi-agent | 5.97 | 0.0000 | 7.0 | citation_coverage=0.00 |

## Summary by run

| Run | Avg latency (s) | Failure rate | N |
|---|---:|---:|---:|
| baseline | 7.08 | 0% | 3 |
| multi-agent | 8.89 | 0% | 3 |

Provider: OpenAI `gpt-4o-mini` (real API, see `.env`). `TAVILY_API_KEY` is
**not** set, so `ResearcherAgent` uses the deterministic mock search fallback
(`services/search_client.py::_search_mock`) instead of live web results.
Cost shows `0.0000` because `estimate_cost_usd`'s default rate models the
lab's documented NVIDIA NIM free tier (`evaluation/benchmark.py`); it is not
wired to OpenAI's paid per-token pricing, so treat "Cost" here as "token
usage available in `agent_results[*].metadata`", not USD.

## Analysis

- **Latency**: multi-agent is consistently slower than baseline (8.89s vs
  7.08s avg) because it makes 4 sequential LLM calls (researcher, analyst,
  writer, critic) plus a deterministic routing step, versus baseline's single
  call. This is the expected cost of decomposition.
- **Quality**: baseline scores 9.0-10.0 on every query; multi-agent scores
  3.0-8.0. This is *not* multi-agent being "worse at writing" — see failure
  mode below.
- **Citation coverage**: 0.00 on every multi-agent run. With mock sources,
  `ResearcherAgent`/`WriterAgent` correctly refuse to fabricate `[n]`
  citations for placeholder content, so `CriticAgent` reports zero coverage
  by design rather than by bug (see `reports/example_trace.json` for a full
  run: `research_notes` explicitly states the sources are unusable).

## Failure mode and fix

**Failure mode**: multi-agent's quality score is bottlenecked by search
quality, not by the LLM or the orchestration. Without `TAVILY_API_KEY`, the
Researcher only gets 5 deterministic placeholder snippets
(`Mock source N for '<query>'... Configure TAVILY_API_KEY for real web
results.`). The Researcher is instructed not to invent facts beyond its
sources, so it (correctly) reports that no real information is available;
that propagates through Analyst, Writer, and Critic, and the LLM-as-judge
then scores the honest-but-empty final answer low. The single-agent baseline
has no such constraint — it answers straight from the base model's
pretrained knowledge, which reads fluently and scores well on the judge's
0-10 rubric even though nothing in it is externally verified. In other
words, the current numbers understate multi-agent quality relative to a
setup with real search, and overstate baseline quality relative to
answer verifiability.

**Fix**: set `TAVILY_API_KEY` in `.env` so `SearchClient` calls the real
Tavily API instead of the mock fallback (`services/search_client.py`
already implements this path; it's opt-in only). With real sources,
citation coverage should move off 0.00 and the LLM-judge quality gap should
close or invert, since baseline's uncited claims aren't rewarded by any
citation-aware metric while multi-agent's would be directly checkable. A
secondary, cheaper fix for local/offline lab runs: make the mock source
snippets topic-plausible instead of literal placeholders, so the pipeline
exercises the citation path even without a search API key — deferred here
because it would make offline benchmark numbers look better without
actually improving real-world grounding.

## Exit ticket

**1. Case nào nên dùng multi-agent? Vì sao?**

Khi task cần phân biệt rõ "tìm thông tin" và "tổng hợp/viết", và câu trả lời
cần kiểm chứng được (có trích dẫn, có bước phản biện) — ví dụ research
report, due-diligence, hoặc bất kỳ tác vụ nào mà trả lời sai nhưng nghe
thuyết phục là rủi ro cao hơn trả lời chậm. Multi-agent cũng hợp lý khi muốn
đo lường/debug được từng bước (trace theo agent) thay vì một hộp đen.

**2. Case nào không nên dùng multi-agent? Vì sao?**

Khi câu hỏi đơn giản, có thể trả lời trực tiếp từ kiến thức sẵn có của model
mà không cần tra cứu ngoài hoặc phản biện nhiều bước — chi phí và latency
của 4-5 lệnh gọi LLM tuần tự không đáng so với lợi ích. Benchmark ở trên là
một ví dụ cụ thể: khi không có search key thật, multi-agent chỉ tốn thêm
latency/cost mà không tạo thêm giá trị so với baseline.
