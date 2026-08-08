# Design Template

## Problem

Hệ thống cần trả lời một research query dạng dài (vd: "Research GraphRAG
state-of-the-art and write a 500-word summary") bằng cách: tìm nguồn thông
tin liên quan, tổng hợp thành ghi chú có trích dẫn, phân tích các luận điểm
chính/mâu thuẫn/bằng chứng yếu, viết câu trả lời cuối cùng cho một audience cụ
thể, và tự kiểm tra câu trả lời đó có bịa nội dung ngoài nguồn hay không.

## Why multi-agent?

Một agent duy nhất phải gánh 4 việc khác bản chất trong cùng một lần gọi LLM:
tìm/đọc nguồn, tổng hợp có trích dẫn, phân tích phản biện, và viết văn phong
phù hợp audience — không có bước nào kiểm tra chéo, nên singe-agent baseline
dễ trả lời "mượt" nhưng không thể chứng minh câu trả lời bám sát nguồn nào.
Tách vai trò cho phép: (1) mỗi prompt tối ưu cho đúng một việc, (2) Critic có
thể chấm điểm citation coverage một cách khách quan (đếm marker `[n]`) thay vì
tự đánh giá, và (3) supervisor có thể dừng sớm hoặc fallback nếu một bước fail
mà không phải retry toàn bộ pipeline. Trade-off: nhiều lệnh gọi LLM hơn → chi
phí và latency cao hơn baseline (xem `reports/benchmark_report.md`).

## Agent roles

| Agent | Responsibility | Input | Output | Failure mode |
|---|---|---|---|---|
| Supervisor | Router thuần rule-based (không gọi LLM): quyết định worker kế tiếp dựa trên field nào của `ResearchState` còn trống; dừng khi đủ hoặc chạm `max_iterations` | `ResearchState` hiện tại | `route` (tên worker hoặc `done`) ghi vào `route_history` | Nếu chạm `max_iterations` mà chưa có `final_answer`, ghi lỗi vào `state.errors` và kết thúc thay vì loop vô hạn |
| Researcher | Gọi `SearchClient` lấy nguồn, yêu cầu LLM viết research notes có trích `[n]` khớp số thứ tự nguồn | `request.query`, `request.max_sources` | `state.sources`, `state.research_notes` | Nếu search lỗi, catch exception, ghi `errors`, tiếp tục với `sources=[]` thay vì crash pipeline |
| Analyst | Rút key claims, conflicting viewpoints, weak evidence từ research notes | `state.research_notes` | `state.analysis_notes` | Raise `AgentExecutionError` nếu chưa có `research_notes` (fail-fast, đúng thứ tự phụ thuộc) |
| Writer | Viết câu trả lời cuối, giữ nguyên marker `[n]`, không thêm fact mới | `state.research_notes`, `state.analysis_notes`, `request.audience` | `state.final_answer` | Raise `AgentExecutionError` nếu chưa có `analysis_notes` |
| Critic | Đếm citation coverage bằng regex (không phụ thuộc LLM để đo), yêu cầu LLM liệt kê claim không có nguồn/citation ngoài phạm vi | `state.final_answer`, `state.sources`, `state.research_notes` | `state.critic_notes`, `citation_coverage` trong metadata | Raise `AgentExecutionError` nếu chưa có `final_answer` |

## Shared state

`ResearchState` (xem `core/state.py`) là single source of truth truyền qua
toàn bộ graph:

- `request`: query gốc + `max_sources`/`audience` — mọi agent cần để giữ
  đúng ngữ cảnh, tránh mỗi agent tự suy diễn lại.
- `iteration` / `route_history`: cho phép Supervisor biết đã đi bao nhiêu
  bước để enforce `max_iterations`, và cho phép trace lại đúng thứ tự gọi.
- `sources`: danh sách nguồn đánh số để Writer/Critic map `[n]` về đúng nguồn.
- `research_notes` / `analysis_notes` / `final_answer` / `critic_notes`: đầu
  ra tuần tự của từng worker — tách field theo agent để handoff không mất
  ngữ cảnh và để debug biết chính xác bước nào tạo ra nội dung nào.
- `agent_results`: log có cấu trúc (agent, content, token usage) dùng cho
  benchmark cost/latency mà không cần parse lại text.
- `trace`: danh sách span (`name`, `payload`) độc lập với provider tracing,
  luôn có sẵn kể cả khi không cấu hình LangSmith.
- `errors`: guardrail — mọi lỗi được degrade thay vì raise, để một query lỗi
  không làm sập cả benchmark sweep.

## Routing policy

```text
supervisor -> researcher (nếu chưa có sources/research_notes)
           -> analyst    (nếu đã có research_notes nhưng chưa có analysis_notes)
           -> writer     (nếu đã có analysis_notes nhưng chưa có final_answer)
           -> critic     (nếu đã có final_answer nhưng chưa có critic_notes)
           -> done        (đủ 4 field trên, hoặc iteration >= max_iterations)
```

Router là rule-based thuần túy (không LLM) dựa trên field nào của
`ResearchState` còn trống — rẻ, deterministic và unit-test được (xem
`tests/test_supervisor.py`). Mỗi worker chạy xong quay lại `supervisor` node
trong LangGraph (`graph/workflow.py`), lặp cho đến khi supervisor trả `done`.

## Guardrails

- Max iterations: `settings.max_iterations` (mặc định 6, giới hạn 1-20) — Supervisor trả `done` khi `state.iteration >= max_iterations`.
- Timeout: `settings.timeout_seconds` (mặc định 60s) — `MultiAgentWorkflow.run` chạy graph trong `ThreadPoolExecutor` và raise `AgentExecutionError` nếu vượt quá.
- Retry: `LLMClient.complete` dùng `tenacity` retry 3 lần với exponential backoff cho mọi lỗi gọi LLM (network, rate limit...).
- Fallback: `SearchClient` fallback sang mock nguồn offline nếu Tavily lỗi hoặc không có `TAVILY_API_KEY`; `ResearcherAgent` fallback về `sources=[]` nếu search fail hẳn thay vì crash.
- Validation: schema Pydantic (`ResearchQuery`, `AgentResult`, `SourceDocument`, `BenchmarkMetrics`) validate input/output ở biên; các worker sau Researcher raise `AgentExecutionError` sớm nếu state phụ thuộc còn thiếu, tránh gọi LLM với input rỗng.

## Benchmark plan

3 query cấu hình trong `configs/lab_default.yaml` (`benchmark.queries`), mỗi
query chạy cả `baseline` và `multi-agent`:

| Query | Metric đo | Expected outcome |
|---|---|---|
| "Research GraphRAG state-of-the-art and write a 500-word summary" | latency, quality (LLM-judge 0-10), citation coverage | Multi-agent latency cao hơn baseline (nhiều LLM call hơn); quality phụ thuộc chất lượng nguồn tìm được |
| "Compare single-agent and multi-agent workflows for customer support" | như trên | Multi-agent nên có citation coverage > 0 nếu search trả nguồn thật (`TAVILY_API_KEY`) |
| "Summarize production guardrails for LLM agents" | như trên | Baseline dễ "quality cao" do trả lời trôi chảy từ pretrained knowledge dù không kiểm chứng được; multi-agent thấp hơn nếu Researcher không tìm được nguồn hợp lệ — xem phần "Failure mode" trong `reports/benchmark_report.md` |

Kết quả thực tế: `reports/benchmark_report.md`. Trace mẫu đầy đủ (routing,
token usage, citation coverage) tại `reports/example_trace.json`.
