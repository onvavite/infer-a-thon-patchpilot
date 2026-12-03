# PatchPilot — Plan

Incident → test-verified patch CLI agent (Infer-a-thon, Track 2).

## Pipeline

1. **triage** — classify incident (severity, type, service) via SIE `extract`
   (GLiClass-style labels); keyword/rule fallback when SIE is down.
2. **retrieve** — embed runbooks + repo code chunks with SIE `encode`,
   cosine search over a small numpy vector store.
3. **rerank** — SIE `score` cross-encoder over candidates; local heuristic
   reranker fallback.
4. **diagnose** — LangChain-tool agent loop (read file, search code, read
   runbook) on an OpenAI-compatible LLM; emits root cause + patch +
   regression test as JSON. `MockLLM` for offline tests.
5. **verify** — copy repo to scratch dir, `git apply` unified diff, run
   `pytest`, up to 3 LLM revisions on failure; emit `patch.diff`,
   `triage.md`, `report.json`.

## Key decisions

- SIE path uses `sie-sdk` + `sie-langchain` (`SIEEmbeddings`, `SIEReranker`,
  `SIEExtractor`) behind our own protocols; availability probed once
  (httpx GET `/health`, 2 s timeout), cached. Fallback logs
  `SIE unavailable, using local fallback`.
- Local fallback embedder: `sentence-transformers` `all-MiniLM-L6-v2` when
  installed (optional extra `local`), else a deterministic hash embedder so
  tests run with zero network/models.
- LLM: OpenAI-compatible `/chat/completions` via httpx
  (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`); `--llm pollinations` reserved.
- Deps kept light: numpy, httpx, sie-sdk, sie-langchain, pytest, ruff.
  sentence-transformers optional.
- Demo: 3 incidents (memory leak, retry storm, tz-naive timestamps) each
  with alert.json, logs.txt, runbook.md, and a tiny repo with planted bug +
  failing pytest.

## Order

PLAN → core modules → stages → demo data → tests → README → verify green → push.
