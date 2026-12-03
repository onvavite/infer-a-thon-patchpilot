# PatchPilot

**Incident → test-verified patch.** PatchPilot is a Python CLI agent that
takes an incident (alert + logs + runbook), retrieves the relevant context,
diagnoses the root cause with an LLM agent, and produces a patch that is
**verified by running `pytest`** on a scratch copy of the target repo —
iterating up to 3 times on failure.

Built for **Infer-a-thon · Track 2: Agentic Engineering** (Geek Room ×
Superlinked). Inspired by the
[Superlinked cookbook](https://github.com/superlinked/cookbook)
(alert→runbook matching) — PatchPilot goes further: diagnosis → patch →
test-verified remediation.

## Architecture

```mermaid
flowchart LR
    A[incident/<br/>alert.json + logs.txt + runbook.md] --> B[1 · triage]
    B --> C[2 · retrieve]
    R[demo repo] --> C
    C --> D[3 · rerank]
    D --> E[4 · diagnose<br/>LLM agent + tools]
    E --> F[5 · verify<br/>scratch copy + pytest ×≤3]
    F --> G[patch.diff<br/>triage.md<br/>report.json]

    subgraph SIE["SIE server (encode / score / extract)"]
        S1[embeddings]
        S2[cross-encoder rerank]
        S3[GLiClass-style extract]
    end
    B -.-> S3
    C -.-> S1
    D -.-> S2
    SIE -.->|unreachable| FB[local fallback:<br/>sentence-transformers /<br/>hash embedder +<br/>lexical reranker +<br/>keyword classifier]
    FB -.-> B & C & D
```

| Stage | Module | What it does |
|-------|--------|--------------|
| 1 triage | `patchpilot/classifier.py`, `triage.py` | Severity / incident-type / service via SIE `extract` (multi-label classification); keyword fallback |
| 2 retrieve | `patchpilot/retrieve.py`, `store.py`, `embeddings.py` | Embed runbooks + repo code chunks (SIE `encode`), cosine top-k over a numpy vector store |
| 3 rerank | `patchpilot/reranker.py` | Cross-encoder rerank via SIE `score`; lexical fallback |
| 4 diagnose | `patchpilot/diagnose.py`, `llm.py` | LangChain-tool agent (`list_repo_files`, `read_file`, `search_code`, `read_runbook`) on any OpenAI-compatible LLM; emits root cause + full-file patch + regression test as JSON |
| 5 verify | `patchpilot/verify.py`, `patchwork.py` | `git apply` unified diff on a scratch copy, run `pytest`, feed failures back to the LLM (≤3 attempts); writes `patch.diff`, `triage.md`, `report.json` |

## Quickstart

```bash
git clone https://github.com/onvavite/infer-a-thon-patchpilot
cd infer-a-thon-patchpilot
uv sync --extra dev          # or: pip install -e ".[dev]"
```

### Option A — with the SIE server (Docker)

```bash
docker compose up -d         # ghcr.io/superlinked/sie-server:latest-cpu-default on :8080
export SIE_URL=http://localhost:8080
export LLM_BASE_URL=https://integrate.api.nvidia.com/v1
export LLM_API_KEY=...       # free NVIDIA NIM key
export LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b

patchpilot triage --incident demo/incidents/a-memory-leak \
    --repo demo/repo-a --out out/
```

### Option B — fully offline fallback (no Docker, no SIE)

PatchPilot probes `SIE_URL/health` once; if unreachable it logs
`SIE unavailable, using local fallback` and uses:

- **embeddings:** `sentence-transformers` `all-MiniLM-L6-v2`
  (`uv sync --extra local`), else a deterministic hash embedder
- **rerank:** lexical overlap scorer
- **classify:** keyword/rule classifier
- **LLM:** still needs an OpenAI-compatible endpoint — or use
  `--mock-llm` for a fully offline deterministic run (used by tests/demo)

```bash
patchpilot triage --incident demo/incidents/a-memory-leak \
    --repo demo/repo-a --out out/ --mock-llm
```

## Demo

Three synthetic incidents, each with `alert.json`, `logs.txt`,
`runbook.md`, and a tiny repo with a **planted bug** + failing pytest:

| Incident | Repo | Planted bug | Fix |
|----------|------|-------------|-----|
| `a-memory-leak` | `demo/repo-a` | `processed_jobs` list grows per job | bounded `deque(maxlen=1000)` |
| `b-retry-storm` | `demo/repo-b` | retries with zero backoff → 429 storm | exponential backoff + jitter + max retries |
| `c-tz-rollup` | `demo/repo-c` | naive `datetime.now()` breaks daily rollup | `datetime.now(timezone.utc)` |

```bash
patchpilot demo        # runs all three end-to-end, prints PASS/FAIL per scenario
```

Each run writes `out/<incident>/{patch.diff, triage.md, report.json}`.

## How SIE is used (beyond a single embeddings call)

SIE is reached through `sie-sdk` (`SIEClient`) and `sie-langchain`
(`SIEEmbeddings`) — see
<https://superlinked.com/docs/integrations/langchain>. Only `encode`
goes through `sie-langchain`; `score` and `extract` call `SIEClient`
directly:

- **`encode`** (`SIEEmbeddings.embed_documents/embed_query`) — dense
  vectors for runbooks and code chunks into the numpy vector store.
- **`score`** (`SIERerankerImpl` → `SIEClient.score`) — cross-encoder
  reranking of the top-k retrieval candidates against the incident text.
- **`extract`** (`SIEClassifier` → `SIEClient.extract` with `labels=`) —
  GLiClass-style multi-label classification (default model
  `knowledgator/gliclass-base-v1.0`); we run one extract call per
  taxonomy axis (severity / type / service) and take the argmax label.
  If SIE returns no classifications for an axis, that axis falls back
  to the keyword classifier and the fallback is noted in the rationale.

The SIE path is used automatically whenever `GET $SIE_URL/health`
succeeds; everything sits behind small protocols (`Embedder`, `Reranker`,
`IncidentClassifier`) so the fallback is drop-in.

## Infer-a-thon Track 2 mapping

- **Agentic engineering:** diagnose stage is a tool-using agent loop
  (LangChain `StructuredTool`s) that reads code, searches, consults
  runbooks, and iterates on test failures.
- **Superlinked/SIE:** retrieval + rerank + classification all run on SIE
  primitives (`encode`/`score`/`extract`) when the server is available.
- **Verified output:** patches are not trusted — they must pass `pytest`
  on a scratch copy before being emitted. Limitation: the generated
  regression test itself is not checked to fail on the buggy code first.

## Development

```bash
uv sync --extra dev
pytest -q          # 17 tests, offline (HashEmbedder + MockLLM; pytest
                   # runs for real in a subprocess, and the SIE health
                   # probe runs first — no SIE server must be listening)
ruff check . && ruff format --check .

Flags: `patchpilot triage --runbook-dir <dir>` (repeatable) adds extra
runbooks; `-v` enables debug logging.
```

Env vars: see `.env.example`. No secrets are committed — ever.

## License

MIT — see [LICENSE](LICENSE).
