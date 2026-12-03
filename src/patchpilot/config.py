"""Environment-driven configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SIE_FALLBACK_NOTICE = "SIE unavailable, using local fallback"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    sie_url: str
    sie_embed_model: str
    sie_rerank_model: str
    sie_extract_model: str
    sie_timeout_s: float
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    local_embed_model: str
    incident_dir: Path
    repo_dir: Path
    out_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            sie_url=_env("SIE_URL", "http://localhost:8080"),
            sie_embed_model=_env("SIE_EMBED_MODEL", "BAAI/bge-m3"),
            sie_rerank_model=_env("SIE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            sie_extract_model=_env("SIE_EXTRACT_MODEL", "knowledgator/gliclass-base-v1.0"),
            sie_timeout_s=float(_env("SIE_TIMEOUT_S", "2.0")),
            llm_base_url=_env("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/"),
            llm_api_key=_env("LLM_API_KEY", ""),
            llm_model=_env("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            local_embed_model=_env("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2"),
            incident_dir=Path(_env("PATCHPILOT_INCIDENT_DIR", "incidents")),
            repo_dir=Path(_env("PATCHPILOT_REPO_DIR", "demo/repo-a")),
            out_dir=Path(_env("PATCHPILOT_OUT_DIR", "out")),
        )
