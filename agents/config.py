"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    ci_doctor_env: str = "development"
    ci_doctor_host: str = "0.0.0.0"
    ci_doctor_port: int = 8000
    ci_doctor_db_path: str = "data/ci_doctor.db"
    ci_doctor_log_level: str = "INFO"

    # LLM Provider & Routing
    ci_doctor_llm_provider: Literal["local", "nvidia", "bedrock", "openai", "anthropic", "gemini"] = "local"
    ci_doctor_fast_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    ci_doctor_strong_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    ci_doctor_temperature: float = 0.0
    ci_doctor_max_steps: int = 12
    ci_doctor_max_fix_attempts: int = 3
    ci_doctor_cost_budget_usd: float = 0.50

    # Provider credentials & endpoints
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    aws_region: str = "us-east-1"

    # GitHub
    github_token: str = ""
    github_webhook_secret: str = "dev-webhook-secret"  # dev default only; production startup rejects it

    # API protection (approve/reject/triage/demo/incidents). Empty = open (dev only).
    ci_doctor_api_key: str = ""
    ci_doctor_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Memory / pgvector & Checkpointing
    database_url: str = ""
    ci_doctor_checkpoint_db: str = "data/checkpoints.db"
    ci_doctor_embed_provider: Literal["local", "nvidia"] = "local"
    ci_doctor_embed_model: str = "nvidia/nemotron-3.5-embed-1b"

    # Layer-2 Semantic AI Guardrail (NVIDIA Nemotron Safety Guard)
    ci_doctor_enable_ai_guardrail: bool = False
    ci_doctor_guardrail_model: str = "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"

    # Sandbox
    ci_doctor_sandbox_mode: Literal["auto", "docker", "subprocess"] = "auto"
    # Must contain pytest/ruff/pyyaml (network is disabled in the sandbox). Build: make sandbox-image
    ci_doctor_sandbox_image: str = "ci-doctor-sandbox:latest"
    ci_doctor_sandbox_timeout_sec: int = 30
    ci_doctor_sandbox_memory_mb: int = 512
    ci_doctor_sandbox_cpus: float = 1.0

    # Patch safety limits
    ci_doctor_max_patch_lines: int = 120
    ci_doctor_max_patch_files: int = 5

    # Observability (Langfuse)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.ci_doctor_cors_origins.split(",") if o.strip()]

    def validate_for_production(self) -> None:
        """Fail fast on insecure defaults when CI_DOCTOR_ENV=production."""
        if self.ci_doctor_env.lower() != "production":
            return
        problems: list[str] = []
        if self.github_webhook_secret in ("", "dev-webhook-secret"):
            problems.append("GITHUB_WEBHOOK_SECRET must be set to a strong non-default value")
        if not self.ci_doctor_api_key:
            problems.append("CI_DOCTOR_API_KEY must be set (approve/reject endpoints would be unauthenticated)")
        if self.ci_doctor_llm_provider == "local":
            problems.append("CI_DOCTOR_LLM_PROVIDER=local is the offline rule engine, not a real LLM")
        elif self.ci_doctor_llm_provider == "nvidia" and not self.nvidia_api_key:
            problems.append("NVIDIA_API_KEY must be set when CI_DOCTOR_LLM_PROVIDER=nvidia")
        elif self.ci_doctor_llm_provider == "openai" and not self.openai_api_key:
            problems.append("OPENAI_API_KEY must be set when CI_DOCTOR_LLM_PROVIDER=openai")
        elif self.ci_doctor_llm_provider == "anthropic" and not self.anthropic_api_key:
            problems.append("ANTHROPIC_API_KEY must be set when CI_DOCTOR_LLM_PROVIDER=anthropic")
        elif self.ci_doctor_llm_provider == "gemini" and not self.gemini_api_key:
            problems.append("GEMINI_API_KEY must be set when CI_DOCTOR_LLM_PROVIDER=gemini")
        if problems:
            raise RuntimeError("Insecure production configuration: " + "; ".join(problems))

    @property
    def db_path(self) -> Path:
        p = Path(self.ci_doctor_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
