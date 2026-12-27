from dataclasses import dataclass
import os

@dataclass(frozen=True)
class LLMSettings:
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    default_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    fallback_model: str = os.getenv("OLLAMA_FALLBACK_MODEL", "llama3.2:3b")
    keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    num_ctx: int = int(os.getenv("LLM_NUM_CTX", "4096"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "256"))
    seed: int = int(os.getenv("LLM_SEED", "42"))
    ollama_version_verified: str = "0.40.26"

SETTINGS = LLMSettings()
