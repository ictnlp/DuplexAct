"""DuplexAct standalone demo package."""

from .spoken_norm import normalize_spoken_text
from .tools import DEMO_TOOL_SCHEMAS, DemoToolRegistry

__all__ = [
    "AGENTIC_SYSTEM_PROMPT",
    "GENERAL_SYSTEM_PROMPT",
    "AgenticBackendSession",
    "CausalWhisperGrounder",
    "DEMO_TOOL_SCHEMAS",
    "DemoToolRegistry",
    "DuplexActEngine",
    "DuplexActResult",
    "normalize_spoken_text",
]


def __getattr__(name: str):
    if name in ("AgenticBackendSession", "CausalWhisperGrounder"):
        from . import backend

        return getattr(backend, name)
    if name in ("AGENTIC_SYSTEM_PROMPT", "GENERAL_SYSTEM_PROMPT", "DuplexActEngine", "DuplexActResult"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
