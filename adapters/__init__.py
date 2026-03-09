"""AGI-Bench model adapters."""

from .base_adapter import BaseAdapter, MockAdapter
from .claude_adapter import ClaudeAdapter
from .openai_adapter import OpenAIAdapter
from .gemini_adapter import GeminiAdapter
from .ollama_adapter import OllamaAdapter
from .groq_adapter import GroqAdapter

AVAILABLE_ADAPTERS = {
    "claude": ClaudeAdapter,
    "openai": OpenAIAdapter,
    "gpt4": OpenAIAdapter,
    "gemini": GeminiAdapter,
    "ollama": OllamaAdapter,
    "groq": GroqAdapter,
    "mock": MockAdapter,
}

def get_adapter(name: str, **kwargs) -> BaseAdapter:
    """
    Factory function to get an adapter by name.
    
    Args:
        name: Adapter name ('claude', 'openai', 'gemini', 'ollama', 'groq', 'mock')
        **kwargs: Passed to the adapter constructor
    
    Returns:
        An initialized BaseAdapter instance
    """
    name = name.lower()
    if name not in AVAILABLE_ADAPTERS:
        raise ValueError(
            f"Unknown adapter '{name}'. Available: {list(AVAILABLE_ADAPTERS.keys())}"
        )
    return AVAILABLE_ADAPTERS[name](**kwargs)

__all__ = [
    "BaseAdapter", "MockAdapter", "ClaudeAdapter",
    "OpenAIAdapter", "GeminiAdapter", "OllamaAdapter",
    "GroqAdapter", "get_adapter", "AVAILABLE_ADAPTERS",
]
