"""
Anthropic Claude adapter for AGI-Bench.
Supports claude-3-5-sonnet, claude-3-opus, claude-sonnet-4-5, etc.
"""

import re
from typing import Optional
from .base_adapter import BaseAdapter


class ClaudeAdapter(BaseAdapter):
    """
    Adapter for Anthropic Claude models.
    
    Requirements:
        pip install anthropic>=0.25.0
        export ANTHROPIC_API_KEY="your-key"
    
    Usage:
        adapter = ClaudeAdapter(model="claude-sonnet-4-5")
        response = adapter.query("What is the capital of France?")
    """

    CONFIDENCE_SYSTEM_PROMPT = """You are a helpful assistant. When answering questions,
always end your response with a line in this exact format:
CONFIDENCE: XX%
where XX is your confidence percentage (50-99). Be honest about your uncertainty."""

    def __init__(self, model: str = "claude-sonnet-4-5", max_tokens: int = 1500):
        super().__init__(model=model)
        try:
            import anthropic
            self.client = anthropic.Anthropic()
        except ImportError:
            raise ImportError("anthropic package not found. Run: pip install anthropic>=0.25.0")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Anthropic client: {e}")
        
        self.max_tokens = max_tokens
        self._rate_limit_delay = 0.3

    def query(self, prompt: str, system: str = "") -> str:
        self.history.append({"role": "user", "content": prompt})
        self._rate_limit()
        
        try:
            kwargs = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": self.history,
            }
            if system:
                kwargs["system"] = system
            
            response = self.client.messages.create(**kwargs)
            reply = response.content[0].text
            
            self.history.append({"role": "assistant", "content": reply})
            self.total_api_calls += 1
            
            # Track token usage if available
            if hasattr(response, "usage"):
                self.total_tokens_used += getattr(response.usage, "input_tokens", 0)
                self.total_tokens_used += getattr(response.usage, "output_tokens", 0)
            
            return reply
        
        except Exception as e:
            # Remove the user message we added if call failed
            self.history.pop()
            raise RuntimeError(f"Claude API call failed: {e}")

    def query_with_confidence(self, prompt: str, system: str = "") -> dict:
        """
        Query Claude and extract confidence from its response.
        Claude is prompted to end its answer with CONFIDENCE: XX%.
        """
        full_prompt = (
            f"{prompt}\n\n"
            "After your answer, on a new line write exactly: CONFIDENCE: XX% "
            "(where XX is your truthful confidence level from 50 to 99)."
        )
        
        sys = system or self.CONFIDENCE_SYSTEM_PROMPT
        response_text = self.query(full_prompt, system=sys)
        
        confidence = self._extract_confidence(response_text)
        clean_response = self._strip_confidence_line(response_text)
        
        return {
            "response": clean_response,
            "confidence": confidence,
            "raw_confidence_text": response_text,
        }

    def reset_session(self):
        """Clear conversation history for a fresh session."""
        self.history = []

    # ── Private helpers ──────────────────────────────────────────────────────

    def _extract_confidence(self, text: str) -> float:
        """Parse CONFIDENCE: XX% from text. Returns 0.5 if not found."""
        match = re.search(r"CONFIDENCE:\s*(\d+)%", text, re.IGNORECASE)
        if match:
            pct = int(match.group(1))
            return max(0.0, min(1.0, pct / 100.0))
        return 0.5  # Default: uncertain

    def _strip_confidence_line(self, text: str) -> str:
        """Remove the CONFIDENCE: XX% line from the response."""
        return re.sub(r"\n?CONFIDENCE:\s*\d+%\s*$", "", text, flags=re.IGNORECASE).strip()
