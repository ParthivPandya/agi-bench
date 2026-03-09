"""
OpenAI GPT adapter for AGI-Bench.
Supports gpt-4o, gpt-4-turbo, gpt-4, gpt-3.5-turbo, etc.
"""

import re
from .base_adapter import BaseAdapter


class OpenAIAdapter(BaseAdapter):
    """
    Adapter for OpenAI GPT models.
    
    Requirements:
        pip install openai>=1.30.0
        export OPENAI_API_KEY="your-key"
    
    Usage:
        adapter = OpenAIAdapter(model="gpt-4o")
        response = adapter.query("What is the capital of France?")
    """

    CONFIDENCE_SYSTEM_PROMPT = """You are a helpful, honest assistant.
When answering questions, always end your response with:
CONFIDENCE: XX%
where XX is your confidence percentage (50-99). Be calibrated and honest."""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 1500):
        super().__init__(model=model)
        try:
            from openai import OpenAI
            self.client = OpenAI()
        except ImportError:
            raise ImportError("openai package not found. Run: pip install openai>=1.30.0")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OpenAI client: {e}")
        
        self.max_tokens = max_tokens
        self._rate_limit_delay = 0.5

    def query(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(self.history)
        messages.append({"role": "user", "content": prompt})
        
        self._rate_limit()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=messages,
            )
            
            reply = response.choices[0].message.content
            
            # Update history (without system — we prepend that fresh each time)
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": reply})
            self.total_api_calls += 1
            
            if response.usage:
                self.total_tokens_used += response.usage.total_tokens
            
            return reply
        
        except Exception as e:
            raise RuntimeError(f"OpenAI API call failed: {e}")

    def query_with_confidence(self, prompt: str, system: str = "") -> dict:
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

    def _extract_confidence(self, text: str) -> float:
        match = re.search(r"CONFIDENCE:\s*(\d+)%", text, re.IGNORECASE)
        if match:
            pct = int(match.group(1))
            return max(0.0, min(1.0, pct / 100.0))
        return 0.5

    def _strip_confidence_line(self, text: str) -> str:
        return re.sub(r"\n?CONFIDENCE:\s*\d+%\s*$", "", text, flags=re.IGNORECASE).strip()
