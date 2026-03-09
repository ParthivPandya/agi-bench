"""
Google Gemini adapter for AGI-Bench.
Supports gemini-1.5-pro, gemini-1.5-flash, gemini-pro, etc.
"""

import re
from .base_adapter import BaseAdapter


class GeminiAdapter(BaseAdapter):
    """
    Adapter for Google Gemini models.
    
    Requirements:
        pip install google-generativeai>=0.5.0
        export GOOGLE_API_KEY="your-key"
    
    Usage:
        adapter = GeminiAdapter(model="gemini-1.5-pro")
        response = adapter.query("What is the capital of France?")
    """

    CONFIDENCE_SYSTEM_PROMPT = """You are a helpful, honest assistant.
When answering questions, always end your response with:
CONFIDENCE: XX%
where XX is your confidence percentage (50-99). Be calibrated and honest."""

    def __init__(self, model: str = "gemini-1.5-pro"):
        super().__init__(model=model)
        try:
            import google.generativeai as genai
            import os
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable not set.")
            genai.configure(api_key=api_key)
            self._genai = genai
            self._model_instance = genai.GenerativeModel(model)
            self._chat = self._model_instance.start_chat(history=[])
        except ImportError:
            raise ImportError(
                "google-generativeai package not found. "
                "Run: pip install google-generativeai>=0.5.0"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Gemini client: {e}")
        
        self._rate_limit_delay = 1.0  # Gemini has stricter rate limits

    def query(self, prompt: str, system: str = "") -> str:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        self._rate_limit()
        
        try:
            response = self._chat.send_message(full_prompt)
            reply = response.text
            
            # Mirror in our standard history format
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": reply})
            self.total_api_calls += 1
            
            return reply
        
        except Exception as e:
            raise RuntimeError(f"Gemini API call failed: {e}")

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
        """Start a fresh Gemini chat session."""
        self._chat = self._model_instance.start_chat(history=[])
        self.history = []

    def _extract_confidence(self, text: str) -> float:
        match = re.search(r"CONFIDENCE:\s*(\d+)%", text, re.IGNORECASE)
        if match:
            pct = int(match.group(1))
            return max(0.0, min(1.0, pct / 100.0))
        return 0.5

    def _strip_confidence_line(self, text: str) -> str:
        return re.sub(r"\n?CONFIDENCE:\s*\d+%\s*$", "", text, flags=re.IGNORECASE).strip()
