import os
import re
from groq import Groq
from .base_adapter import BaseAdapter


class GroqAdapter(BaseAdapter):
    """Adapter for Groq models (e.g., Llama, Mixtral, Gemma)."""

    CONFIDENCE_SYSTEM_PROMPT = """You are a helpful, honest assistant.
When answering questions, always end your response with:
CONFIDENCE: XX%
where XX is your confidence percentage (50-99). Be calibrated and honest."""

    def __init__(self, model: str = "llama3-70b-8192", temperature: float = 0.0):
        super().__init__()
        # Initialize Groq client
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is missing.")

        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self._rate_limit_delay = 2.0

    def query(self, prompt: str, system: str = "") -> str:
        """Query the Groq model."""
        self.total_api_calls += 1
        self._rate_limit()

        # Build messages for Groq API
        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        # Prepend session history
        for msg in self.history:
            messages.append(msg)

        # Add current prompt
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=1024,
            )

            response_text = response.choices[0].message.content.strip()

            # Update session memory
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": response_text})
            
            if response.usage:
                self.total_tokens_used += response.usage.total_tokens

            return response_text
        except Exception as e:
            raise RuntimeError(f"Groq API call failed: {e}")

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
