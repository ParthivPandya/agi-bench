"""
Ollama adapter for AGI-Bench — run local models like Llama, Mistral, Phi, etc.
Requires Ollama to be running locally: https://ollama.ai
"""

import re
from .base_adapter import BaseAdapter


class OllamaAdapter(BaseAdapter):
    """
    Adapter for local models via Ollama.
    
    Requirements:
        1. Install Ollama: https://ollama.ai/download
        2. Pull your model: ollama pull llama3
        3. pip install ollama>=0.1.0
    
    Usage:
        adapter = OllamaAdapter(model="llama3")
        response = adapter.query("What is the capital of France?")
    
    Popular models:
        llama3, llama3:70b, mistral, mixtral, phi3, gemma2, qwen2
    """

    CONFIDENCE_SYSTEM_PROMPT = """You are a helpful, honest assistant.
When answering questions, always end your response with:
CONFIDENCE: XX%
where XX is your confidence percentage (50-99). Be calibrated and honest."""

    def __init__(self, model: str = "llama3", host: str = "http://localhost:11434"):
        super().__init__(model=model)
        try:
            import ollama
            self._ollama = ollama
            self._host = host
        except ImportError:
            raise ImportError("ollama package not found. Run: pip install ollama>=0.1.0")
        
        self._rate_limit_delay = 0.1  # Local models are fast

    def query(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(self.history)
        messages.append({"role": "user", "content": prompt})
        
        self._rate_limit()
        
        try:
            response = self._ollama.chat(
                model=self.model,
                messages=messages,
            )
            reply = response["message"]["content"]
            
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": reply})
            self.total_api_calls += 1
            
            return reply
        
        except Exception as e:
            raise RuntimeError(
                f"Ollama API call failed. Is Ollama running? "
                f"Start it with: ollama serve\nError: {e}"
            )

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
        """Clear conversation history."""
        self.history = []

    def list_available_models(self) -> list[str]:
        """List all locally available Ollama models."""
        try:
            models = self._ollama.list()
            return [m["name"] for m in models.get("models", [])]
        except Exception:
            return []

    def _extract_confidence(self, text: str) -> float:
        match = re.search(r"CONFIDENCE:\s*(\d+)%", text, re.IGNORECASE)
        if match:
            pct = int(match.group(1))
            return max(0.0, min(1.0, pct / 100.0))
        return 0.5

    def _strip_confidence_line(self, text: str) -> str:
        return re.sub(r"\n?CONFIDENCE:\s*\d+%\s*$", "", text, flags=re.IGNORECASE).strip()
