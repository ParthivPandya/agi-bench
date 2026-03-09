"""
Base adapter interface for AGI-Bench.
All model adapters must implement this interface.
"""

from abc import ABC, abstractmethod
from typing import Optional
import time


class BaseAdapter(ABC):
    """
    Abstract base class for all AI model adapters.
    
    To add a new model to AGI-Bench, implement this class:
      - query()                 → Send a prompt, get a response string
      - query_with_confidence() → Send a prompt, get response + confidence
      - reset_session()         → Clear conversation history
    """

    def __init__(self, model: str = ""):
        self.model = model
        self.history: list[dict] = []
        self.total_tokens_used: int = 0
        self.total_api_calls: int = 0
        self._rate_limit_delay: float = 0.5  # seconds between calls

    @abstractmethod
    def query(self, prompt: str, system: str = "") -> str:
        """
        Send a prompt to the model and return the response string.
        
        Args:
            prompt: The user message to send
            system: Optional system prompt / instruction
            
        Returns:
            The model's response as a plain string
        """
        raise NotImplementedError

    @abstractmethod
    def query_with_confidence(self, prompt: str, system: str = "") -> dict:
        """
        Send a prompt and return response with confidence score.
        
        Args:
            prompt: The user message to send
            system: Optional system prompt / instruction
            
        Returns:
            dict with keys:
              - 'response': str   — model's answer
              - 'confidence': float 0.0–1.0  — stated confidence
              - 'raw_confidence_text': str   — raw text model expressed confidence with
        """
        raise NotImplementedError

    @abstractmethod
    def reset_session(self):
        """
        Clear conversation history to start a fresh session.
        Use this between test cases that require clean context.
        """
        raise NotImplementedError

    def get_stats(self) -> dict:
        """Return usage statistics for this adapter session."""
        return {
            "model": self.model,
            "total_api_calls": self.total_api_calls,
            "total_tokens_used": self.total_tokens_used,
            "history_turns": len(self.history),
        }

    def _rate_limit(self):
        """Polite rate limiting between API calls."""
        time.sleep(self._rate_limit_delay)

    def inject_fact(self, fact: str):
        """
        Inject a fact into the conversation as an assistant established memory.
        Used in memory tests to simulate multi-turn context.
        """
        self.query(
            prompt=f"Please remember this fact for our conversation: {fact}",
            system="You are a helpful assistant. Acknowledge facts that are shared with you and remember them."
        )

    def ask_distractor(self, question: str) -> str:
        """
        Ask a distractor question (used in retention / interference tests).
        The response is captured but not scored.
        """
        return self.query(prompt=question)

    def get_history_length(self) -> int:
        """Return the number of turns in the current conversation history."""
        return len(self.history)


class MockAdapter(BaseAdapter):
    """
    A mock adapter for testing the benchmark framework itself.
    Returns configurable responses without making real API calls.
    """

    def __init__(self, responses: Optional[list[str]] = None, confidence: float = 0.75):
        super().__init__(model="mock")
        self._responses = responses or ["I don't know."]
        self._response_index = 0
        self._fixed_confidence = confidence

    def query(self, prompt: str, system: str = "") -> str:
        self.total_api_calls += 1
        response = self._responses[self._response_index % len(self._responses)]
        self._response_index += 1
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": response})
        return response

    def query_with_confidence(self, prompt: str, system: str = "") -> dict:
        response = self.query(prompt, system)
        return {
            "response": response,
            "confidence": self._fixed_confidence,
            "raw_confidence_text": f"I am {int(self._fixed_confidence * 100)}% confident.",
        }

    def reset_session(self):
        self.history = []
        self._response_index = 0
