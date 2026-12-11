"""Local analysis agents."""

from .phishing_agent import PhishingAnalysisAgent
from .ollama_agent import OllamaPhishingAgent

__all__ = ["OllamaPhishingAgent", "PhishingAnalysisAgent"]
