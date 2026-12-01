"""
====================================================================================================
PURANANURU RAG - HYPOTHETICAL DOCUMENT EMBEDDING (HyDE) EXPANSION SERVICE
====================================================================================================

PURPOSE:
    Provides query expansion via Hypothetical Document Embeddings (HyDE) using a local Ollama
    instance. For colloquial, noisy, or ambiguous English and Thanglish queries, it generates
    hypothetical Sangam Tamil literary themes and concepts to enrich dense and lexical retrieval.

DESIGN & GUARDRAILS:
    1. Zero Crash / Graceful Degradation: All network calls are wrapped in strict try/except.
    2. Strict Timeout: 2.0s maximum latency limit. If Ollama does not respond in 2.0s, retrieval
       proceeds without delay.
    3. Circuit Breaker: If Ollama is unreachable, marks service unavailable for 60 seconds to
       avoid repeated connection timeouts.
    4. Anti-Hallucination Prompt: Specifically instructs model not to invent verse numbers,
       poet names, or false historical claims.
    5. Selective Activation: Skips pure Tamil queries, explicit verse requests, and short queries.
    6. Non-Destructive: The original user query is strictly preserved; HyDE output is only used
       as an auxiliary expansion signal.
====================================================================================================
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import requests

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Configurable parameters
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
HYDE_TIMEOUT = float(os.getenv("HYDE_TIMEOUT", "4.0"))
# Disabled by default: local 3B CPU inference adds ~18s latency and noisy pseudo-Tamil;
# enable via ENABLE_HYDE=true when backed by GPU or fast endpoint.
ENABLE_HYDE = os.getenv("ENABLE_HYDE", "false").lower() in ("true", "1", "yes")
CIRCUIT_BREAKER_COOLDOWN = 60.0  # seconds to wait before retrying unreachable Ollama


class HyDEService:
    """Service for generating hypothetical Sangam literary expansions via local Ollama."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout: float = HYDE_TIMEOUT,
        enabled: bool = ENABLE_HYDE,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.enabled = enabled
        self._circuit_open = False
        self._last_failure_time: float = 0.0

    def is_available(self) -> bool:
        """Check if HyDE is enabled and the circuit breaker is not currently open."""
        if not self.enabled:
            return False
        if self._circuit_open:
            if time.time() - self._last_failure_time > CIRCUIT_BREAKER_COOLDOWN:
                # Cooldown expired; allow a test attempt
                self._circuit_open = False
            else:
                return False
        return True

    def should_expand(self, query: str, script_type: str = "unknown") -> bool:
        """
        Determines whether HyDE expansion is appropriate for this query.
        Skips pure Tamil queries (which already retrieve accurately), explicit verse lookups,
        and trivial/short queries.
        """
        if not self.is_available():
            return False

        stripped = query.strip()
        tokens = stripped.split()
        if len(tokens) < 3:
            return False

        # Skip explicit verse requests (e.g. 'Verse 18', 'புறநானூறு 192')
        if re.search(r"\b(?:verse|song|poem|paadal|paattu)\s*\d+\b", stripped, re.IGNORECASE):
            return False
        if re.search(r"\b\d+\s*(?:st|nd|rd|th)?\s*(?:verse|song|poem|paadal)\b", stripped, re.IGNORECASE):
            return False

        # Skip pure Tamil queries (they match directly against corpus texts)
        if script_type == "tamil":
            return False

        return True

    def expand_query(self, query: str, script_type: str = "unknown") -> str | None:
        """
        Generate hypothetical Sangam literature themes/keywords for an English or Thanglish query.
        Returns the expansion text, or None if Ollama is unreachable, times out, or fails.
        """
        if not self.should_expand(query, script_type):
            return None

        prompt = (
            f"You are a scholar of classical Sangam Tamil literature (Purananuru).\n"
            f"User Query: {query}\n\n"
            f"Task: Generate 2 to 3 concise sentences describing the classical Sangam Tamil themes, "
            f"concepts, ethics (aram), emotions, or situations relevant to this query. "
            f"Include key Tamil terms if known. "
            f"CRITICAL: Do NOT invent or guess verse numbers, poet names, or patrons. "
            f"Output only the thematic description."
        )

        endpoint = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 120,
            },
        }

        t_start = time.time()
        try:
            resp = requests.post(endpoint, json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                expansion = data.get("response", "").strip()
                if expansion:
                    elapsed = time.time() - t_start
                    logger.info(f"HyDE expansion generated in {elapsed:.3f}s: '{expansion[:80]}...'")
                    return expansion
            else:
                logger.debug(f"Ollama returned HTTP status {resp.status_code}")
                return None
        except requests.exceptions.Timeout:
            logger.info(f"HyDE request timed out after {self.timeout}s; proceeding with fallback.")
            return None
        except requests.exceptions.ConnectionError:
            self._circuit_open = True
            self._last_failure_time = time.time()
            logger.info("Ollama is not running or unreachable at %s; HyDE disabled for %ds.", self.base_url, int(CIRCUIT_BREAKER_COOLDOWN))
            return None
        except Exception as exc:
            logger.debug(f"HyDE expansion failed ({exc}); continuing with fallback.")
            return None
