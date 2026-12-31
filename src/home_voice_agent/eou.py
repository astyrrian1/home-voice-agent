"""Streaming-ready end-of-utterance (EOU) observation models and heuristic policy.

Aligned with ``loom.stream.v1`` so streaming ASR observations can replace the
speculative single-utterance peek later without changing orchestrator logic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

_WORD_RE = re.compile(r"[a-z0-9áéíóúüñ']+")
_TRAILING_INCOMPLETE_PUNCT_RE = re.compile(r"(?:\.\.\.|…|,|;|—|-|:)\s*$")
_TERMINAL_PUNCT_RE = re.compile(r"[.!?]+\s*$")

_SHORT_COMPLETE_PHRASES: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "thanks",
        "thank you",
        "goodbye",
        "bye",
        "okay",
        "ok",
        "sure",
        "sounds good",
        "have a good day",
        "package",
        "delivery",
        "package delivery",
        "got a package",
        "leaving a package",
        "food delivery",
        "amazon",
        "ups",
        "fedex",
        "usps",
        "sí",
        "si",
        "gracias",
        "muchas gracias",
        "adiós",
        "adios",
        "paquete",
        "entrega",
        "de acuerdo",
        "está bien",
    }
)

_TRAILING_INCOMPLETE_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "but",
        "so",
        "because",
        "if",
        "that",
        "to",
        "for",
        "with",
        "from",
        "at",
        "in",
        "on",
        "of",
        "about",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "am",
        "have",
        "has",
        "can",
        "could",
        "would",
        "will",
        "um",
        "uh",
        "er",
        "like",
        "well",
        "wait",
        "hold",
        "actually",
        "just",
        "my",
        "your",
        "our",
        "their",
        "this",
        "i",
        "i'm",
        "we",
        "we're",
        "it's",
        "he",
        "she",
        "they",
        "mr",
        "mrs",
        "ms",
        "dr",
    }
)


@dataclass(frozen=True)
class RecognitionObservation:
    """Snapshot of a partial or final ASR recognition hypothesis."""

    text: str
    is_final: bool = False
    speech_ms: int = 0
    trailing_silence_ms: int = 0
    latency_seconds: float = 0.0
    revision: int = 0


@dataclass(frozen=True)
class EndOfUtteranceDecision:
    """Policy verdict on whether to commit the current utterance early."""

    commit_early: bool
    score: float
    reason: str


class EndOfUtterancePolicy(Protocol):
    """Pluggable policy deciding if a partial recognition is semantically complete."""

    def evaluate(
        self,
        observation: RecognitionObservation,
        *,
        threshold: float = 0.75,
    ) -> EndOfUtteranceDecision: ...


def score_turn_completeness(transcript: str) -> float:
    """Return a deterministic completeness score in [0.0, 1.0] for a partial transcript."""
    cleaned = " ".join((transcript or "").split()).strip().strip('"').strip("'")
    if not cleaned:
        return 0.0
    words = _WORD_RE.findall(cleaned.lower())
    if not words:
        return 0.0

    if _TRAILING_INCOMPLETE_PUNCT_RE.search(cleaned):
        return 0.15

    last_word = words[-1]
    if last_word in _TRAILING_INCOMPLETE_WORDS:
        return 0.20

    has_terminal_punct = bool(_TERMINAL_PUNCT_RE.search(cleaned))
    normalized_phrase = " ".join(words)
    if normalized_phrase in _SHORT_COMPLETE_PHRASES:
        return 0.92 if has_terminal_punct else 0.85

    if has_terminal_punct:
        # Require >= 3 words for a bare trailing period so short openers ("Hi.", "Wait.") do not chop early.
        if cleaned.endswith(".") and len(words) < 3:
            return 0.40
        return 0.90

    return 0.55 if len(words) >= 4 else 0.40


class HeuristicEndOfUtterancePolicy:
    """Fast, zero-network lexical and punctuation EOU completeness policy."""

    def evaluate(
        self,
        observation: RecognitionObservation,
        *,
        threshold: float = 0.75,
    ) -> EndOfUtteranceDecision:
        score = score_turn_completeness(observation.text)
        if score <= 0.0:
            return EndOfUtteranceDecision(
                commit_early=False,
                score=0.0,
                reason="empty_or_noise",
            )
        if observation.is_final:
            return EndOfUtteranceDecision(
                commit_early=True,
                score=max(score, 1.0),
                reason="final_transcript",
            )
        if score >= float(threshold):
            return EndOfUtteranceDecision(
                commit_early=True,
                score=score,
                reason="complete_turn",
            )
        if score <= 0.30:
            return EndOfUtteranceDecision(
                commit_early=False,
                score=score,
                reason="incomplete_clause",
            )
        return EndOfUtteranceDecision(
            commit_early=False,
            score=score,
            reason="ambiguous_pause",
        )
