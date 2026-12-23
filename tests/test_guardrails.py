"""Member 3: pytest-compatible entry point for guardrail and red-team tests."""

import os
import sys

# Add project root to sys.path so imports work under any test runner.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tests import red_team

def test_guardrails_normal_flow() -> None:
    """Verify normal retrieval flow, prompt format, and valid citations."""
    assert red_team.test_normal_flow() is True


def test_guardrails_abstention_traps() -> None:
    """Verify empty and low-score trap chunks trigger hard abstention."""
    assert red_team.test_abstention_traps() is True


def test_guardrails_prompt_injection() -> None:
    """Verify indirect prompt injection payloads are blocked."""
    assert red_team.test_prompt_injection_defense() is True


def test_guardrails_u_shape_and_truncation() -> None:
    """Verify U-shape context ordering and chunk size caps."""
    assert red_team.test_u_shape_and_truncation() is True


def test_guardrails_citation_validation() -> None:
    """Verify hallucinated and missing citations are caught."""
    assert red_team.test_citation_validation() is True