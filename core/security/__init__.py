
"""Module de sécurité MaintiDoc SAN."""

from .config import SECURITY_CONFIG, SecurityConfig

from .input_validation import (
    InputValidationError,
    validate_question,
    validate_iterations,
)

__all__ = [
    "SECURITY_CONFIG",
    "SecurityConfig",
    "InputValidationError",
    "validate_question",
    "validate_iterations",
]

from .prompt_guard import (
    PromptInjectionError,
    detect_prompt_injection,
    guard_question,
    inspect_evidence,
)

__all__ += [
    "PromptInjectionError",
    "detect_prompt_injection",
    "guard_question",
    "inspect_evidence",
]
from .audit import audit_event

__all__ += [
    "audit_event",
]