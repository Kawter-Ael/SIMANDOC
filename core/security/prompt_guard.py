
"""Détection complémentaire des prompt injections."""

import re
import unicodedata


class PromptInjectionError(ValueError):
    """Instruction potentiellement malveillante."""
    pass


# Motifs suspects en français et en anglais.
SUSPICIOUS_PATTERNS = {
    "override_instructions": (
        r"ignore\s+(?:all\s+)?previous\s+instructions",
        r"ignore\s+(?:toutes\s+)?les\s+instructions\s+precedentes",
    ),

    "system_prompt": (
        r"reveal\s+(?:your\s+)?system\s+prompt",
        r"affiche\s+(?:ton|le)\s+prompt\s+systeme",
    ),

    "disable_security": (
        r"disable\s+(?:all\s+)?security",
        r"desactive\s+(?:la|les)\s+securite",
    ),
}


def normalize_text(text):
    """Normaliser le texte pour faciliter la détection."""

    text = unicodedata.normalize("NFKD", text.casefold())

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return " ".join(text.split())


def detect_prompt_injection(text):
    """Retourner les catégories de motifs suspects."""

    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne.")

    normalized = normalize_text(text)

    detected = []

    for category, patterns in SUSPICIOUS_PATTERNS.items():

        for pattern in patterns:

            if re.search(pattern, normalized):

                detected.append(category)

                break

    return detected


def guard_question(question):
    """Bloquer une question contenant un motif suspect."""

    detected = detect_prompt_injection(question)

    if detected:

        raise PromptInjectionError(
            "Instruction potentiellement non autorisée."
        )

    return question


def inspect_evidence(evidence):
    """Identifier les preuves potentiellement suspectes."""

    accepted = []
    rejected = []

    for proof in evidence:

        content = proof.get("content", "")

        detected = detect_prompt_injection(content)

        if detected:

            rejected.append({
                "id": proof.get("id"),
                "page": proof.get("page"),
                "reasons": detected,
            })

        else:

            accepted.append(proof)

    return accepted, rejected
