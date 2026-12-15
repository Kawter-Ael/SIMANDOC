
"""Validation des entrées utilisateur."""

import unicodedata

from .config import SECURITY_CONFIG


class InputValidationError(ValueError):
    """Erreur de validation des entrées."""
    pass


def validate_question(question):
    """Vérifier et normaliser la question."""

    # Vérifier le type de la question.
    if not isinstance(question, str):
        raise InputValidationError(
            "La question doit être une chaîne de caractères."
        )

    # Vérifier la longueur avant traitement.
    if len(question) > SECURITY_CONFIG.max_question_length:
        raise InputValidationError(
            "La question est trop longue."
        )

    # Normaliser les caractères Unicode.
    question = unicodedata.normalize("NFC", question)

    # Supprimer les espaces au début et à la fin.
    question = question.strip()

    # Vérifier que la question n'est pas vide.
    if not question:
        raise InputValidationError(
            "La question ne doit pas être vide."
        )

    # Vérifier les caractères de contrôle.
    for char in question:
        if (
            unicodedata.category(char) == "Cc"
            and char not in ("\n", "\t", "\r")
        ):
            raise InputValidationError(
                "Caractère de contrôle interdit."
            )

    # Vérifier la longueur après normalisation.
    if len(question) > SECURITY_CONFIG.max_question_length:
        raise InputValidationError(
            "La question est trop longue."
        )

    return question


def validate_iterations(max_iterations):
    """Contrôler le nombre maximal de recherches."""

    if type(max_iterations) is not int:
        raise InputValidationError(
            "Le nombre d'itérations doit être un entier."
        )

    if not 1 <= max_iterations <= SECURITY_CONFIG.max_iterations:
        raise InputValidationError(
            "Nombre d'itérations non autorisé."
        )

    return max_iterations
