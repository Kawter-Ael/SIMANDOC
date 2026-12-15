
"""Configuration centralisée de la sécurité."""

import os
from dataclasses import dataclass


def read_integer(name, default, minimum, maximum):
    """Lire et contrôler une variable d'environnement."""

    value = os.getenv(name, str(default))

    try:
        value = int(value)
    except ValueError:
        raise ValueError(
            f"Configuration invalide : {name}"
        ) from None

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{name} doit être compris entre "
            f"{minimum} et {maximum}."
        )

    return value


@dataclass(frozen=True)
class SecurityConfig:

    max_question_length: int
    max_iterations: int
    max_context_chars: int
    max_proofs: int
    max_images: int


def load_security_config():

    return SecurityConfig(

        max_question_length=read_integer(
            "MAINTIDOC_MAX_QUESTION_LENGTH",
            4000, 1, 4000
        ),

        max_iterations=read_integer(
            "MAINTIDOC_MAX_ITERATIONS",
            3, 1, 3
        ),

        max_context_chars=read_integer(
            "MAINTIDOC_MAX_CONTEXT_CHARS",
            3600, 1, 3600
        ),

        max_proofs=read_integer(
            "MAINTIDOC_MAX_PROOFS",
            6, 1, 6
        ),

        max_images=read_integer(
            "MAINTIDOC_MAX_IMAGES",
            2, 0, 2
        )
    )


SECURITY_CONFIG = load_security_config()
