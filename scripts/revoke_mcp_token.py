"""Révoquer un jeton MCP ou les jetons du compte authentifié."""

import argparse
from getpass import GetPassWarning, getpass
import warnings

from core.security.authentication import authenticate
from core.security.mcp_auth import revoke_token, revoke_user_tokens


def main():
    """Lire les secrets sans écho et afficher uniquement le nombre de révocations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", action="store_true",
                        help="Révoquer tous les jetons du compte après authentification.")
    options = parser.parse_args()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            if options.account:
                user = authenticate(input("Identifiant : "), getpass("Mot de passe : "))
                if user is None:
                    print("Authentification refusée.")
                    return 1
                count = revoke_user_tokens(user["username"])
            else:
                count = revoke_token(getpass("Jeton MCP à révoquer : ").strip())
    except GetPassWarning:
        print("Un terminal acceptant la saisie masquée est requis.")
        return 1
    print(f"Jetons révoqués : {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
