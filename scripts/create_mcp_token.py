
"""Créer un token MCP pour un utilisateur authentifié."""

import argparse
from getpass import getpass
from pathlib import Path
from tempfile import NamedTemporaryFile

from core.security.authentication import authenticate

from core.security.mcp_auth import create_token, revoke_token


def main():
    """Vérifier les identifiants et enregistrer le jeton dans le dossier utilisateur."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maintenance", action="store_true", help="Jeton personnel de maintenance, jamais jeton de service")
    args = parser.parse_args()
    username = input("Identifiant : ")

    password = getpass("Mot de passe : ")

    user = authenticate(username, password)

    if user is None:
        print("Authentification refusée.")
        return 1

    directory = Path.home() / ".maintidoc"
    directory.mkdir(mode=0o700, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="ascii", dir=directory, prefix="mcp-",
                            suffix=".token", delete=False) as output:
        token = None
        try:
            token = create_token(user["username"], maintenance=args.maintenance)
            output.write(token + "\n")
            output.flush()
        except Exception:
            output.close()
            Path(output.name).unlink(missing_ok=True)
            if token is not None:
                revoke_token(token)
            raise

    print("Token MCP créé.")
    print("Utilisateur :", user["username"])
    print("Role :", user["role"])
    print("Expiration : 24 heures")
    print("Usage :", "maintenance personnelle" if args.maintenance else "documentaire")
    print("Fichier privé :", output.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
 