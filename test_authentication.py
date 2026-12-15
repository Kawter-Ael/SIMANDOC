
from getpass import getpass

from core.security.authentication import authenticate

from core.security.authorization import (
    has_permission,
)


username = input("Identifiant : ")

password = getpass("Mot de passe : ")

user = authenticate(username, password)


if user is None:

    print("[REFUSE] Identifiants incorrects.")

else:

    print("[OK] Authentification réussie.")

    print("Utilisateur :", user["username"])

    print("Role :", user["role"])

    print(
        "Acces RAG :",
        has_permission(user, "rag:query")
    )

    print(
        "Indexation :",
        has_permission(user, "documents:index")
    )

    print(
        "Gestion utilisateurs :",
        has_permission(user, "users:manage")
    )
