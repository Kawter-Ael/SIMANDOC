
from getpass import getpass

from core.security.authentication import create_user


def main():

    username = input("Identifiant : ").strip()

    role = input(
        "Role (admin/technicien) : "
    ).strip()

    password = getpass("Mot de passe : ")

    confirmation = getpass(
        "Confirmer le mot de passe : "
    )

    if password != confirmation:

        print("Les mots de passe sont différents.")
        return

    try:

        create_user(
            username,
            password,
            role
        )

        print("Utilisateur créé avec succès.")

    except ValueError as error:

        print(error)


if __name__ == "__main__":
    main()
