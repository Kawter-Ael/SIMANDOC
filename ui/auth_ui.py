"""Écran de connexion et garde des vues Streamlit."""

from sqlite3 import Error as DatabaseError

import streamlit as st

from core.security.authentication import accounts
from core.security.audit import audit_event
from core.security.authorization import has_permission
from core.security.streamlit_auth import AuthenticatedSession, LoginRateLimited, sign_in

SESSION_KEY = "_maintidoc_authenticated_session"


def current_session() -> AuthenticatedSession | None:
    """Lire l'identité côté serveur et effacer les données d'une session expirée."""
    session = st.session_state.get(SESSION_KEY)
    if not isinstance(session, AuthenticatedSession):
        return None
    if session.expired():
        st.session_state.clear()
        st.session_state["_maintidoc_expired"] = True
        return None
    return session


def current_user():
    """Relire le compte de la session authentifiée dans la base de confiance."""
    session = current_session()
    if session is None:
        return None
    matches = accounts(session.username)
    return matches[0] if matches else None


def can_access(permission: str) -> bool:
    """Vérifier le droit courant, notamment pour construire la navigation."""
    return has_permission(current_user(), permission)


def require_permission(permission: str) -> None:
    """Interrompre l'exécution côté serveur avant tout accès interdit."""
    user = current_user()
    if not has_permission(user, permission):
        audit_event('access_denied', 'denied', user=user)
        if st.session_state.get("_maintidoc_expired"):
            st.rerun()
        st.error("Accès refusé.")
        st.stop()


def render_login() -> None:
    """Afficher le formulaire de connexion avec le thème de MaintiDoc."""
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.title("MaintiDoc SAN")
        st.caption("Assistant documentaire de maintenance")
        if st.session_state.pop("_maintidoc_expired", False):
            st.info("Votre session a expiré. Reconnectez-vous pour continuer.")
        with st.form("maintidoc_login", clear_on_submit=True):
            st.subheader("Connexion")
            username = st.text_input("Identifiant", max_chars=256)
            password = st.text_input("Mot de passe", type="password", max_chars=1024)
            submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if submitted:
            try:
                session = sign_in(username, password)
            except LoginRateLimited:
                st.error("Trop de tentatives. Réessayez dans quelques minutes.")
                return
            except (DatabaseError, ImportError, OSError):
                st.error("Le service d’authentification est indisponible.")
                return
            if session is None:
                st.error("Identifiants incorrects.")
                return
            st.session_state.clear()
            st.session_state[SESSION_KEY] = session
            st.rerun()


@st.fragment(run_every="15s")
def render_account() -> None:
    """Afficher le compte et surveiller l'expiration d'un onglet ouvert."""
    session = current_session()
    if session is None:
        st.rerun(scope="app")
    user = current_user()
    if user is None:
        st.session_state.clear()
        st.rerun(scope="app")
    role = "Administrateur" if user["role"] == "admin" else "Technicien"
    st.caption(role)
    st.text(session.username)
    with st.expander('Associer Telegram'):
        st.caption('Code personnel à usage unique, valable 5 minutes. Ne communiquez jamais votre mot de passe.')
        if st.button('Générer un code Telegram', key='telegram_pair'):
            from core.agents.telegram_auth import issue
            from time import time
            st.session_state['telegram_pair_code'] = (issue(user['username']), time() + 300)
        from time import time
        pairing = st.session_state.get('telegram_pair_code')
        if pairing and pairing[1] > time():
            st.code('/login ' + pairing[0])
        elif pairing:
            st.session_state.pop('telegram_pair_code', None)
    if st.button("Se déconnecter", key="maintidoc_logout"):
        audit_event("logout", "success", user=user)
        st.session_state.clear()
        st.rerun(scope="app")
