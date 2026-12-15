"""Vue Streamlit autonome, volontairement séparée du contexte documentaire."""
import streamlit as st
from core.agents.direct import direct_answer
from core.agents.providers import provider_settings, model_name
from core.security import SECURITY_CONFIG, InputValidationError, PromptInjectionError
from core.security.audit import audit_event
from core.security.authorization import has_permission
from ui.auth_ui import current_user, require_permission


def available_models(*, allow_groq=False):
    settings = provider_settings()
    local = model_name('local')
    choices = {'local': ('Qwen fine-tuné · ' if local == 'maintidoc-san:v1' else 'Modèle local · ') + local}
    if settings.base_model:
        choices['base'] = 'Modèle de base · ' + settings.base_model
    if allow_groq and settings.groq_ready:
        choices['groq'] = 'Groq · ' + settings.groq_model
    return choices


def choose_model(choices, key):
    if st.session_state.get(key) not in choices:
        st.session_state[key] = next(iter(choices))
    return st.selectbox('Modèle de génération', list(choices),
                        format_func=choices.__getitem__, key=key)


def _render_direct_answer(answer, choice):
    if choice == 'groq':
        st.text(answer)
    else:
        # Pas de HTML actif ni d'images distantes rendues automatiquement.
        st.markdown(answer.replace('![', r'\!['), unsafe_allow_html=False)


def render_direct(on_question, settings=None):
    require_permission('rag:query')
    principal = current_user()
    st.title('Assistant IA — sans RAG')
    st.caption('Connaissances générales SAN · Aucune recherche dans les PDF ou Qdrant. '
               'Chaque question est indépendante ; l’historique reste affiché localement.')
    st.info('Mode pédagogique non documentaire : réponses non vérifiées. Pour un équipement, '
            'une alerte précise ou une procédure de maintenance, privilégiez le mode RAG pour vérifier les informations.')
    admin = has_permission(principal, 'diagnostics:run')
    choices = available_models(allow_groq=admin)
    with settings if settings is not None else st.container():
        choice = choose_model(choices, 'agent_direct_model')
    if choice == 'groq':
        st.caption('La question sera envoyée au service Groq. Aucun document ni historique ne sera transmis.')
        confirmed = st.checkbox('Je confirme que cette question ne contient aucune donnée confidentielle.',
                                key='agent_direct_cloud_confirm')
    else:
        confirmed = False
    st.caption(f'● {model_name(choice)} · {"Groq cloud" if choice == "groq" else "Ollama local"}')
    if admin and not provider_settings().groq_ready:
        st.caption('Groq indisponible : renseignez la configuration serveur et autorisez le mode public.')
    histories = st.session_state.setdefault('agent_direct_history', {})
    history = histories.setdefault(choice, [])

    def verify():
        now = current_user()
        if now != principal or not has_permission(now, 'rag:query'):
            raise PermissionError('Session modifiée ou expirée.')
        if choice == 'groq' and (not has_permission(now, 'diagnostics:run') or not confirmed):
            raise PermissionError('Envoi distant non autorisé.')

    for item in history:
        verify_history = current_user()
        if verify_history != principal or not has_permission(verify_history, 'rag:query'):
            st.stop()
        with st.chat_message('user'):
            st.text(item['question'])
        with st.chat_message('assistant', avatar=':material/support_agent:'):
            _render_direct_answer(item['answer'], choice)
            st.caption(f"{item['model']} · Non documentaire · {item['seconds']:.1f} s")
    prompt = st.chat_input('Posez votre question…', key='direct_chat_input',
                           max_chars=SECURITY_CONFIG.max_question_length,
                           disabled=choice == 'groq' and not confirmed)
    if not prompt:
        return
    on_question(prompt)
    with st.chat_message('user'):
        st.text(prompt)
    with st.chat_message('assistant', avatar=':material/support_agent:'):
        try:
            with st.spinner('Génération de la réponse sans RAG…', show_time=True):
                result = direct_answer(prompt, choice, user=principal, verify=verify,
                                       public_confirmed=confirmed)
            verify()
            audit_event('direct_query', 'success', user=principal, tool='direct_' + choice)
            history[:] = [*history, {'question': prompt, **result}][-12:]
            _render_direct_answer(result['answer'], choice)
            st.caption(f"{result['model']} · Non documentaire · {result['seconds']:.1f} s")
        except (PermissionError, InputValidationError, PromptInjectionError):
            audit_event('direct_query', 'denied', user=principal, tool='direct_' + choice)
            st.warning('Question refusée ou autorisation insuffisante.')
        except Exception:
            audit_event('direct_query', 'error', user=principal, tool='direct_' + choice)
            st.error('Le modèle sélectionné est indisponible. Vérifiez sa configuration.')
