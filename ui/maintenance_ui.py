"""Interface humaine de confirmation; jamais de validation par le LLM."""
from uuid import uuid4
import anyio
import streamlit as st
from core import maintenance, mcp_client
from core.security.mcp_auth import authenticate_token, hash_token, is_maintenance_token_hash
from ui.auth_ui import current_user, require_permission


def render_maintenance():
    require_permission('maintenance:read')
    if not mcp_client.compose_enabled():
        st.info('Les outils métier intégrés nécessitent Docker Compose.')
        return
    st.caption('Registre privé : seuls vos tickets sont visibles. Aucune donnée historique importée.')
    token = st.text_input('Jeton MCP personnel de maintenance', type='password', max_chars=128, key='maint_personal_token')
    if not token:
        st.info('Générez un jeton avec scripts.create_mcp_token --maintenance. Ne partagez pas ce jeton.')
        return
    try:
        principal = authenticate_token(token)
        user = current_user()
        if not user or not principal or principal['username'] != user['username'] or principal['role'] != user['role'] or not is_maintenance_token_hash(hash_token(token)):
            st.error('Jeton personnel invalide, expiré ou associé à un autre compte.')
            return
    except Exception:
        st.error('Authentification MCP indisponible.')
        return

    def call(name, request):
        try:
            result = anyio.run(mcp_client.call_maintenance_tool, name, request, token)
            if result.get('isError') or not isinstance(result.get('structuredContent'),dict):
                st.error('Opération MCP refusée ou indisponible.')
                return None
            return result['structuredContent']
        except Exception:
            st.error('Service MCP indisponible ou opération refusée.')
            return None

    equipment = st.text_input('Identifiant équipement SAN', max_chars=80, key='maint_equipment')
    c1,c2 = st.columns(2)
    if c1.button('Historique équipement', key='maint_history'):
        result = call('get_equipment_history', {'equipment_id': equipment})
        if result is not None:
            st.write(result.get('items') or 'Aucun historique enregistré.')
    if c2.button('Tickets ouverts', key='maint_open'):
        result = call('get_open_tickets', {'equipment_id': equipment})
        if result is not None:
            st.write(result.get('items') or 'Aucun ticket ouvert.')
    with st.form('maint_prepare'):
        description = st.text_area('Description du problème (sans secret)', max_chars=1000)
        prepare = st.form_submit_button('Préparer un brouillon')
    draft_key = 'maint_draft'
    request_key = 'maint_pending_request'
    if prepare:
        require_permission('maintenance:create')
        previous = st.session_state.get(request_key)
        identity = (user['username'], equipment, description)
        request_id = previous[1] if previous and previous[0] == identity else uuid4().hex
        st.session_state[request_key] = (identity,request_id)
        result = call('prepare_ticket', {'equipment_id':equipment,'description':description,'request_id':request_id})
        if result is not None:
            st.session_state[draft_key] = (user['username'],result)
            st.session_state.pop(request_key,None)
    stored = st.session_state.get(draft_key)
    if not stored or stored[0] != user['username']:
        return
    draft = stored[1]
    st.subheader('Brouillon à vérifier')
    st.text('Équipement : '+draft['equipment_id'])
    st.text(draft['description'])
    st.caption('État : '+draft['state']+' — expiration après 10 minutes.')
    if draft['state'] == 'pending':
        confirmed = st.checkbox('Je confirme exactement ce brouillon.',key='maint_confirm_'+draft['draft_id'])
        c1,c2 = st.columns(2)
        approve = c1.button('Approuver',disabled=not confirmed,key='maint_approve_'+draft['draft_id'])
        refuse = c2.button('Refuser',key='maint_refuse_'+draft['draft_id'])
        if approve or refuse:
            require_permission('maintenance:create')
            try:
                draft['state'] = maintenance.decide_ticket(current_user(),draft['draft_id'],draft['equipment_id'],draft['description'],approve)
                st.session_state[draft_key] = (user['username'],draft)
                st.rerun()
            except maintenance.MaintenanceError:
                st.error('Brouillon modifié, expiré ou déjà traité.')
            except Exception:
                st.error('Registre de maintenance indisponible.')
    if draft['state'] == 'approved':
        if st.button('Créer le ticket approuvé',key='maint_create_'+draft['draft_id']):
            require_permission('maintenance:create')
            result = call('create_ticket', {'draft_id':draft['draft_id']})
            if result is not None:
                st.success('Ticket créé : '+result['ticket_id'])
                st.session_state.pop(draft_key,None)
    elif draft['state'] == 'refused':
        st.info('Brouillon refusé : aucun ticket créé.')
