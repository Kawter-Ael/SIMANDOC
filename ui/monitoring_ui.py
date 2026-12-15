"""Indicateurs administrateur; le journal complet reste privé."""
import json
import streamlit as st
from core.monitoring import audit_summary
from core.security.audit import AUDIT_PATH
from ui.auth_ui import require_permission


def render_operational_metrics():
    require_permission('diagnostics:run')
    st.subheader('Indicateurs opérationnels')
    st.caption('Échantillon des derniers 64 Kio du journal courant : ni cumul historique ni taux de réussite du LLM.')
    try:
        report = audit_summary(AUDIT_PATH)
    except OSError:
        st.info('Journal opérationnel indisponible.')
        return
    cols = st.columns(4)
    for col, name, value in zip(cols, ('Événements', 'Succès', 'Refus', 'Erreurs'),
                                (report['n'], report['statuses']['success'], report['statuses']['denied'], report['statuses']['error'])):
        col.metric(name, value)
    if report['events']:
        st.dataframe([{'Événement': event, 'Nombre': n} for event, n in report['events'].items()], hide_index=True)
    st.download_button('Exporter les indicateurs agrégés', json.dumps(report, indent=2),
                       'monitoring_metrics.json', 'application/json', on_click='ignore')
    st.caption('MLflow local : importer les exports JSON avec scripts/log_mlflow.py (voir docs/PATCH04_MLFLOW.md).')
