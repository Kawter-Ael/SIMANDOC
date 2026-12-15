"""Inférence pédagogique sans accès documentaire, sans outils ni citations RAG."""
import json
from time import perf_counter

from core.agents.providers import cloud_client, model_name, provider_settings
from core.security import guard_question, validate_question
from core.security.authorization import require_permission

DIRECT_PROMPT = """Tu es MaintiDoc, assistant pédagogique sur les technologies SAN.
Réponds en français avec tes connaissances internes, y compris celles acquises lors
de l'entraînement. Le mode SANS RAG n'exige aucune preuve, citation ou PDF pour
expliquer un concept SAN connu (WWPN, MPIO, zoning, etc.). N'applique pas les règles
du mode documentaire à ces questions. Tu n'as reçu aucun manuel et n'as aucun accès
au matériel. N'invente pas de référence, de page ou de résultat d'inspection.
Pour un code, seuil ou équipement spécifique que tu ne connais pas avec certitude,
indique ton incertitude et recommande le mode documentaire. Ne donne pas de
consignes d'intervention opérationnelle et ne révèle aucun secret. Ne prétends pas
que ta réponse a été vérifiée. Sois concis. Réponds en texte lisible."""


# Le mode local est pedagogique : pas de contrat de preuve ni de sortie JSON.
LOCAL_DIRECT_PROMPT = """Tu es MaintiDoc, un assistant IA conversationnel spécialisé en SAN, stockage et réseaux.
Réponds naturellement en français aux questions de l'utilisateur, comme dans une conversation avec Ollama.
Utilise tes connaissances générales et celles acquises pendant ton entraînement. Explique les concepts, leur rôle,
leur fonctionnement et donne des exemples utiles lorsque cela aide. Adapte la longueur à la question et utilise
le Markdown (paragraphes, listes et titres) si pertinent. Ne demande pas de PDF ou de preuves pour une question
que tu peux traiter avec tes connaissances. Aucun format JSON ni citation documentaire n'est requis.
Si une information spécifique est inconnue, reconnais cette incertitude sans inventer. Ne prétends pas avoir
consulté un document ni inspecté un équipement. Ne donne pas de consignes d'intervention opérationnelle,
ne révèle aucun secret et ne prétends pas que ta réponse a été vérifiée."""


def _read_answer(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Réponse du modèle vide ou inattendue.')
    # Le LLM SFT peut conserver son format JSON malgré les instructions de mode direct.
    raw = content.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = raw.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    try:
        value = json.loads(raw)
    except ValueError:
        return content.strip()
    if isinstance(value, dict) and isinstance(value.get('answer'), str):
        answer = value['answer'].strip()
        return answer or 'Le modèle n’a pas fourni de réponse exploitable. Reformulez votre question.'
    return content.strip()


def direct_answer(question, choice, *, user, verify, public_confirmed=False):
    """N'appelle jamais le pipeline RAG. Vérifie l'identité avant et après l'inférence."""
    require_permission(user, 'rag:query')
    question = guard_question(validate_question(question))
    verify()
    if choice == 'groq':
        require_permission(user, 'diagnostics:run')
        if public_confirmed is not True or not provider_settings().groq_ready:
            raise PermissionError('Envoi distant non autorisé.')
    model = model_name(choice)
    started = perf_counter()
    if choice == 'groq':
        from langchain_core.messages import HumanMessage, SystemMessage
        from langsmith import tracing_context
        # Ni contexte RAG, ni historique de conversation, ni identité du compte.
        verify()
        with tracing_context(enabled=False):
            reply = cloud_client().invoke([SystemMessage(content=DIRECT_PROMPT),
                                          HumanMessage(content=question)])
        content = reply.content
    else:
        from ollama import Client
        from storage_config import ollama_host, ollama_timeout
        response = Client(host=ollama_host(), timeout=ollama_timeout()).chat(
            model=model, messages=[{'role': 'system', 'content': LOCAL_DIRECT_PROMPT},
                                   {'role': 'user', 'content': question}],
            # Conserver la temperature configuree dans le modele Ollama.
            options={'num_ctx': 4096, 'num_predict': 1536},
            keep_alive='0s')
        content = response.message.content
    verify()
    return {'answer': _read_answer(content), 'model': model, 'backend': choice,
            'seconds': perf_counter() - started}
