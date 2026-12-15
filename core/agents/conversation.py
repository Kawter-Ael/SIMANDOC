"""Routage conversationnel commun, sans accès documentaire."""
import re
import unicodedata

def smalltalk_reply(prompt):
    """Router uniquement des intentions conversationnelles explicites, sans RAG."""
    if not prompt:
        return None
    normalized = ''.join(
        char for char in unicodedata.normalize('NFKD', prompt.casefold())
        if not unicodedata.combining(char)
    )
    normalized = ' '.join(re.sub(r'[^\w\s]', ' ', normalized).split())
    greetings = {'bonjour', 'salut', 'bonsoir', 'hello', 'hi', 'coucou'}
    thanks = {'merci', 'merci beaucoup', 'thanks', 'thank you'}
    identity = {
        'qui es tu', 'qui tu es', 'qui tu as', 'qui est tu', 'tu es qui',
        'vous etes qui', 'qui etes vous', 'qui est ce', 'presente toi',
        'presentez vous', 'c est quoi maintidoc', 'qu est ce que maintidoc',
        'qu est ce que tu peux faire', 'que peux tu faire', 'tu fais quoi',
        'who are you', 'what can you do',
        'tu es', 'tu est', 'tu etes', 'tu es quoi', 'tu est qui',
        'vous etes', 'vous etes quoi', 'qui es tu exactement',
        'qui tu es exactement', 'tu es qui exactement',
        'quel est ton nom', 'comment tu t appelles',
        'comment t appelles tu', 'c est qui maintidoc',
        'tu es un assistant', 'tu es un robot', 'tu es une ia',
    }
    personal = {
        'je suis qui', 'que je suis', 'qui suis je', 'moi je suis qui', 'tu sais qui je suis',
        'est ce que tu me connais', 'tu me connais', 'who am i',
    }
    domain = {
        'le domaine qu on a', 'quel est notre domaine', 'c est quoi notre domaine',
        'notre domaine', 'quel est ton domaine', 'quel est votre domaine',
        'ton domaine', 'dans quel domaine travailles tu',
        'quel est le domaine de maintidoc', 'sur quoi travailles tu',
    }
    wellbeing = {'comment ca va', 'ca va', 'comment vas tu', 'comment allez vous'}
    # Une salutation ne doit jamais intercepter une question technique.
    for greeting in greetings:
        if normalized.startswith(greeting + ' '):
            normalized = normalized[len(greeting) + 1:]
            break
    if normalized in thanks:
        return 'Avec plaisir ! Je reste disponible pour vos questions sur la maintenance SAN.'
    if normalized in personal:
        return ('Je ne connais pas votre identité personnelle. Je peux vous accompagner '
                'dans vos recherches documentaires sur la maintenance SAN.')
    if normalized in domain:
        return ('Mon domaine est la maintenance des réseaux de stockage SAN '
                '(Storage Area Network) : diagnostic documentaire, équipements, '
                'chemins Fibre Channel et codes d’alerte. Mes réponses techniques '
                's’appuient sur les documents auxquels vous avez accès.')
    if normalized in wellbeing:
        return 'Je suis disponible pour vous aider avec vos questions de maintenance SAN.'
    if normalized in greetings or normalized in identity:
        # Conserver le contrat du test existant.
        return ('Bonjour. Je peux rechercher des preuves dans vos documents de maintenance SAN. '
                'Je suis MaintiDoc SAN, votre assistant intelligent de maintenance.')
    return None

