
"""Chargement et encodage avec BGE-M3 et CLIP."""


# ============================================================
# 1. IMPORTS ET CONFIGURATION
# ============================================================

# Permet de conserver les modèles chargés en mémoire (cache).
from functools import lru_cache

# Permet de manipuler les données au format JSON.
import json

# Permet de journaliser les informations et les erreurs.
import logging

# Permet d'utiliser les expressions régulières.
import re

# Permet de gérer les accès concurrents aux modèles.
import threading


# Importation des fonctions de traitement documentaire.
from core.document_processing import (
    InvalidNotebookExport,
    _extract_for_index,
    load_notebook_extraction
)

# Importation des structures utilisées pour la provenance
# et la traçabilité des embeddings.
from core.storage.qdrant import (
    EncodedBatch,
    EncoderProfile,
    UNKNOWN,
    digest
)

# Récupération des paramètres définis dans le fichier config.py.
# TEXT_MODEL : identifiant du modèle textuel BGE-M3.
# IMAGE_MODEL : identifiant du modèle visuel CLIP.
# INDEX_CONFIG : configuration associée à l'indexation.
from core.storage.config import IMAGE_MODEL, INDEX_CONFIG, TEXT_MODEL


# ============================================================
# 2. MODÈLE BGE-M3 : VECTORISATION TEXTUELLE
# ============================================================

# Conserver une instance du modèle en mémoire afin
# d'éviter son rechargement à chaque appel.
@lru_cache(maxsize=1)
def text_model():

    # Importer l'interface de LlamaIndex permettant
    # d'utiliser les modèles d'embedding Hugging Face.
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    # Charger et retourner le modèle BGE-M3.
    return HuggingFaceEmbedding(
        model_name=TEXT_MODEL,  # Identifiant du modèle
        device='cpu',          # Exécution sur CPU
        normalize=True         # Normalisation des vecteurs
    )


# Transformer une liste de textes en embeddings.
# Cette fonction est principalement utilisée pour l'indexation.
def encode_text(values):

    # Acquérir le verrou pour contrôler les accès concurrents.
    # Le verrou sera automatiquement libéré à la fin du bloc.
    with _model_lock:

        # Récupérer BGE-M3 et vectoriser les textes par lots.
        # Retourner un vecteur pour chaque texte.
        return text_model().get_text_embedding_batch(
            values,              # Liste des textes à encoder
            show_progress=False  # Masquer la barre de progression
        )


# Transformer la question de l'utilisateur en embedding.
# Cette fonction intervient dans la recherche documentaire.
def encode_question(question):

    # Protéger l'accès concurrent au modèle.
    with _model_lock:

        # Récupérer le même modèle BGE-M3.
        # Produire et retourner le vecteur de la question.
        return text_model().get_query_embedding(question)


# ============================================================
# 3. MODÈLE CLIP : VECTORISATION MULTIMODALE
# ============================================================

# CLIP représente les images et les requêtes textuelles
# dans un même espace vectoriel pour la recherche visuelle.

# Conserver le modèle CLIP en mémoire.
@lru_cache(maxsize=1)
def image_model():

    # Importer la classe permettant de charger le modèle CLIP.
    from sentence_transformers import SentenceTransformer

    # Charger et retourner CLIP sur CPU.
    return SentenceTransformer(
        IMAGE_MODEL,
        device='cpu'
    )


# Transformer des images ou des requêtes textuelles
# en embeddings appartenant à l'espace vectoriel de CLIP.
def encode_images_or_query(values):

    # Contrôler les accès concurrents au modèle.
    with _model_lock:

        # Récupérer CLIP et encoder les données reçues.
        return image_model().encode(
            values,                     # Images ou textes
            normalize_embeddings=True, # Normaliser les vecteurs
            show_progress_bar=False     # Masquer la progression
        )


# ============================================================
# 4. GESTION DES MODÈLES
# ============================================================

# Créer un verrou réentrant (Reentrant Lock).
# Il permet de protéger les opérations d'encodage.
# Un même thread peut acquérir plusieurs fois ce verrou,
# notamment lorsque les fonctions s'appellent entre elles.
_model_lock = threading.RLock()


# Créer un logger associé au module embedding_models.
# Il permet de transmettre des messages de journalisation.
logger = logging.getLogger('embedding_models')


# ============================================================
# 5. PROVENANCE DES EMBEDDINGS
# ============================================================

# La provenance permet de conserver les informations
# décrivant la manière dont les embeddings sont produits.
#
# Objectifs :
# - Identifier la révision du modèle utilisé.
# - Identifier les paramètres de prétraitement.
# - Faciliter la reproductibilité.
# - Faciliter la vérification de la compatibilité des vecteurs.


# ------------------------------------------------------------
# 5.1. RÉCUPÉRATION DE LA RÉVISION DU MODÈLE
# ------------------------------------------------------------

def _model_revision(module):

    # Rechercher la configuration dans l'attribut model.
    # getattr retourne None si l'attribut recherché est absent.
    config = getattr(
        getattr(module, 'model', None),
        'config',
        None
    )

    # Si la configuration n'a pas été trouvée,
    # effectuer une deuxième recherche dans auto_model.
    if config is None:

        config = getattr(
            getattr(module, 'auto_model', None),
            'config',
            None
        )

    # Récupérer l'identifiant de révision du modèle.
    revision = getattr(config, '_commit_hash', None)

    # Vérifier que la révision est une chaîne de caractères
    # contenant exactement 40 caractères hexadécimaux.
    #
    # Si elle est valide, retourner la révision.
    # Sinon, retourner UNKNOWN.
    return revision if isinstance(revision, str) and re.fullmatch(
        r'[0-9a-f]{40}', revision
    ) else UNKNOWN


# ------------------------------------------------------------
# 5.2. CONSTRUCTION DU PROFIL DE L'ENCODEUR
# ------------------------------------------------------------

def _profile(backend, module, preprocessing, normalize):

    # Récupérer dynamiquement la dimension des embeddings
    # à partir du modèle réellement chargé.
    dimension = backend.get_sentence_embedding_dimension()

    # Ajouter les informations logicielles déclarées
    # dans la configuration INDEX_CONFIG.
    preprocessing['runtime'] = {
        key: INDEX_CONFIG[key]
        for key in (
            'llama-index-embeddings-huggingface',
            'sentence-transformers',
            'transformers'
        )
    }

    # Construire et retourner un profil de l'encodeur.
    return EncoderProfile(
        _model_revision(module),  # Révision du modèle
        preprocessing,            # Paramètres de prétraitement
        normalize,                # État de la normalisation
        dimension                 # Dimension des vecteurs
    )


# ------------------------------------------------------------
# 5.3. PROFIL D'ENCODAGE TEXTUEL : BGE-M3
# ------------------------------------------------------------

def text_encoding_profile():

    # Protéger l'accès au modèle pendant la lecture
    # de sa configuration interne.
    with _model_lock:

        # Récupérer le modèle BGE-M3 déjà chargé.
        model = text_model()

        # Accéder au backend interne du modèle LlamaIndex.
        backend = model._model

        # Récupérer le premier module du backend.
        module = backend[0]

        # Récupérer le tokenizer du module s'il existe.
        # Le tokenizer transforme le texte en tokens.
        tokenizer = getattr(module, 'tokenizer', None)

        # Récupérer la méthode to_str permettant
        # de sérialiser la configuration du tokenizer.
        serialize = getattr(
            getattr(tokenizer, 'backend_tokenizer', None),
            'to_str',
            None
        )

        # Initialiser l'empreinte à une valeur inconnue.
        tokenizer_hash = UNKNOWN

        # Vérifier que la méthode de sérialisation
        # existe et peut être appelée.
        if callable(serialize):

            # Convertir la représentation JSON du tokenizer
            # en dictionnaire Python.
            settings = json.loads(serialize())

            # Retirer les paramètres dynamiques de troncature.
            # Ils peuvent varier pendant le traitement des lots.
            settings.pop('truncation', None)

            # Retirer les paramètres dynamiques de remplissage.
            # Cela permet de stabiliser l'empreinte calculée.
            settings.pop('padding', None)

            # Calculer une empreinte de la configuration :
            # 1. Convertir le dictionnaire en chaîne JSON.
            # 2. Trier les clés pour stabiliser le résultat.
            # 3. Convertir la chaîne en octets UTF-8.
            # 4. Calculer le hash avec digest().
            tokenizer_hash = digest(
                json.dumps(
                    settings,
                    sort_keys=True
                ).encode('utf-8')
            )

        # Récupérer la longueur maximale des séquences
        # que le backend est configuré pour traiter.
        max_length = getattr(
            backend,
            'max_seq_length',
            None
        )

        # Construire un dictionnaire décrivant
        # les paramètres de prétraitement du texte.
        preprocessing = {

            # Méthode utilisée pour encoder les documents.
            'input_stage':
                'HuggingFaceEmbedding.get_text_embedding_batch',

            # Nom du prompt utilisé pour les textes.
            'prompt_name': 'text',

            # Récupérer l'instruction d'encodage textuel.
            # Retourner UNKNOWN si elle est indisponible.
            'prompt': getattr(
                backend, 'prompts', {}
            ).get('text', UNKNOWN),

            # Longueur maximale des séquences.
            'max_seq_length':
                max_length if max_length is not None else UNKNOWN,

            # Nom de la classe du tokenizer.
            'tokenizer_class':
                type(tokenizer).__name__
                if tokenizer is not None else UNKNOWN,

            # Empreinte de la configuration du tokenizer.
            'tokenizer_sha256': tokenizer_hash,

            # Côté de suppression des tokens lorsque
            # la séquence dépasse la longueur maximale.
            'truncation_side': getattr(
                tokenizer,
                'truncation_side',
                UNKNOWN
            ),

            # Côté d'ajout des tokens de remplissage.
            'padding_side': getattr(
                tokenizer,
                'padding_side',
                UNKNOWN
            ),
        }

        # Construire et retourner le profil complet
        # de l'encodeur textuel BGE-M3.
        return _profile(
            backend,
            module,
            preprocessing,
            model.normalize
        )


# ------------------------------------------------------------
# 5.4. PROFIL D'ENCODAGE VISUEL : CLIP
# ------------------------------------------------------------

def image_encoding_profile():

    # Protéger l'accès concurrent au modèle.
    with _model_lock:

        # Récupérer le modèle CLIP déjà chargé.
        backend = image_model()

        # Récupérer le premier module du modèle.
        module = backend[0]

        # Récupérer le composant chargé
        # du prétraitement des images.
        processor = getattr(
            getattr(module, 'processor', None),
            'image_processor',
            None
        )

        # Rechercher la méthode permettant de convertir
        # la configuration du processeur en chaîne JSON.
        serialize = getattr(
            processor,
            'to_json_string',
            None
        )

        # Récupérer la configuration du processeur.
        # Si la sérialisation est indisponible,
        # utiliser la valeur UNKNOWN.
        configuration = (
            json.loads(serialize())
            if callable(serialize)
            else UNKNOWN
        )

        # Construire le dictionnaire décrivant
        # les paramètres de prétraitement des images.
        preprocessing = {

            # Méthode utilisée pour encoder les images.
            'input_stage': 'SentenceTransformer.encode',

            # Mode de couleur attendu :
            # Red, Green, Blue.
            # Cette déclaration ne convertit pas
            # directement les images en RGB.
            'color_mode': 'RGB',

            # Nom de la classe du processeur d'images.
            'image_processor_class':
                type(processor).__name__
                if processor is not None else UNKNOWN,

            # Configuration du prétraitement visuel :
            # dimensions, transformations, etc.,
            # selon le processeur chargé.
            'image_processor': configuration,
        }

        # Construire et retourner le profil complet de CLIP.
        # True indique que les embeddings sont normalisés.
        return _profile(
            backend,
            module,
            preprocessing,
            True
        )


# ------------------------------------------------------------
# 5.5. ENCODAGE DU TEXTE AVEC PROVENANCE
# ------------------------------------------------------------

def encode_text_with_provenance(values):

    # Protéger l'ensemble de l'opération.
    with _model_lock:

        # Récupérer le profil d'encodage de BGE-M3.
        profile = text_encoding_profile()

        # Générer les embeddings textuels et les associer
        # aux informations décrivant leur production.
        return EncodedBatch(
            encode_text(values),    # Vecteurs textuels
            profile.revision,       # Révision du modèle
            profile.preprocessing,  # Prétraitement
            profile.normalize       # Normalisation
        )


# ------------------------------------------------------------
# 5.6. ENCODAGE DES IMAGES AVEC PROVENANCE
# ------------------------------------------------------------

def encode_images_with_provenance(values):

    # Protéger l'ensemble de l'opération.
    with _model_lock:

        # Récupérer le profil d'encodage de CLIP.
        profile = image_encoding_profile()

        # Générer les embeddings et les associer
        # aux informations décrivant leur production.
        return EncodedBatch(
            encode_images_or_query(values),  # Vecteurs
            profile.revision,                # Révision
            profile.preprocessing,           # Prétraitement
            profile.normalize                # Normalisation
        )


# ============================================================
# 6. COMPATIBILITÉ AVEC L'ANCIENNE ARCHITECTURE
# ============================================================

# Cette fonction conserve le point d'entrée historique
# d'extraction documentaire de l'étape 2.5.3.
#
# Elle permet notamment de préserver la compatibilité
# avec les anciens appels et les simulations utilisées
# dans les tests (mocks).

def extract_for_index(pdf, filename):

    """Conserver le point d'entrée historique et ses cibles de mock."""

    # Importer la fonction historique de traitement des PDF.
    from rag_core import parse_pdf

    # Déléguer le traitement documentaire à la fonction
    # _extract_for_index du module document_processing.
    return _extract_for_index(
        pdf,                       # Document PDF
        filename,                  # Nom du document
        load_notebook_extraction,  # Chargeur d'export notebook
        parse_pdf,                 # Fonction de traitement PDF
        logger                     # Journalisation
    )
