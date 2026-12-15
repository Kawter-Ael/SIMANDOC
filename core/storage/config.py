"""
Paths are anchored to the workspace, never to the current directory.
"""

# ============================================================
# PROJET : MaintiDoc_SAN
# FICHIER : storage_config.py
#
# OBJECTIF :
# Configurer les chemins du projet, les modèles d'embedding,
# les paramètres d'indexation et l'emplacement de Qdrant.
#
# IMPORTANT :
# Ce fichier ne crée pas de vecteurs.
# Il ne stocke pas directement les données dans Qdrant.
# ============================================================


# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

# Path permet de manipuler les chemins des fichiers
# et des dossiers.
from pathlib import Path

# os permet d'accéder aux variables d'environnement
# du système d'exploitation.
import os

# version permet de récupérer la version installée
# d'une bibliothèque Python.
#
# PackageNotFoundError permet de gérer le cas où
# une bibliothèque n'est pas installée.
from importlib.metadata import version, PackageNotFoundError


# ============================================================
# 2. DÉFINITION DES CHEMINS DU PROJET
# ============================================================

# __file__ représente le chemin du fichier actuel.
#
# Path(__file__) transforme ce chemin en objet Path.
#
# resolve() permet d'obtenir le chemin absolu.
#
# parents[2] remonte de trois niveaux :
# parents[0] : premier dossier parent.
# parents[1] : deuxième dossier parent.
# parents[2] : troisième dossier parent.
#
# PROJECT_ROOT sert de racine de référence
# pour certains chemins de notre projet.

APP_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = APP_DIR


# APP_DIR conserve la racine de l'application, deux dossiers au-dessus du paquet.

def _app_path(variable, default):
    path = Path(os.environ.get(variable) or default)
    return (APP_DIR / path).resolve()


DEFAULT_PDF = _app_path(
    'MAINTIDOC_SOURCE_PDF', 'docs/DOC/Manuel_Maintenance_SAN_Projet_Integrateur.pdf')
NOTEBOOK_EXPORT_DIR = Path(os.environ.get(
    'MAINTIDOC_EXPORT_DIR', APP_DIR / 'maintidoc_san_extraction'))


def qdrant_server_url():
    host = os.getenv('MAINTIDOC_QDRANT_HOST')
    return f"http://{host}:{int(os.getenv('MAINTIDOC_QDRANT_PORT', '6333'))}" if host else None


def ollama_host():
    return os.getenv('OLLAMA_HOST', 'http://127.0.0.1:11434')


def ollama_model():
    return os.getenv('MAINTIDOC_OLLAMA_MODEL', 'maintidoc-san:v1')


def ollama_timeout():
    return float(os.getenv('MAINTIDOC_OLLAMA_TIMEOUT', '600'))


def ollama_vision_model():
    return os.getenv('MAINTIDOC_OLLAMA_VLM', '').strip()


# ============================================================
# 3. CONFIGURATION DES MODÈLES
# ============================================================

# SCHEMA_VERSION représente la version
# de notre structure d'indexation.
#
# Cette valeur pourra être utilisée pour détecter
# une modification du schéma d'indexation.
#
# Ce n'est pas la version de Python ni de Qdrant.

SCHEMA_VERSION = 1


# TEXT_MODEL représente le modèle d'embedding textuel.
#
# BGE-M3 transforme les textes en vecteurs numériques.
#
# Dans MaintiDoc_SAN, il sert notamment à représenter
# les passages textuels des documents PDF.
#
# Cette instruction enregistre uniquement le nom du modèle.
# Elle ne charge pas BGE-M3.

TEXT_MODEL = 'BAAI/bge-m3'


# IMAGE_MODEL représente le modèle multimodal CLIP.
#
# CLIP peut transformer les images en vecteurs.
# Il peut également représenter du texte
# dans le même espace vectoriel.
#
# Cela permet notamment de rechercher
# des images à partir de questions textuelles.
#
# Cette ligne ne charge pas CLIP.

IMAGE_MODEL = 'sentence-transformers/clip-ViT-B-32'


# ============================================================
# 4. CONFIGURATION DE L'INDEXATION
# ============================================================

# Commentaire original :
# Increment when extraction/chunking/normalisation changes.

# INDEX_CONFIG est un dictionnaire Python.
#
# Il regroupe les paramètres qui décrivent
# la méthode d'indexation de notre projet.
#
# Son intérêt est de conserver une description
# de la configuration utilisée pour produire les vecteurs.
#
# Si nous changeons le modèle, la normalisation,
# l'extraction ou le chunking, une reconstruction
# de l'index peut devenir nécessaire.
#
# ATTENTION :
# Ce dictionnaire ne réalise pas directement
# l'indexation ou la vérification de compatibilité.

INDEX_CONFIG = {

    # Version de la structure d'indexation.
    'schema_version': SCHEMA_VERSION,

    # Modèle utilisé pour les embeddings textuels.
    'text_model': TEXT_MODEL,

    # Modèle utilisé pour les embeddings visuels.
    'image_model': IMAGE_MODEL,

    # Indique que la configuration prévoit
    # la normalisation des vecteurs textuels.
    #
    # True signifie que l'option est activée.
    #
    # Cette ligne ne normalise pas elle-même les vecteurs.
    'text_normalize': True,

    # Indique que la configuration prévoit
    # la normalisation des vecteurs visuels.
    'image_normalize': True,

    # Identifiant de la méthode d'extraction.
    #
    # pymupdf :
    # Bibliothèque utilisée pour analyser les PDF.
    #
    # pages :
    # Traitement des pages.
    #
    # tables :
    # Extraction des tableaux.
    #
    # images :
    # Extraction des images.
    #
    # v1 :
    # Première version de cette configuration.
    'extraction': 'pymupdf-pages-tables-images-v1',

    # Identifiant de la méthode de chunking.
    #
    # Chunking signifie découpage du texte
    # en plusieurs morceaux appelés chunks.
    #
    # llamaindex-sentence :
    # Méthode basée sur LlamaIndex.
    #
    # 1024 :
    # Taille indiquée pour les morceaux.
    #
    # overlap-200 :
    # Chevauchement indiqué entre les morceaux.
    #
    # Ces paramètres devront être confirmés
    # dans le code qui réalise effectivement le découpage.
    #
    # Cette ligne décrit la méthode :
    # elle ne découpe pas directement le texte.
    'chunking': 'llamaindex-sentence-1024-overlap-200-v1',
}


# ============================================================
# 5. RÉCUPÉRATION DES VERSIONS DES BIBLIOTHÈQUES
# ============================================================

# Commentaire original :
# Versions affecting extraction/embedding are part of compatibility detection.

# OBJECTIF :
# Récupérer les versions des bibliothèques utilisées
# pour l'extraction et la création des embeddings.
#
# Pourquoi ?
#
# Une mise à jour de bibliothèque peut parfois
# modifier le fonctionnement d'une technique.
#
# Nous conservons donc les versions dans INDEX_CONFIG.
#
# Elles pourront ensuite être comparées
# avec les versions utilisées pour un ancien index.


# La boucle for parcourt les bibliothèques suivantes :
#
# pymupdf :
# Extraction des documents PDF.
#
# llama-index-core :
# Composants principaux de LlamaIndex.
#
# llama-index-embeddings-huggingface :
# Intégration des modèles d'embedding Hugging Face.
#
# sentence-transformers :
# Bibliothèque de modèles d'embedding.
#
# transformers :
# Bibliothèque de modèles Transformer.

for _package in ('pymupdf', 'llama-index-core', 'llama-index-embeddings-huggingface',
                 'sentence-transformers', 'transformers'):

    # try permet d'essayer de récupérer la version
    # de la bibliothèque courante.
    try:

        # version(_package) récupère la version installée.
        #
        # INDEX_CONFIG[_package] enregistre cette version
        # dans le dictionnaire INDEX_CONFIG.
        #
        # Exemple fictif :
        # INDEX_CONFIG['pymupdf'] = '1.2.3'

        INDEX_CONFIG[_package] = version(_package)

    # Si la bibliothèque n'est pas installée,
    # Python déclenche PackageNotFoundError.
    except PackageNotFoundError:

        # Au lieu d'arrêter le programme,
        # nous enregistrons simplement 'absent'.
        INDEX_CONFIG[_package] = 'absent'


# ============================================================
# 6. FONCTION DATA_ROOT
# ============================================================

# OBJECTIF :
# Déterminer l'emplacement des données de MaintiDoc_SAN.
#
# La fonction peut utiliser :
# 1. Un chemin défini par une variable d'environnement.
# 2. Un chemin par défaut.
#
# IMPORTANT :
# Elle ne crée pas le dossier.
# Elle retourne uniquement son chemin.


def data_root():

    # os.environ.get() permet de récupérer
    # une variable d'environnement.
    #
    # MAINTIDOC_DATA_DIR est le nom
    # de la variable recherchée.
    #
    # Si cette variable existe,
    # sa valeur est utilisée.
    #
    # Sinon, Python utilise le chemin par défaut :
    #
    # data/step1, relatif à la racine de l'application
    #
    # Path() transforme ce chemin en objet Path.

    path = Path(os.environ.get('MAINTIDOC_DATA_DIR', 'data/step1'))

    # path.is_absolute() vérifie
    # si le chemin est absolu.
    #
    # Exemple de chemin absolu :
    # C:\Projet\data
    #
    # Exemple de chemin relatif :
    # data/step1
    #
    # Si le chemin est relatif :
    # PROJECT_ROOT / path permet de le construire
    # à partir de la racine de référence.
    #
    # Sinon, le chemin absolu est conservé.
    #
    # resolve() permet d'obtenir un chemin absolu
    # normalisé.

    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


# ============================================================
# 7. FONCTION QDRANT_PATH
# ============================================================

# OBJECTIF :
# Déterminer l'emplacement du stockage local Qdrant.
#
# root :
# Dossier de référence fourni à la fonction.
#
# Exemple :
# Si root correspond au dossier data/step1,
# Qdrant pourra être placé dans data/step1/qdrant.
#
# IMPORTANT :
# Cette fonction ne crée pas la base Qdrant.
# Elle ne stocke aucun vecteur.
# Elle détermine seulement le chemin.


def qdrant_path(root):

    # MAINTIDOC_QDRANT_PATH :
    # Variable d'environnement permettant
    # de personnaliser l'emplacement de Qdrant.
    #
    # os.environ.get() cherche cette variable.
    #
    # Si elle existe, le programme utilise sa valeur.
    #
    # Sinon, il utilise le chemin par défaut :
    #
    # root / 'qdrant'
    #
    # str() transforme le chemin en chaîne.
    # Path() le transforme ensuite en objet Path.

    path = Path(os.environ.get('MAINTIDOC_QDRANT_PATH', str(root / 'qdrant')))

    # Si le chemin est relatif,
    # il est construit depuis PROJECT_ROOT.
    #
    # S'il est déjà absolu,
    # il est directement normalisé avec resolve().
    #
    # Le résultat est le chemin absolu
    # prévu pour le stockage local Qdrant.

    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


# ============================================================
# FIN DU FICHIER storage_config.py
# ============================================================

# RÉSUMÉ :
#
# PROJECT_ROOT :
#     Racine de référence du projet.
#
# APP_DIR :
#     Dossier contenant storage_config.py.
#
# SCHEMA_VERSION :
#     Version du schéma d'indexation.
#
# TEXT_MODEL :
#     Identifiant du modèle BGE-M3.
#
# IMAGE_MODEL :
#     Identifiant du modèle CLIP.
#
# INDEX_CONFIG :
#     Paramètres et versions liés à l'indexation.
#
# data_root() :
#     Détermine l'emplacement des données.
#
# qdrant_path() :
#     Détermine l'emplacement de Qdrant.
#
# IMPORTANT :
# Ce fichier prépare la configuration.
# Il ne réalise ni l'extraction PDF,
# ni les embeddings, ni le stockage vectoriel.
#
# ============================================================
