# SIMANDOC — MaintiDoc SAN

Assistant documentaire de maintenance des réseaux de stockage SAN. Il vise à retrouver des éléments pertinents dans des manuels PDF et à aider un utilisateur autorisé à formuler un diagnostic, avec des preuves et des citations. L'application combine recherche documentaire multimodale, génération locale ou distante et opérations de maintenance. Les réponses doivent être vérifiées par un humain avant toute intervention.

## Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> UI[Streamlit / Telegram]
    UI --> S[Authentification, autorisation et guardrails]
    S --> G[Orchestration LangGraph]
    G --> R[Retrieval Agent]
    R --> Q[(Qdrant : texte et images)]
    R --> L[Recherche lexicale et tableaux]
    Q --> F[Fusion RRF et reranking]
    L --> F
    F --> A[Reasoning Agent : contexte et génération]
    A --> V[Validation Agent : preuves et citations]
    V -->|correction conditionnelle| G
    V -->|réponse ou abstention| UI
    A --> M[Ollama ou Groq configuré]
    UI --> C[MCP Client]
    C --> MCP[MCP Server : outils, ressources, prompts]
    MCP --> Q
    MCP --> DB[(SQLite : maintenance et sécurité)]
    S -. audit et gouvernance .-> DB
```

La sécurité et la gouvernance traversent les composants. Le registre d'outils internes peut être utilisé directement par les agents ; MCP est une interface complémentaire et non un passage obligatoire. Le parcours effectif dépend du mode et de la configuration.

## Indexation documentaire

```mermaid
flowchart LR
    PDF[PDF autorisé] --> X[PyMuPDF : texte, tableaux, images]
    X --> T[SentenceSplitter LlamaIndex]
    X --> I[Prétraitement des images]
    T --> B[BGE-M3 : embeddings texte]
    I --> C[CLIP : embeddings image]
    B --> Q[(Qdrant)]
    C --> Q
    X --> META[Métadonnées : document, page et provenance]
    META --> Q
```

Le `SentenceSplitter` utilise `chunk_size=1024` et `chunk_overlap=200` dans le code. Les modèles configurés sont `BAAI/bge-m3` et `sentence-transformers/clip-ViT-B-32`. L'indexation et le téléchargement des modèles peuvent être coûteux : ne les lancez qu'avec des documents autorisés et des ressources suffisantes.

## Pipeline RAG agentique

```mermaid
flowchart LR
    Q[Question] --> S[Sécurité et intention]
    S --> R[Recherche texte, image, lexicale et tableaux]
    R --> F[Fusion RRF et reranking]
    F --> C[Contexte et preuves]
    C --> G[Génération LLM]
    G --> V[Validation des citations]
    V -->|correction| G
    V -->|validation ou abstention| A[Réponse]
```

Une question passe par les contrôles de sécurité et l'analyse de son intention, puis par des recherches textuelle, visuelle et lexicale, avec recherche dans les tableaux selon le cas. Les classements sont fusionnés par Reciprocal Rank Fusion (RRF), puis un reranker peut classer les candidats. Le contexte est construit à partir des preuves retenues avant génération et validation des citations. Le code applique notamment `k=20` dans la fusion hybride ; le reranker par défaut est `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.

Le Retrieval Agent recherche les preuves, le Reasoning Agent construit le contexte et génère une réponse, et le Validation Agent vérifie le résultat. LangChain fournit notamment des interfaces d'outils et LangGraph orchestre les états, transitions conditionnelles et corrections. Lorsque les preuves ou la validation sont insuffisantes, le système peut s'abstenir. Ces protections ne garantissent pas l'absence d'erreur.

## MCP et maintenance

```mermaid
flowchart LR
    H[MCP Host] --> C[MCP Client]
    C -->|JSON-RPC 2.0 : STDIO ou Streamable HTTP| S[MCP Server]
    S --> T[Tools : RAG, historique et tickets]
    S --> R[Resources et Prompts]
    T --> D[(Qdrant et SQLite)]
    P[Validation humaine et permissions] -.-> T
```

Le protocole MCP utilise JSON-RPC 2.0 : un host héberge un client qui appelle un serveur exposant des **tools**, **resources** et **prompts**. Le serveur fournit des outils documentaires et peut exposer le RAG comme outil, ainsi que des opérations de maintenance, dont l'historique des équipements et les tickets. Selon le mode, le transport utilise STDIO ou Streamable HTTP ; dans Compose, Streamable HTTP passe par un Unix Domain Socket partagé entre conteneurs. Les données de maintenance et de sécurité sont conservées localement, notamment dans SQLite. Les opérations sensibles restent soumises aux permissions et à la validation humaine.

## Sécurité et gouvernance

Le code comprend une authentification avec hachage Argon2id, des rôles et contrôles d'accès aux documents, des validations d'entrées, des guardrails contre les prompt injections, des journaux d'audit et des contrôles de citations. Des délais de session et des empreintes SHA-256 sont utilisés dans certains mécanismes ; ils ne constituent pas une garantie générale sur tous les flux. Les secrets doivent rester dans l'environnement ou dans des fichiers privés, jamais dans Git. Vérifiez les droits d'accès, la configuration et les journaux avant un déploiement réel.

Telegram utilise un code d'association aléatoire à usage unique : son empreinte SHA-256 est stockée, sa durée est de cinq minutes et les tentatives sont limitées. La session d'association est limitée dans le temps. Configurez le jeton et les autorisations localement ; ne les partagez pas.

## Fine-tuning

```mermaid
flowchart LR
    C[Corpus SAN] --> E[Extraction et JSONL]
    E --> S[Train / validation / test]
    S --> T[Tokenisation et SFT QLoRA]
    T --> A[Adaptateurs Safetensors]
    A --> F[Fusion et quantification GGUF]
    F --> O[Ollama]
    O --> R[RAG]
```

Le flux envisagé est : corpus SAN → extraction → dataset JSONL → séparation train/validation/test → tokenisation → SFT/QLoRA → adaptateurs Safetensors → fusion → quantification GGUF → Ollama → intégration RAG. Le fine-tuning sur des exemples textuels ne démontre pas à lui seul un entraînement multimodal, même lorsque le modèle de base possède des capacités visuelles.

Les notebooks d'entraînement ne sont pas présents dans les fichiers inspectés. Le modèle exact, les tailles des jeux, les hyperparamètres, l'export et les résultats expérimentaux ne peuvent donc pas être confirmés ici. Les fichiers GGUF locaux sont exclus de Git ; leur présence ne prouve pas le processus utilisé. Ne relancez pas l'entraînement pour reproduire ce dépôt sans retrouver les sources et les autorisations nécessaires.

## Organisation

- `core/` : traitement documentaire, retrieval, agents, MCP, sécurité et stockage.
- `ui/` et `app_storage.py` : interface Streamlit.
- `scripts/` : outils d'administration et diagnostics.
- `tests/` et `test_*.py` : tests automatisés et diagnostics.
- `fine_tuning/` : scripts de préparation ; corpus et jeux de données locaux exclus de Git.
- `docker-compose.yml`, `Dockerfile`, `requirements*.txt` : déploiement et dépendances.

## Installation et lancement local

Le projet utilise Python, Ollama, Qdrant, des modèles d'embeddings et, pour l'OCR, Tesseract. Les versions directes importantes sont alignées sur Docker, mais les dépendances transitives ne sont pas verrouillées. Vérifiez leur compatibilité sur la plateforme cible. Après publication de la branche, depuis PowerShell :

```powershell
git clone --branch feature/github-publication https://github.com/Kawter-Ael/SIMANDOC.git
Set-Location SIMANDOC
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m scripts.create_user
python demo/creer_demo.py
ollama pull qwen3-vl:4b-instruct
$env:MAINTIDOC_OLLAMA_MODEL = 'qwen3-vl:4b-instruct'
python -m streamlit run app_storage.py
```

L'interface est normalement accessible sur `http://localhost:8501`. Installez et démarrez Ollama avant la commande `ollama pull` ; le téléchargement du modèle nécessite plusieurs gigaoctets. `.env` est lu par Docker Compose ; pour le lancement Python local, définissez les variables nécessaires dans l'environnement du terminal. Le modèle fine-tuné `maintidoc-san:v1` n'est pas inclus dans le dépôt : l'exemple utilise le modèle de base. Exemple : importer le PDF fictif `demo/demo-san.pdf` dans **Documents**, l'indexer explicitement, puis poser une question dans **Assistant IA** et contrôler les pages citées. L'import et l'indexation téléchargent les modèles d'embeddings si nécessaire.

Pour Docker Desktop, créez d'abord le compte avec les commandes ci-dessus, puis créez un jeton personnel :

```powershell
python -m scripts.create_mcp_token
```

Indiquez le chemin privé affiché par le script dans `MAINTIDOC_MCP_TOKEN_FILE_HOST` dans `.env`. Le jeton expire après 24 heures. Préparez ensuite le répertoire de données et démarrez :

```powershell
New-Item -ItemType Directory -Force data/step1-docker, maintidoc_san_extraction
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Compose expose Streamlit sur `127.0.0.1:8501` et Qdrant sur `127.0.0.1:6333` par défaut. Il utilise Ollama sur `host.docker.internal:11434` par défaut. Le port HTTP MCP autonome par défaut est 8765 ; Compose utilise un socket Unix. Une base utilisateurs et un jeton MCP préexistants sont nécessaires. Les modèles d'embeddings sont téléchargés à la demande par Streamlit dans le volume partagé ; le serveur MCP fonctionne hors ligne et nécessite ces mêmes modèles en cache. La première utilisation requiert donc un accès réseau et de l'espace disque. Sur Linux, configurez `OLLAMA_HOST` pour joindre le service Ollama de votre machine et vérifiez les droits d'écriture des dossiers montés par l'utilisateur du conteneur. Les jeux d'évaluation privés ne sont pas inclus dans l'image : le dossier local `artifacts/agent/evaluation`, ou celui défini par `MAINTIDOC_EVALUATION_HOST_DIR`, est monté en lecture seule pour les références autorisées.

Variables principales : `OLLAMA_HOST`, `MAINTIDOC_OLLAMA_MODEL`, `MAINTIDOC_OLLAMA_VLM`, `MAINTIDOC_MODEL_BACKEND`, `GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_ID`, `MAINTIDOC_MCP_TOKEN_FILE_HOST`, `MAINTIDOC_USERS_DB_HOST`, `MAINTIDOC_DOC_HOST_DIR`, `STREAMLIT_PORT` et `QDRANT_PUBLISHED_PORT`. Voir `.env.example` et `docker-compose.yml` pour les valeurs et options. Groq et LangSmith sont optionnels et impliquent un service externe : examinez les données susceptibles de quitter l'environnement local.

## Évaluation et observabilité

Le module d'évaluation calcule notamment Recall@5, nDCG@5 et MRR@10 ; l'interface permet également d'examiner les citations, la latence et des comparaisons de modèles. MLflow sert au suivi d'expériences ; LangSmith au traçage optionnel des chaînes et agents ; le monitoring suit l'état et les performances ; les journaux d'audit enregistrent les événements de sécurité. Aucun score expérimental n'est affirmé ici : les jeux et résultats doivent être vérifiés, contextualisés et autorisés avant leur publication. Une comparaison avant/après fine-tuning exige des questions et conditions identiques.

## Tests et limites

```powershell
python -m pip install pytest
python -m pytest -q -p no:cacheprovider
```

Certains tests ou parcours nécessitent des dépendances, des services et des modèles locaux. Plusieurs tests reposent aussi sur des PDF et exports documentaires locaux exclus de Git : ils ne sont donc pas reproductibles depuis un clone sans ces fichiers autorisés. `pytest.ini` exclut le script interactif `test_authentication.py`. Les sorties générées, documents, données et résultats d'évaluation ne sont pas tous publiables ; les exclusions Git sont une précaution, pas une validation de leur contenu. Le dépôt ne contient pas encore de licence. Avant toute publication, contrôler les droits sur les documents, les secrets et le contenu effectivement ajouté, et valider les dépendances ainsi que le déploiement de bout en bout.

Le workflow GitHub Actions exécute un sous-ensemble de tests de recherche, sécurité, validation et portabilité qui ne nécessite pas le corpus privé ; il ne remplace pas la suite complète avec ses fixtures locales.
