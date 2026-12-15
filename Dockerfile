
FROM python:3.14-slim-bookworm

# 1. Configuration Python
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/maintidoc/app

# 2. Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 tesseract-ocr \
        tesseract-ocr-fra tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# 3. Installation des dépendances Python
COPY requirements-step1.txt requirements-docker.txt ./

RUN python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --no-deps \
        torch==2.14.1 torchvision==0.29.1 \
    && python -m pip install -r requirements-docker.txt \
    && python -m pip check

COPY requirements-mcp.txt ./

RUN python -m pip install -r requirements-mcp.txt \
    && python -m pip check

# 4. Création d'un utilisateur non-root
RUN groupadd --gid 10001 maintidoc \
    && useradd --uid 10001 \
               --gid 10001 \
               --create-home \
               --shell /usr/sbin/nologin \
               maintidoc

ENV HOME=/home/maintidoc

# 5. Copie du code source
COPY *.py ./
COPY core/*.py core/
COPY core/storage/*.py core/storage/
COPY core/retrieval/*.py core/retrieval/
COPY core/security/*.py core/security/
COPY core/governance/*.py core/governance/
COPY core/agents/*.py core/agents/
COPY ui/*.py ui/
COPY .streamlit/config.toml .streamlit/config.toml

# 6. Préparation des répertoires et permissions
RUN mkdir -p /srv/maintidoc/private/logs \
             /srv/maintidoc/data \
             /srv/maintidoc/huggingface \
             /run/maintidoc-mcp \
             /run/maintidoc-auth \
    && chown -R maintidoc:maintidoc \
             /srv/maintidoc \
             /run/maintidoc-mcp \
    && chmod 750 /srv/maintidoc/private \
                 /srv/maintidoc/private/logs \
                 /run/maintidoc-mcp

# 7. Exécution avec des privilèges limités
USER maintidoc

# 8. Port Streamlit
EXPOSE 8501

# 9. Démarrage de l'application
CMD ["python", "-m", "streamlit", "run", "app_storage.py"]
