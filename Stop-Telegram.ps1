param([string]$Container = 'maintidoc-san-streamlit-1')
& docker exec $Container python -m core.agents.telegram_bot --stop
