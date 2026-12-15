"""Les chemins ne dépendent pas du nom ou du parent du checkout."""
from pathlib import Path
import sys

from core import mcp_client
from core.storage import config


def test_default_data_directory_is_inside_checkout(monkeypatch):
    monkeypatch.delenv('MAINTIDOC_DATA_DIR', raising=False)
    assert config.data_root() == config.APP_DIR / 'data' / 'step1'
    monkeypatch.setenv('MAINTIDOC_DATA_DIR', 'local-catalog')
    assert config.data_root() == config.APP_DIR / 'local-catalog'


def test_mcp_subprocess_uses_current_interpreter():
    assert mcp_client.LAB1_PYTHON == Path(sys.executable)
