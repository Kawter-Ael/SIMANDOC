"""Ancien point d'entree de tests.test_mcp_http."""

from tests import test_mcp_http as _module


def __getattr__(name):
    return getattr(_module, name)


def load_tests(loader, suite, pattern):
    if pattern is None:
        return loader.loadTestsFromModule(_module)
    return suite
