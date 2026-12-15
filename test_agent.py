"""Ancien point d'entree de tests.test_agent."""

from tests import test_agent as _module


def __getattr__(name):
    return getattr(_module, name)


def load_tests(loader, suite, pattern):
    if pattern is None:
        return loader.loadTestsFromModule(_module)
    return suite
