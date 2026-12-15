"""Timeout for full regression suites launched by Streamlit."""

import os


def global_test_timeout():
    try:
        seconds = int(os.environ.get("MAINTIDOC_GLOBAL_TEST_TIMEOUT", "360"))
    except ValueError:
        return 360
    return seconds if seconds > 0 else 360
