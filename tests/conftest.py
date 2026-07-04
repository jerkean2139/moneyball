"""
Shared pytest configuration for the Moneyball test suite.

Adds the repo root to sys.path so tests can `from strategy.kelly import ...`,
`import chat_math`, etc., without packaging the project. Moneyball modules use
flat top-level imports (`from config import ...`), so the repo root on
sys.path is all that's needed.

Unit-test specific fixtures live in tests/unit/conftest.py.
"""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
