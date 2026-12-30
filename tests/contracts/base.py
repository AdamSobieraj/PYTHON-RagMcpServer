"""Shared machinery for the port contract suites.

The contract methods live in a plain mixin (NOT a ``unittest.TestCase``
subclass, so the collector does not run the abstract base directly). Each
implementation supplies its own factory method, and the concrete test class
subclasses ``unittest.TestCase`` -- which provides the real assert methods
declared here as the ``_Asserts`` interface (mypy-checked mixin).
"""

from abc import ABC
from typing import Any


class _Asserts(ABC):
    """The subset of the unittest.TestCase assert API used by contract methods."""

    def assertTrue(self, expr: object, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertEqual(self, first: Any, second: Any, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertIsNone(self, obj: object, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertIsNotNone(self, obj: object, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertGreaterEqual(self, first: Any, second: Any, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertLessEqual(self, first: Any, second: Any, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertIn(self, member: Any, container: Any, msg: str | None = None) -> None:
        raise NotImplementedError

    def assertIsInstance(self, obj: object, cls: type | tuple[type, ...], msg: str | None = None) -> None:
        raise NotImplementedError
