"""Unit tests: domain.errors (hierarchy + message attribute)."""

import unittest

from rag_mcp_server.domain.errors import (
    ConflictError,
    DomainError,
    NotFoundError,
    TransientError,
    UnauthorizedError,
    ValidationError,
)

ALL_DOMAIN_ERRORS = (
    DomainError,
    NotFoundError,
    UnauthorizedError,
    ConflictError,
    ValidationError,
    TransientError,
)


class DomainErrorHierarchyTests(unittest.TestCase):
    def test_all_domain_errors_subclass_domain_error_and_exception(self) -> None:
        for error_cls in ALL_DOMAIN_ERRORS:
            with self.subTest(error_cls=error_cls):
                self.assertTrue(issubclass(error_cls, DomainError))
                self.assertTrue(issubclass(error_cls, Exception))

    def test_message_attribute_and_str(self) -> None:
        for error_cls in ALL_DOMAIN_ERRORS:
            with self.subTest(error_cls=error_cls):
                exc = error_cls("some detail")
                self.assertEqual(exc.message, "some detail")
                self.assertEqual(str(exc), "some detail")

    def test_domain_errors_are_not_value_errors(self) -> None:
        # Regression guard: domain validation errors must not masquerade as
        # built-in ValueErrors (callers catch the domain type explicitly).
        for error_cls in ALL_DOMAIN_ERRORS:
            with self.subTest(error_cls=error_cls):
                self.assertFalse(issubclass(error_cls, ValueError))

    def test_transient_error_is_catchable_as_domain_error(self) -> None:
        with self.assertRaises(DomainError):
            raise TransientError("timeout")

    def test_isinstance_narrowing_works(self) -> None:
        exc: DomainError = NotFoundError("gone")
        self.assertIsInstance(exc, DomainError)
        self.assertNotIsInstance(exc, TransientError)
        self.assertIsInstance(TransientError("t"), DomainError)


if __name__ == "__main__":
    unittest.main()
