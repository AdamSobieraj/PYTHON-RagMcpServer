"""Unit tests: shared.url_guard (SSRF scheme allow-list, pure logic)."""

import unittest

from rag_mcp_server.domain.errors import ValidationError
from rag_mcp_server.shared.url_guard import ALLOWED_SCHEMES, validate_outbound_url


class ValidateOutboundUrlTests(unittest.TestCase):
    def test_http_and_https_allowed(self) -> None:
        self.assertEqual(
            validate_outbound_url("http://127.0.0.1:8080/v1/embeddings"), "http://127.0.0.1:8080/v1/embeddings"
        )
        self.assertEqual(
            validate_outbound_url("https://embeddings.example.com/v1"),
            "https://embeddings.example.com/v1",
        )

    def test_scheme_check_is_case_insensitive(self) -> None:
        self.assertEqual(validate_outbound_url("HTTPS://Example.com/v1"), "HTTPS://Example.com/v1")

    def test_whitespace_is_stripped(self) -> None:
        self.assertEqual(validate_outbound_url("  http://127.0.0.1:8080  "), "http://127.0.0.1:8080")

    def test_disallowed_schemes_rejected(self) -> None:
        for url in ("file:///etc/passwd", "ftp://files.example.com/x", "gopher://host/1"):
            with self.subTest(url=url):
                with self.assertRaises(ValidationError):
                    validate_outbound_url(url)

    def test_empty_url_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_outbound_url("   ")

    def test_missing_host_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_outbound_url("http://")

    def test_allowed_schemes_are_only_http_and_https(self) -> None:
        self.assertEqual(ALLOWED_SCHEMES, ("http", "https"))


if __name__ == "__main__":
    unittest.main()
