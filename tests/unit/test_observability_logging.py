"""Unit tests: observability.logging (structlog bridge, levels, PII masking).

``configure_logging`` mutates process-global state (structlog config + the
stdlib root logger), so every test installs a handler bound to its own
``io.StringIO`` sink and the base class restores the root logger afterwards.
"""

import io
import json
import logging
import unittest

import structlog

from rag_mcp_server.observability.logging import _HANDLER_NAME, configure_logging

EMAIL = "jan.kowalski@example.com"
MASKED_EMAIL = "j***@example.com"


class LoggingTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.stream = io.StringIO()
        root = logging.getLogger()
        self._orig_handlers = list(root.handlers)
        self._orig_level = root.level

    def tearDown(self) -> None:
        root = logging.getLogger()
        root.handlers = self._orig_handlers
        root.setLevel(self._orig_level)


class ConfigureLoggingTests(LoggingTestCase):
    def test_json_lines_carry_event_level_and_utc_timestamp(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        structlog.get_logger().info("test event", key="value")

        record = json.loads(self.stream.getvalue().strip())
        self.assertEqual(record["event"], "test event")
        self.assertEqual(record["level"], "info")
        self.assertEqual(record["key"], "value")
        self.assertTrue(record["timestamp"].endswith("Z"))

    def test_console_mode_is_not_json(self) -> None:
        configure_logging(level="info", json_output=False, stream=self.stream)
        structlog.get_logger().info("hello console")

        out = self.stream.getvalue()
        self.assertIn("hello console", out)
        self.assertNotIn('"event"', out)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(out.strip())

    def test_unknown_level_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            configure_logging(level="verbose", stream=self.stream)

    def test_level_is_case_insensitive_and_debug_becomes_visible(self) -> None:
        configure_logging(level="DEBUG", json_output=True, stream=self.stream)
        structlog.get_logger().debug("debug line")
        self.assertIn("debug line", self.stream.getvalue())

    def test_info_level_filters_debug_records(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        structlog.get_logger().debug("hidden debug")
        self.assertNotIn("hidden debug", self.stream.getvalue())

    def test_reconfiguring_does_not_duplicate_the_handler(self) -> None:
        for _ in range(3):
            configure_logging(level="info", json_output=True, stream=self.stream)

        tagged = [h for h in logging.getLogger().handlers if getattr(h, "name", None) == _HANDLER_NAME]
        self.assertEqual(len(tagged), 1)

        structlog.get_logger().info("once")
        lines = [line for line in self.stream.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)

    def test_noisy_third_party_loggers_are_pinned_to_warning(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        for name in ("boto3", "httpx", "qdrant_client", "urllib3"):
            self.assertEqual(logging.getLogger(name).level, logging.WARNING)


class PiiMaskingInLogsTests(LoggingTestCase):
    def test_native_record_masks_event_and_string_values(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        structlog.get_logger().info("Zapytanie", email=EMAIL, query=f"mail: {EMAIL}")

        out = self.stream.getvalue()
        self.assertNotIn(EMAIL, out)
        self.assertIn(MASKED_EMAIL, out)

    def test_native_record_masks_string_tuple_values(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        structlog.get_logger().info("Zapytanie", kontakt=(EMAIL, "operator"))

        out = self.stream.getvalue()
        self.assertNotIn(EMAIL, out)
        self.assertIn(MASKED_EMAIL, out)
        self.assertIn("operator", out)  # non-PII tuple items survive

    def test_foreign_stdlib_record_with_percent_args_is_masked(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        logging.getLogger("some.third.party").info("Kontakt: %s", EMAIL)

        out = self.stream.getvalue()
        self.assertNotIn(EMAIL, out)
        self.assertIn(MASKED_EMAIL, out)

    def test_exception_traceback_is_masked(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        try:
            raise ValueError(f"Klient: {EMAIL}")
        except ValueError:
            structlog.get_logger().exception("Wyjątek w logach")

        out = self.stream.getvalue()
        self.assertIn("ValueError", out)
        self.assertNotIn(EMAIL, out)
        self.assertIn(MASKED_EMAIL, out)

    def test_correlation_id_from_contextvars_reaches_the_line(self) -> None:
        configure_logging(level="info", json_output=True, stream=self.stream)
        structlog.contextvars.bind_contextvars(correlation_id="abc123")
        try:
            structlog.get_logger().info("z korelacją")
        finally:
            structlog.contextvars.clear_contextvars()

        record = json.loads(self.stream.getvalue().strip())
        self.assertEqual(record["correlation_id"], "abc123")


if __name__ == "__main__":
    unittest.main()
