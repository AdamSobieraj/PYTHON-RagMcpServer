"""Unit tests: observability.masking (PII masking, pure logic)."""

import unittest

from rag_mcp_server.observability.masking import mask_pii

EMAIL = "jan.kowalski@example.com"
IBAN = "PL61109010145780105218438052"
PESEL = "12345678901"
NIP = "5213007264"


class MaskPiiTests(unittest.TestCase):
    def test_email_is_masked_with_first_local_char(self) -> None:
        self.assertEqual(mask_pii(f"Kontakt: {EMAIL}"), "Kontakt: j***@example.com")

    def test_email_preserves_domain_case(self) -> None:
        self.assertEqual(mask_pii("abc@Example.COM"), "a***@Example.COM")

    def test_email_with_pesel_like_local_part_is_not_double_masked(self) -> None:
        # The 11-digit local part must be eaten by the e-mail pattern first,
        # not re-matched as a PESEL number afterwards.
        self.assertEqual(mask_pii(f"mail {PESEL}@dom.pl"), "mail 1***@dom.pl")

    def test_iban_keeps_prefix_and_suffix(self) -> None:
        self.assertEqual(mask_pii(f"IBAN {IBAN} koniec"), "IBAN PL61****8052 koniec")

    def test_pesel_keeps_last_two_digits(self) -> None:
        self.assertEqual(mask_pii(f"PESEL: {PESEL}"), "PESEL: ****01")

    def test_nip_keeps_last_two_digits(self) -> None:
        self.assertEqual(mask_pii(f"NIP {NIP}"), "NIP ****64")

    def test_phone_with_country_code_and_spaces(self) -> None:
        self.assertEqual(mask_pii("tel: +48 123 456 789"), "tel: ****89")

    def test_phone_with_dashes(self) -> None:
        self.assertEqual(mask_pii("+48-123-456-789"), "****89")

    def test_multiple_patterns_in_one_string(self) -> None:
        text = f"{EMAIL} i +48 123 456 789 oraz {IBAN}"
        self.assertEqual(mask_pii(text), "j***@example.com i ****89 oraz PL61****8052")

    def test_clean_text_is_unchanged(self) -> None:
        self.assertEqual(mask_pii("Hello world, 2026!"), "Hello world, 2026!")

    def test_non_string_values_pass_through(self) -> None:
        self.assertEqual(mask_pii(42), 42)
        self.assertIsNone(mask_pii(None))
        self.assertEqual(mask_pii(3.14), 3.14)
        items = [1, 2]
        self.assertIs(mask_pii(items), items)


if __name__ == "__main__":
    unittest.main()
