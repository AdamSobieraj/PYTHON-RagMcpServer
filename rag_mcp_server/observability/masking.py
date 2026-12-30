"""PII masking for log output (pure logic, stdlib only).

CLAUDE.md: PII (national ID, tax numbers, IBAN, e-mail, phone) is masked
**before** anything reaches logs, analytics, or error trackers. This module
is dependency-free (no structlog import) so it can be unit-tested in
isolation; it is applied as a structlog processor in ``observability.logging``.
"""

from __future__ import annotations

import re

# Pattern order in ``mask_pii`` matters: IBAN and e-mail are masked before
# bare digit runs, so an 11-digit PESEL inside an e-mail local part or an
# IBAN body is not re-matched as a phone/PESEL number.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_PESEL_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")
_NIP_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s-]{7,12}\d(?!\d)")


def _mask_email(match: re.Match[str]) -> str:
    local, _, domain = match.group(0).partition("@")
    return f"{local[:1]}***@{domain}" if local else f"***@{domain}"


def _mask_iban(match: re.Match[str]) -> str:
    iban = match.group(0)
    if len(iban) <= 8:
        return f"{iban[:4]}****"
    return f"{iban[:4]}****{iban[-4:]}"


def _mask_short_number(match: re.Match[str]) -> str:
    """PESEL / NIP / phone: keep only the last two digits."""
    return f"****{match.group(0)[-2:]}"


def mask_pii(value: object) -> object:
    """Mask PII-like patterns in a string; non-string values pass through.

    Keeps a stable, log-friendly shape (constant masked prefix + a couple of
    trailing digits) so masked logs remain greppable without leaking values.
    """
    if not isinstance(value, str):
        return value
    text = _IBAN_RE.sub(_mask_iban, value)
    text = _EMAIL_RE.sub(_mask_email, text)
    text = _PESEL_RE.sub(_mask_short_number, text)
    text = _NIP_RE.sub(_mask_short_number, text)
    text = _PHONE_RE.sub(_mask_short_number, text)
    return text
