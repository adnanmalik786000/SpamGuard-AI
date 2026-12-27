"""Shared text preprocessing utilities for training and inference."""

from __future__ import annotations

import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\-\s]{6,}\d)\b")
MONEY_RE = re.compile(r"([$£€]\s?\d[\d,]*(?:\.\d+)?|\bRs\.?\s?\d[\d,]*)", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize raw SMS/email text while preserving high-signal spam tokens."""
    if not text:
        return ""
    value = text.lower()
    value = URL_RE.sub(" urltoken ", value)
    value = MONEY_RE.sub(" moneytoken ", value)
    value = PHONE_RE.sub(" phonetoken ", value)
    value = NON_ALNUM_RE.sub(" ", value)
    value = MULTISPACE_RE.sub(" ", value).strip()
    return value


def extract_risk_signals(raw_text: str) -> list[str]:
    """Return human-readable structural risk flags detected in raw text."""
    signals: list[str] = []
    lower = raw_text.lower()
    if URL_RE.search(raw_text):
        signals.append("Contains external link / URL")
    if MONEY_RE.search(raw_text):
        signals.append("Mentions monetary amount or prize")
    if PHONE_RE.search(raw_text):
        signals.append("Includes phone number / callback prompt")
    if any(w in lower for w in ("urgent", "immediately", "suspended", "blocked", "expire", "final notice")):
        signals.append("Urgency or threat language")
    if any(w in lower for w in ("otp", "pin", "cnic", "password", "kyc", "verify your", "bank details")):
        signals.append("Requests sensitive account/KYC details")
    if any(w in lower for w in ("free", "winner", "won", "claim", "lottery", "gift card", "bonus", "reward")):
        signals.append("Prize / reward lure phrasing")
    caps_ratio = sum(1 for c in raw_text if c.isupper()) / max(len(raw_text), 1)
    if len(raw_text) >= 12 and caps_ratio > 0.35:
        signals.append("Excessive UPPERCASE emphasis")
    return signals
