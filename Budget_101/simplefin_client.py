"""Minimal SimpleFIN Bridge API client.

Pure HTTP logic only (no Streamlit/S3 imports) so it can be exercised without
a live network connection or app context. See https://www.simplefin.org/.
"""
import base64
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit

import requests

TIMEOUT_SECONDS = 30


def sanitize_csv_field(value):
    """Prefix leading =, +, -, @ with a quote to prevent CSV-formula injection
    when this data is later opened in Excel/Sheets."""
    if isinstance(value, str) and value[:1] in ('=', '+', '-', '@'):
        return "'" + value
    return value


class SimpleFINError(Exception):
    """Raised for any SimpleFIN setup/sync failure. Message is safe to display/log."""


def _redact(url: str) -> str:
    """Strip userinfo (embedded Basic Auth credentials) from a URL for safe error messages."""
    try:
        parts = urlsplit(url)
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "<redacted>"


def exchange_setup_token(setup_token: str) -> str:
    """Exchange a one-time SimpleFIN setup token for a permanent access URL.

    The access URL embeds Basic Auth credentials and must be treated as a
    long-lived secret (equivalent to a bank password) by the caller.
    """
    setup_token = (setup_token or "").strip()
    if not setup_token:
        raise SimpleFINError("Setup token is empty.")

    try:
        claim_url = base64.b64decode(setup_token).decode("utf-8")
    except Exception:
        raise SimpleFINError("Setup token is not valid (failed to decode).")

    if not claim_url.startswith("https://"):
        raise SimpleFINError("Setup token did not decode to a valid claim URL.")

    try:
        response = requests.post(claim_url, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as e:
        raise SimpleFINError(f"Could not reach SimpleFIN bridge to claim token: {e}") from None

    if not response.ok:
        raise SimpleFINError(
            f"SimpleFIN rejected the setup token (HTTP {response.status_code}) "
            f"at {_redact(claim_url)}."
        )

    access_url = response.text.strip()
    if not access_url.startswith("http"):
        raise SimpleFINError("SimpleFIN did not return a valid access URL.")

    return access_url


def fetch_accounts(access_url: str, start_date: datetime = None) -> dict:
    """Fetch accounts (with balances and transactions) from a SimpleFIN access URL.

    Returns the parsed JSON payload: {"accounts": [{id, name, org, balance,
    balance-date, transactions: [...]}, ...]}.
    """
    parts = urlsplit(access_url)
    if not parts.username or not parts.password:
        raise SimpleFINError("Stored SimpleFIN access URL is missing credentials.")

    base = urlunsplit((parts.scheme, parts.hostname + (f":{parts.port}" if parts.port else ""),
                        parts.path, "", ""))
    params = {}
    if start_date is not None:
        params["start-date"] = int(start_date.timestamp())

    try:
        response = requests.get(
            f"{base.rstrip('/')}/accounts",
            auth=(parts.username, parts.password),
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as e:
        raise SimpleFINError(f"Could not reach SimpleFIN bridge at {_redact(access_url)}: {e}") from None

    if not response.ok:
        raise SimpleFINError(
            f"SimpleFIN returned an error (HTTP {response.status_code}) from {_redact(access_url)}."
        )

    try:
        return response.json()
    except ValueError:
        raise SimpleFINError("SimpleFIN response was not valid JSON.")
