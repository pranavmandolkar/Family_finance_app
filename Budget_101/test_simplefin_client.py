"""Lightweight assert-based self-checks for pure-logic SimpleFIN pieces (no network calls).
Run with: python test_simplefin_client.py
"""
import base64
import os

from cryptography.fernet import Fernet

from simplefin_client import exchange_setup_token, sanitize_csv_field, SimpleFINError, _redact, match_reconnected_accounts, stale_account_ids


def test_redact_strips_credentials():
    assert _redact("https://user:pass@bridge.simplefin.org/simplefin") == \
        "https://bridge.simplefin.org/simplefin"


def test_exchange_setup_token_rejects_garbage():
    for bad_token in ("", "not-base64-!!!", base64.b64encode(b"not-a-url").decode()):
        try:
            exchange_setup_token(bad_token)
            assert False, f"expected SimpleFINError for {bad_token!r}"
        except SimpleFINError:
            pass


def test_sanitize_csv_field():
    assert sanitize_csv_field("=cmd|'/c calc'!A1") == "'=cmd|'/c calc'!A1"
    assert sanitize_csv_field("+1+1") == "'+1+1"
    assert sanitize_csv_field("Normal description") == "Normal description"
    assert sanitize_csv_field(42) == 42


def test_match_reconnected_accounts():
    settings = {"old1": {"name": "Checking", "org": "Chase"}, "old2": {"name": "Visa", "org": "Chase"},
                "old3": {"name": "Visa", "org": "Citi"}}
    payload = [{"id": "n1", "name": "checking ", "org": {"name": "Chase"}},
               {"id": "n2", "name": "Visa", "org": {"name": "Citi"}},
               {"id": "n3", "name": "Brand New", "org": {"name": "X"}}]
    assert match_reconnected_accounts(payload, settings) == {"n1": "old1", "n2": "old3"}
    assert match_reconnected_accounts([{"id": "old1", "name": "Checking"}], settings) == {}


def test_stale_account_ids():
    assert stale_account_ids({"a": {}, "b": {}}) == []
    assert stale_account_ids({"a": {"last_seen": "t2"}, "b": {"last_seen": "t1"}, "c": {}}) == ["b", "c"]


def test_fernet_roundtrip():
    key = Fernet.generate_key()
    os.environ["SIMPLEFIN_ENCRYPTION_KEY"] = key.decode()
    from simplefin_store import get_encryption_key
    fernet = Fernet(get_encryption_key())
    secret = "https://user:pass@bridge.simplefin.org/simplefin"
    assert fernet.decrypt(fernet.encrypt(secret.encode())).decode() == secret


if __name__ == "__main__":
    test_redact_strips_credentials()
    test_exchange_setup_token_rejects_garbage()
    test_sanitize_csv_field()
    test_match_reconnected_accounts()
    test_stale_account_ids()
    test_fernet_roundtrip()
    print("All SimpleFIN self-checks passed.")
