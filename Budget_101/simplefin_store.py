"""Per-user encrypted storage of the SimpleFIN access URL, plus sync-state bookkeeping.

The access URL is a long-lived bearer credential (functionally a bank
password) and is always stored encrypted at rest. It is never logged, never
displayed after initial setup, and never written to secrets.toml/git.
"""
import json
import os
from datetime import datetime, timezone

import streamlit as st
from cryptography.fernet import Fernet, InvalidToken

from s3_utils import read_file_from_s3, write_file_to_s3, delete_file_from_s3

LINK_FILE = "simplefin_setup.json"
SYNC_STATE_FILE = "simplefin_sync_state.json"
ACCOUNT_SETTINGS_FILE = "simplefin_account_settings.json"


def get_encryption_key() -> bytes:
    """Return the master Fernet key used to encrypt SimpleFIN access URLs at rest.

    Fails closed: raises rather than falling back to storing plaintext.
    """
    key = None
    try:
        key = st.secrets["simplefin"]["encryption_key"]
    except Exception:
        key = os.environ.get("SIMPLEFIN_ENCRYPTION_KEY")

    if not key:
        raise RuntimeError(
            "Missing SimpleFIN encryption key. Set st.secrets['simplefin']['encryption_key'] "
            "or the SIMPLEFIN_ENCRYPTION_KEY environment variable to a Fernet key "
            "(generate one with cryptography.fernet.Fernet.generate_key())."
        )
    return key.encode("utf-8") if isinstance(key, str) else key


def save_simplefin_link(username: str, access_url: str) -> None:
    fernet = Fernet(get_encryption_key())
    encrypted = fernet.encrypt(access_url.encode("utf-8")).decode("utf-8")
    payload = {
        "access_url_enc": encrypted,
        "linked_at": datetime.now(timezone.utc).isoformat(),
    }
    write_file_to_s3(username, LINK_FILE, json.dumps(payload, indent=2))


def load_simplefin_link(username: str) -> str | None:
    try:
        content = read_file_from_s3(username, LINK_FILE)
        if not content:
            return None
        payload = json.loads(content)
        fernet = Fernet(get_encryption_key())
        return fernet.decrypt(payload["access_url_enc"].encode("utf-8")).decode("utf-8")
    except (InvalidToken, RuntimeError, KeyError, ValueError, json.JSONDecodeError):
        # Bad/rotated key or corrupt file: treat as "not linked" rather than crashing.
        return None
    except Exception as e:
        print(f"Error loading SimpleFIN link from S3: {e}")
        return None


def is_simplefin_linked(username: str) -> bool:
    return load_simplefin_link(username) is not None


def delete_simplefin_link(username: str) -> None:
    delete_file_from_s3(username, LINK_FILE)
    delete_file_from_s3(username, SYNC_STATE_FILE)


def get_last_sync(username: str) -> datetime | None:
    try:
        content = read_file_from_s3(username, SYNC_STATE_FILE)
        if not content:
            return None
        payload = json.loads(content)
        return datetime.fromisoformat(payload["last_synced_at"])
    except Exception:
        return None


def set_last_sync(username: str, when: datetime) -> None:
    try:
        write_file_to_s3(username, SYNC_STATE_FILE, json.dumps({"last_synced_at": when.isoformat()}))
    except Exception as e:
        print(f"Error saving SimpleFIN sync state to S3: {e}")


def load_simplefin_account_settings(username: str) -> dict:
    """Per-account routing: {account_id: {"net_worth": bool, "transactions": bool}}.
    Missing account ids default to both True (today's behavior) via .get() at the call site."""
    try:
        content = read_file_from_s3(username, ACCOUNT_SETTINGS_FILE)
        if not content:
            return {}
        return json.loads(content)
    except Exception as e:
        print(f"Error loading SimpleFIN account settings from S3: {e}")
        return {}


def save_simplefin_account_settings(username: str, settings: dict) -> None:
    try:
        write_file_to_s3(username, ACCOUNT_SETTINGS_FILE, json.dumps(settings, indent=2))
    except Exception as e:
        print(f"Error saving SimpleFIN account settings to S3: {e}")
