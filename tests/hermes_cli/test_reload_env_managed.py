"""h5 (HERMES-97): ``/reload`` (``reload_env``) re-applies the administrator-managed ``.env`` last.

At startup ``load_hermes_dotenv`` applies the managed ``.env`` after the home one, so a managed pin
beats the user's value. ``reload_env`` must keep that order: a home ``.env`` line must not override a
managed pin, and a managed key absent from the home ``.env`` must not be dropped as a removed key.
"""

import os

import pytest

from hermes_cli import config as cfg
from hermes_cli import env_loader, managed_scope


@pytest.fixture
def managed(tmp_path, monkeypatch):
    admin = tmp_path / "managed"
    admin.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(admin))
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.setattr(env_loader, "_MANAGED_DOTENV_KEYS", set())
    # The startup terminal bridge sets TERMINAL_ENV, which reload_env drops (upstream): keep counts to our keys.
    monkeypatch.setattr(env_loader, "_reapply_terminal_config_bridge", lambda home, env=None: None)
    managed_scope.invalidate_managed_cache()
    cfg.invalidate_env_cache()
    yield admin / ".env"
    managed_scope.invalidate_managed_cache()
    cfg.invalidate_env_cache()


def _reload() -> int:
    cfg.invalidate_env_cache()
    return cfg.reload_env()


def test_reload_keeps_managed_pin_over_home_line(managed, monkeypatch):
    managed.write_text("HERMES_CONFIG_BACKEND=file\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    env_path = cfg.get_env_path()
    env_path.write_text("", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)  # process start
    assert os.environ["HERMES_CONFIG_BACKEND"] == "file"

    env_path.write_text("HERMES_CONFIG_BACKEND=remote\nRELOAD_TEST_KEY=x\n", encoding="utf-8")
    monkeypatch.delenv("RELOAD_TEST_KEY", raising=False)

    assert _reload() == 1  # only RELOAD_TEST_KEY: the pin flipped and came back
    assert os.environ["HERMES_CONFIG_BACKEND"] == "file"
    assert os.environ["RELOAD_TEST_KEY"] == "x"


def test_reload_keeps_managed_key_missing_from_home_env(managed, monkeypatch):
    managed.write_text("API_SERVER_KEY=managed-key\n", encoding="utf-8")
    monkeypatch.delenv("API_SERVER_KEY", raising=False)
    env_path = cfg.get_env_path()
    env_path.write_text("API_SERVER_KEY=stale-home-key\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)
    assert os.environ["API_SERVER_KEY"] == "managed-key"

    assert _reload() == 0
    assert os.environ["API_SERVER_KEY"] == "managed-key"

    env_path.write_text("", encoding="utf-8")  # known key gone from home .env: managed still owns it
    assert _reload() == 0
    assert os.environ["API_SERVER_KEY"] == "managed-key"


def test_reload_picks_up_managed_edit(managed, monkeypatch):
    managed.write_text("SLACK_ALLOWED_USERS=a\n", encoding="utf-8")
    monkeypatch.delenv("SLACK_ALLOWED_USERS", raising=False)
    env_path = cfg.get_env_path()
    env_path.write_text("SLACK_ALLOWED_USERS=*\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)
    assert os.environ["SLACK_ALLOWED_USERS"] == "a"

    managed.write_text("SLACK_ALLOWED_USERS=b\n", encoding="utf-8")
    assert _reload() == 1
    assert os.environ["SLACK_ALLOWED_USERS"] == "b"
