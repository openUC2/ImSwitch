"""Jupyter never starts open: a random token per start unless the operator sets one."""
from imswitch.imnotebook.view import notebook_process


def test_random_token_by_default(monkeypatch):
    monkeypatch.delenv("IMSWITCH_JUPYTER_TOKEN", raising=False)
    a, b = notebook_process._choose_token(), notebook_process._choose_token()
    assert len(a) >= 24 and a != b


def test_configured_token(monkeypatch):
    monkeypatch.setenv("IMSWITCH_JUPYTER_TOKEN", "abc")
    assert notebook_process._choose_token() == "abc"


def test_empty_token_only_when_set_empty(monkeypatch):
    monkeypatch.setenv("IMSWITCH_JUPYTER_TOKEN", "")
    assert notebook_process._choose_token() == ""


def test_bind_address(monkeypatch):
    monkeypatch.delenv("IMSWITCH_JUPYTER_IP", raising=False)
    assert notebook_process._bind_address() == "0.0.0.0"
    monkeypatch.setenv("IMSWITCH_JUPYTER_IP", "127.0.0.1")
    assert notebook_process._bind_address() == "127.0.0.1"
