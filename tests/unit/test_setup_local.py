"""scripts/setup_local.py: creates and updates the git-ignored local config files."""

import shutil
import stat
from pathlib import Path

import pytest
import tomllib
from dotenv import dotenv_values

import setup_local as sl
from core.config import PROJECTS_READONLY_SCOPE, VERTEX_AI_SCOPE

REPO = Path(__file__).resolve().parents[2]
FILES = (sl.API_ENV, sl.WEB_ENV, sl.SIGN_IN_TOML)
CLIENT = "123-abc.apps.googleusercontent.com"
ANSWERS = {
    sl.PROJECT_ID: "my-project-1",
    sl.API_KEY: "AIza-test-key-0123456789",
    sl.CLIENT_ID: CLIENT,
    sl.CLIENT_SECRET: "client-secret-value",
}

# A sign-in config from before the single Google sign-in: ID token only, no scopes.
OLD_SECRETS = f"""\
# my own comment
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"
cookie_secret = "old-cookie-secret"
client_id = "{CLIENT}"
client_secret = "old-client-secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
expose_tokens = "id"

[other]
keep = 1
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    for name in FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f"{name}.example", tmp_path / f"{name}.example")
        for key in dotenv_values(REPO / f"{name}.example") if name != sl.SIGN_IN_TOML else ():
            monkeypatch.delenv(key, raising=False)
    return tmp_path


def _auth(root: Path) -> dict:
    return tomllib.loads((root / sl.SIGN_IN_TOML).read_text())["auth"]


def _env(root: Path, name: str) -> dict:
    return dotenv_values(root / name)


def _snapshot(root: Path) -> dict:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _never_ask(question):
    raise AssertionError(f"asked for {question.label}")


def test_creates_all_files_and_asks_each_value_once(root, capsys):
    asked = []

    def ask(question):
        asked.append(question)
        return ANSWERS[question]

    assert sl.main([], root, ask) == 0
    assert sorted(q.label for q in asked) == sorted(q.label for q in ANSWERS)

    assert _env(root, sl.API_ENV)["FIREBASE_PROJECT_ID"] == "my-project-1"
    assert _env(root, sl.WEB_ENV)["FIREBASE_PROJECT_ID"] == "my-project-1"
    auth = _auth(root)
    assert _env(root, sl.API_ENV)["GOOGLE_OAUTH_CLIENT_ID"] == auth["client_id"] == CLIENT
    assert len(auth["cookie_secret"]) >= 48

    out = capsys.readouterr().out
    for secret in (ANSWERS[sl.CLIENT_SECRET], ANSWERS[sl.API_KEY], auth["cookie_secret"]):
        assert secret not in out
    for name in FILES:
        assert stat.S_IMODE((root / name).stat().st_mode) == 0o600

    before = _snapshot(root)
    assert sl.main([], root, _never_ask) == 0  # a second run has nothing to do
    assert _snapshot(root) == before


def test_upgrades_an_outdated_secrets_file_in_place(root, capsys):
    assert sl.main([], root, ANSWERS.get) == 0
    (root / sl.SIGN_IN_TOML).write_text(OLD_SECRETS)

    assert sl.main([], root, _never_ask) == 0
    auth = _auth(root)
    assert auth["expose_tokens"] == ["id", "access"]
    assert {VERTEX_AI_SCOPE, PROJECTS_READONLY_SCOPE} <= set(auth["client_kwargs"]["scope"].split())
    assert (auth["client_id"], auth["client_secret"], auth["cookie_secret"]) == (
        CLIENT,
        "old-client-secret",
        "old-cookie-secret",
    )
    text = (root / sl.SIGN_IN_TOML).read_text()
    assert "# my own comment" in text
    assert tomllib.loads(text)["other"] == {"keep": 1}
    assert (root / f"{sl.SIGN_IN_TOML}.bak").read_text() == OLD_SECRETS
    out = capsys.readouterr().out
    assert "old-client-secret" not in out and "old-cookie-secret" not in out


def test_extra_scopes_are_kept(root):
    (root / sl.SIGN_IN_TOML).write_text(
        OLD_SECRETS.replace("[other]", '[auth.client_kwargs]\nscope = "openid extra"\n[other]')
    )
    sl.main([], root, ANSWERS.get)
    kwargs = _auth(root)["client_kwargs"]
    assert kwargs["scope"].startswith("openid extra ")
    assert VERTEX_AI_SCOPE in kwargs["scope"].split()
    assert kwargs["prompt"] == "select_account"


def test_env_values_and_layout_are_kept_and_missing_ones_added(root):
    (root / sl.API_ENV).write_text(
        "# mine\nexport LOG_LEVEL='DEBUG' # noisy\n\nFIREBASE_PROJECT_ID=\nCUSTOM=a b\n"
        "OAUTH_STATE_SECRET=x"
    )
    report = sl.Report()
    new = sl.build(root, ANSWERS.get, report)[sl.API_ENV]
    assert new.startswith(
        "# mine\nexport LOG_LEVEL='DEBUG' # noisy\n\nFIREBASE_PROJECT_ID=my-project-1\n"
        "CUSTOM=a b\nOAUTH_STATE_SECRET=x\n"
    )
    assert "VERTEX_MODEL=" in new
    assert any("LOG_LEVEL" in note for note in report.notes)
    assert any("OAUTH_STATE_SECRET" in note for note in report.notes)


def test_mismatched_shared_values_are_synced(root, capsys):
    sl.main([], root, ANSWERS.get)
    path = root / sl.API_ENV
    path.write_text(
        path.read_text()
        .replace(CLIENT, "9-old.apps.googleusercontent.com")
        .replace("my-project-1", "older-project")
    )
    assert sl.main([], root, _never_ask) == 0
    env = _env(root, sl.API_ENV)
    assert env["GOOGLE_OAUTH_CLIENT_ID"] == CLIENT
    assert env["FIREBASE_PROJECT_ID"] == "my-project-1"
    assert "changed from older-project to my-project-1" in capsys.readouterr().out


def test_check_and_missing_answers(root, capsys):
    before = _snapshot(root)
    assert sl.main(["--check"], root, _never_ask) == 1
    assert _snapshot(root) == before

    assert sl.main([], root, lambda question: None) == 1  # everything skipped
    assert "Google OAuth client secret" in capsys.readouterr().out
    assert sl.main([], root, ANSWERS.get) == 0  # placeholders count as missing
    assert sl.main(["--check"], root) == 0


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (sl.SIGN_IN_TOML, '[auth]\nclient_secret = "hush-hush\n'),
        (sl.SIGN_IN_TOML, 'auth = "hush-hush"\n'),
        (sl.API_ENV, "KEY='hush-hush\n"),
    ],
)
def test_unreadable_file_changes_nothing_and_is_not_quoted(root, capsys, name, text):
    (root / name).write_text(text)
    before = _snapshot(root)
    assert sl.main([], root, ANSWERS.get) == 2
    assert _snapshot(root) == before
    captured = capsys.readouterr()
    assert name in captured.err
    assert "hush-hush" not in captured.out + captured.err


def test_stopping_at_a_prompt_changes_nothing(root):
    def interrupt(question):
        raise KeyboardInterrupt

    before = _snapshot(root)
    assert sl.main([], root, interrupt) == 2
    assert _snapshot(root) == before


def test_reports_settings_exported_in_the_shell(root, monkeypatch, capsys):
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "from-the-shell")
    sl.main([], root, ANSWERS.get)
    assert "so the .env value is ignored: FIREBASE_PROJECT_ID" in capsys.readouterr().out


def test_prompt_rejects_bad_answers_and_hides_secrets(monkeypatch):
    answers = iter(["nonsense", "your-client-id.apps.googleusercontent.com", CLIENT])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert sl.prompt_user(sl.CLIENT_ID) == CLIENT
    monkeypatch.setattr(sl.getpass, "getpass", lambda prompt: "typed-hidden")
    assert sl.prompt_user(sl.CLIENT_SECRET) == "typed-hidden"
