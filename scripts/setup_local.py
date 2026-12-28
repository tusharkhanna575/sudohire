"""Create or update the local config files. Run from anywhere in the venv:

    python scripts/setup_local.py            # create / update, asking only for what is missing
    python scripts/setup_local.py --check    # report only, change nothing

It manages three git-ignored files, using the committed examples as templates:

    .env                              API settings
    frontend/.env                     Streamlit app settings
    frontend/.streamlit/secrets.toml  Streamlit's Google sign-in

Rules:
- A value you filled in is kept. Missing settings are added from the example.
- secrets.toml is brought up to what the app needs: both tokens exposed and
  every Google scope requested. Extra scopes you added stay.
- The OAuth client id and the Firebase project id each live in two files and
  must match. If they differ, the one stored next to its matching credential
  wins (client id: secrets.toml, project id: frontend/.env).
- The cookie secret is generated. Secrets are never printed.
- A changed file is first copied to <name>.bak, readable only by you.
"""

from __future__ import annotations

import argparse
import getpass
import io
import os
import re
import secrets
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomlkit
    from dotenv import dotenv_values
    from dotenv.parser import parse_stream
    from tomlkit.exceptions import TOMLKitError
except ModuleNotFoundError as exc:
    sys.exit(
        f"{exc.name} is not installed. Activate the virtual environment, then run: "
        'pip install -e ".[dev]"'
    )

ROOT = Path(__file__).resolve().parents[1]
API_ENV = ".env"
WEB_ENV = "frontend/.env"
SIGN_IN_TOML = "frontend/.streamlit/secrets.toml"

#: Start of every "fill me in" value in the example files.
PLACEHOLDER_PREFIXES = ("your-", "replace-with", "change-me")

#: Settings the API used before the single Google sign-in. Nothing reads them now.
RETIRED = (
    "GOOGLE_OAUTH_CLIENT_SECRET",
    "GOOGLE_OAUTH_REDIRECT_URIS",
    "GOOGLE_OAUTH_SCOPE",
    "OAUTH_STATE_SECRET",
    "OAUTH_STATE_TTL_SECONDS",
)


class SetupError(Exception):
    """A file cannot be updated safely. The message never contains file contents."""


@dataclass(frozen=True)
class Question:
    label: str
    where: str
    pattern: str
    hint: str
    secret: bool = False


PROJECT_ID = Question(
    "Firebase project id",
    "Firebase console > Project settings > General",
    r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
    "lowercase letters, digits and hyphens, such as my-app-1a2b3",
)
API_KEY = Question(
    "Firebase web API key",
    "Firebase console > Project settings > General",
    r"[\w.-]{20,}",
    "one long string with no spaces",
)
CLIENT_ID = Question(
    "Google OAuth client id",
    "Google Cloud console > APIs & Services > Credentials > your Web client",
    r"[\w-]+\.apps\.googleusercontent\.com",
    "it ends in .apps.googleusercontent.com",
)
CLIENT_SECRET = Question(
    "Google OAuth client secret",
    "the same Web client's page",
    r"\S{10,}",
    "one string with no spaces",
    secret=True,
)


@dataclass
class Report:
    """What happened, per file. Holds setting names, never secret values."""

    changes: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def change(self, file: str, text: str) -> None:
        self.changes.setdefault(file, []).append(text)


def is_set(value: object) -> bool:
    text = str(value or "").strip()
    return bool(text) and not text.lower().startswith(PLACEHOLDER_PREFIXES)


# --- .env files -------------------------------------------------------------------


def parse_env(text: str, file: str) -> dict[str, str]:
    for binding in parse_stream(io.StringIO(text)):
        if binding.error:
            raise SetupError(f"{file} line {binding.original.line} is not a KEY=value line.")
    values = dotenv_values(stream=io.StringIO(text), interpolate=False)
    return {key: value or "" for key, value in values.items()}


def _env_line(key: str, value: str) -> str:
    if not re.fullmatch(r"[\w./:@,+-]*", value):
        value = "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    return f"{key}={value}\n"


def _example_blocks(example: str) -> dict[str, str]:
    """Each setting's lines in the example file, with the comment above it."""
    blocks: dict[str, str] = {}
    comment = ""
    for line in example.splitlines(keepends=True):
        if line.startswith("#"):
            comment += line
            continue
        if "=" in line:
            blocks[line.split("=", 1)[0].strip()] = comment + line
        comment = ""
    return blocks


def edit_env(text: str, example: str, values: Mapping[str, str]) -> str:
    """Set ``values`` in ``text``, leaving every other line exactly as it was."""
    out = ""
    present = set()
    for binding in parse_stream(io.StringIO(text)):
        original = binding.original.string
        if binding.key in values:
            present.add(binding.key)
            if (binding.value or "") != values[binding.key]:
                # The parser counts blank lines above a setting as part of it.
                blank = original[: len(original) - len(original.lstrip())]
                original = blank + _env_line(binding.key, values[binding.key])
        out += original
    blocks = _example_blocks(example)
    for key, value in values.items():
        if key not in present:
            comment = blocks.get(key, "").rpartition(f"{key}=")[0]
            if out and not out.endswith("\n"):
                out += "\n"
            out += ("\n" if out and comment else "") + comment + _env_line(key, value)
    return out


# --- secrets.toml -----------------------------------------------------------------


def parse_toml(text: str, file: str) -> tomlkit.TOMLDocument:
    try:
        return tomlkit.parse(text)
    except TOMLKitError as exc:
        # The library's message can quote the file, so give the line only.
        line = getattr(exc, "line", None)
        where = f" near line {line}" if line else ""
        raise SetupError(f"{file} is not valid TOML{where}. Fix it, then run this again.") from None


def upgrade_auth(auth, example_auth, report: Report) -> None:
    """Add what the app needs to [auth] without touching what is already right."""
    for key, value in example_auth.items():
        if key != "client_kwargs" and key not in auth:
            auth[key] = value
            if is_set(value):
                report.change(SIGN_IN_TOML, f"added {key}")

    exposed = auth["expose_tokens"]
    exposed = [exposed] if isinstance(exposed, str) else list(exposed)
    if not {"id", "access"} <= set(exposed):
        auth["expose_tokens"] = ["id", "access"]
        report.change(SIGN_IN_TOML, 'expose_tokens now includes "id" and "access"')

    wanted = example_auth["client_kwargs"]
    if "client_kwargs" not in auth:
        auth["client_kwargs"] = wanted
        report.change(SIGN_IN_TOML, "added the Google scopes sudohire needs")
        return
    kwargs = auth["client_kwargs"]
    scopes = str(kwargs.get("scope", "")).split()
    lacking = [scope for scope in str(wanted["scope"]).split() if scope not in scopes]
    if lacking:
        kwargs["scope"] = " ".join(scopes + lacking)
        report.change(SIGN_IN_TOML, "added Google scopes: " + ", ".join(lacking))
    if "prompt" not in kwargs:
        kwargs["prompt"] = wanted["prompt"]
        report.change(SIGN_IN_TOML, "added prompt")


# --- putting it together ------------------------------------------------------------


Ask = Callable[[Question], "str | None"]


def prompt_user(question: Question) -> str | None:
    """Ask until the answer looks right. Enter skips."""
    print(f"\n{question.label} ({question.where})")
    while True:
        read = getpass.getpass if question.secret else input
        suffix = " (hidden, Enter to skip): " if question.secret else " (Enter to skip): "
        answer = read(f"  {question.label}{suffix}").strip()
        if not answer:
            return None
        if is_set(answer) and re.fullmatch(question.pattern, answer):
            return answer
        print(f"  That does not look right: {question.hint}.")


def build(root: Path, ask: Ask | None, report: Report) -> dict[str, str]:
    """Return the new text of each file. Reads only; ``ask`` None never prompts."""
    examples = {
        name: (root / f"{name}.example").read_text(encoding="utf-8")
        for name in (API_ENV, WEB_ENV, SIGN_IN_TOML)
    }
    texts = {}
    for name, example in examples.items():
        path = root / name
        if path.exists():
            texts[name] = path.read_text(encoding="utf-8")
        else:
            texts[name] = example
            report.change(name, "created from the example")

    envs = {name: parse_env(texts[name], name) for name in (API_ENV, WEB_ENV)}
    updates: dict[str, dict[str, str]] = {API_ENV: {}, WEB_ENV: {}}
    for name, env in envs.items():
        example_env = parse_env(examples[name], f"{name}.example")
        for key, value in example_env.items():
            if key not in env:
                updates[name][key] = value
                if is_set(value):
                    report.change(name, f"added {key}")
        differs = [
            key
            for key, value in example_env.items()
            if is_set(value) and key in env and env[key] != value
        ]
        if differs:
            report.notes.append(f"{name}: kept your own value for {', '.join(differs)}")
    retired = [key for key in RETIRED if key in envs[API_ENV]]
    if retired:
        report.notes.append(f"{API_ENV}: no longer used, safe to delete: {', '.join(retired)}")

    doc = parse_toml(texts[SIGN_IN_TOML], SIGN_IN_TOML)
    example_auth = parse_toml(examples[SIGN_IN_TOML], f"{SIGN_IN_TOML}.example")["auth"]
    if "auth" not in doc:
        doc["auth"] = tomlkit.table()
    auth = doc["auth"]
    if not isinstance(auth, Mapping) or not isinstance(auth.get("client_kwargs", {}), Mapping):
        raise SetupError(f"{SIGN_IN_TOML}: auth and auth.client_kwargs must be tables.")
    upgrade_auth(auth, example_auth, report)

    def obtain(question: Question, *current: object) -> str | None:
        """The first filled-in value, or the user's answer."""
        for value in current:
            if is_set(value):
                return str(value).strip()
        answer = ask(question) if ask else None
        if answer is None:
            report.missing.append(f"{question.label}: {question.where}")
        return answer

    def set_env(name: str, key: str, value: str | None) -> None:
        old = envs[name].get(key, "")
        if value is None or old == value:
            return
        updates[name][key] = value
        if is_set(old):
            report.change(name, f"{key} changed from {old} to {value}, to match the other file")
        else:
            report.change(name, f"set {key}")

    def set_auth(key: str, value: str | None) -> None:
        if value is not None and auth[key] != value:
            auth[key] = value
            report.change(SIGN_IN_TOML, f"set {key}")

    api, web = envs[API_ENV], envs[WEB_ENV]
    project = obtain(PROJECT_ID, web.get("FIREBASE_PROJECT_ID"), api.get("FIREBASE_PROJECT_ID"))
    set_env(API_ENV, "FIREBASE_PROJECT_ID", project)
    set_env(WEB_ENV, "FIREBASE_PROJECT_ID", project)
    set_env(WEB_ENV, "FIREBASE_API_KEY", obtain(API_KEY, web.get("FIREBASE_API_KEY")))

    client_id = obtain(CLIENT_ID, auth["client_id"], api.get("GOOGLE_OAUTH_CLIENT_ID"))
    set_env(API_ENV, "GOOGLE_OAUTH_CLIENT_ID", client_id)
    set_auth("client_id", client_id)
    set_auth("client_secret", obtain(CLIENT_SECRET, auth["client_secret"]))
    if not is_set(auth["cookie_secret"]):
        auth["cookie_secret"] = secrets.token_urlsafe(48)
        report.change(SIGN_IN_TOML, "generated cookie_secret")

    new = {name: edit_env(texts[name], examples[name], updates[name]) for name in updates}
    new[SIGN_IN_TOML] = tomlkit.dumps(doc)

    # Read the result back before anything is written.
    for name, values in updates.items():
        if parse_env(new[name], name) != {**envs[name], **values}:
            raise SetupError(f"{name} could not be updated safely. Nothing was changed.")
    if parse_toml(new[SIGN_IN_TOML], SIGN_IN_TOML).unwrap() != doc.unwrap():
        raise SetupError(f"{SIGN_IN_TOML} could not be updated safely. Nothing was changed.")
    return new


def _write_private(path: Path, text: str) -> None:
    """Replace ``path`` in one step, readable by its owner only."""
    path = path.resolve()  # keep a symlinked config a symlink
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def save(root: Path, new: Mapping[str, str]) -> None:
    for name, text in new.items():
        path = root / name
        if path.exists():
            old = path.read_text(encoding="utf-8")
            if old == text:
                continue
            _write_private(path.with_name(f"{path.name}.bak"), old)
        _write_private(path, text)


def shell_overrides(new: Mapping[str, str], environ: Mapping[str, str]) -> list[str]:
    """Settings exported in the shell, which silently beat the .env files."""
    names = set()
    for name in (API_ENV, WEB_ENV):
        for key, value in parse_env(new[name], name).items():
            if key in environ and environ[key] != value:
                names.add(key)
    return sorted(names)


def print_report(report: Report, check: bool) -> None:
    for name in (API_ENV, WEB_ENV, SIGN_IN_TOML):
        changes = report.changes.get(name)
        print(f"{name}: {'needs changes' if check else 'updated'}" if changes else f"{name}: ok")
        for change in changes or ():
            print(f"  - {change}")
    for note in report.notes:
        print(f"Note: {note}")
    if report.missing:
        print("\nStill missing:")
        for item in report.missing:
            print(f"  - {item}")


def main(argv: list[str] | None = None, root: Path = ROOT, ask: Ask | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or update sudohire's local config files.")
    parser.add_argument("--check", action="store_true", help="report only, change nothing")
    args = parser.parse_args(argv)
    if ask is None and not args.check and sys.stdin.isatty():
        ask = prompt_user

    report = Report()
    try:
        new = build(root, None if args.check else ask, report)
        overrides = shell_overrides(new, os.environ)
        if not args.check:
            save(root, new)
    except (SetupError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was changed.", file=sys.stderr)
        return 2

    if overrides:
        report.notes.append(
            f"exported in this shell, so the .env value is ignored: {', '.join(overrides)}"
        )
    print_report(report, args.check)
    if args.check:
        return 1 if report.changes or report.missing else 0
    if report.missing:
        print("Run this again when you have them.")
        return 1
    if report.changes:
        print("\nRestart the API and Streamlit. If you were signed in, sign out and in again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
