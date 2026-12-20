# sudohire

## Requirements

- Python 3.10 or newer
## Deployment (AWS)

The API deploys with AWS SAM as API Gateway (REST) -> one Lambda running
FastAPI through Mangum. Setup, secrets, commands and the Bedrock warm-up are
in [infra/README.md](infra/README.md).

Deploys run from GitHub Actions (`.github/workflows/deploy.yml`): merging into
`dev` deploys the dev stage, merging into `main` deploys prod after a manual
approval. AWS access uses GitHub OIDC with a least-privilege role per stage, so
no AWS keys are stored. One-time setup: [infra/README.md, "CI/CD"](infra/README.md#cicd-github-actions-oidc).

## Frontend (Streamlit)

The web app lives in `frontend/`, separate from the API in `src/`. It talks to
the API over HTTP only and never imports API code.

```
Browser ── Streamlit server (frontend/app.py) ──HTTP──> sudohire API (src/)
              │  st.session_state: Firebase ID token, Google access token,
              │  PKCE verifier and state, last result (server memory only)
              ├─> Google (st.login, OpenID Connect)  ─┐ Google ID token
              └─> Firebase Auth REST (signInWithIdp) <┘ -> Firebase ID token
```

### Sign-in

1. **sudohire sign-in (Firebase).** Streamlit cannot run the Firebase JS SDK,
   so "Sign in with Google" uses `st.login()` (OpenID Connect Authorization
   Code flow with PKCE, run server-side by Streamlit). The Google ID token it
   returns is exchanged for a Firebase ID token with the Firebase Auth REST
   API (`accounts:signInWithIdp`). The Firebase ID token is kept in
   `st.session_state` and refreshed before it expires; every API call sends
   it as `Authorization: Bearer`.
2. **Google Cloud access for Vertex AI (optional).** Only for the Vertex AI
   provider. "Connect Google Cloud" calls `POST /api/v1/auth/google/start`,
   opens Google's consent page in a new tab, and finishes with
   `POST /api/v1/auth/google/callback`. The PKCE verifier, the state and the
   access token stay in the original tab's session. Because a redirect starts
   a new Streamlit session, the consent tab only hands Google's one-time code
   back through a short-lived in-memory store keyed by the (hashed) state;
   see `frontend/sudohire_ui/oauth_handoff.py`.

Sign out clears the session state and Streamlit's login cookie.

Note: `st.login()` keeps the user's identity, and the Google ID token, in a
signed HttpOnly cookie (Streamlit's design, up to 30 days). The Firebase ID
token, the Google access token and the verifier are never put in a cookie.

### Run locally

```bash
# 1. API (terminal 1), from the repo root, with the API's .env filled in
pip install -e ".[dev]"
uvicorn main:app --app-dir src --port 8000 --reload

# 2. Frontend (terminal 2)
pip install -r frontend/requirements.txt
cp frontend/.env.example frontend/.env                                    # fill in
cp frontend/.streamlit/secrets.toml.example frontend/.streamlit/secrets.toml  # fill in
cd frontend && streamlit run app.py
```

Open http://localhost:8501.

One-time Google and Firebase setup:

- Firebase console > Authentication > Sign-in method: enable **Google**.
  Copy the web API key and project id into `frontend/.env`
  (`FIREBASE_API_KEY`, `FIREBASE_PROJECT_ID`). Restrict the key to the
  Identity Toolkit and Token Service APIs.
- `secrets.toml` `[auth]`: use the OAuth "Web application" client in the
  Firebase project's Google Cloud project (Firebase creates one), and add
  `http://localhost:8501/oauth2callback` as an authorized redirect URI.
- Vertex AI only: on the API's OAuth client, add `http://localhost:8501/`
  as an authorized redirect URI, and set the API's
  `GOOGLE_OAUTH_REDIRECT_URIS` to the same value as the frontend's
  `SUDOHIRE_APP_URL`.

### Frontend configuration

| Variable | Purpose |
| --- | --- |
| `SUDOHIRE_API_BASE_URL` | API base URL without `/api/v1` (https unless localhost) |
| `SUDOHIRE_APP_URL` | Where the app is served; also the Vertex OAuth redirect URI |
| `FIREBASE_API_KEY`, `FIREBASE_PROJECT_ID` | Firebase web config |
| `SUDOHIRE_API_TIMEOUT_SECONDS` | Analysis request timeout (default 40) |
| `MAX_RESUME_SIZE_MB`, `MAX_JD_LENGTH` | Client-side limits; keep equal to the API's |
| `VERTEX_DEFAULT_LOCATION` | Default Vertex AI region in the form |

### Privacy

The resume is read into memory, checked (PDF type, PDF header, size), sent to
the API and not kept. The page states which external AI provider will
process it, and the user must confirm before each analysis. The frontend
writes no logs; httpx request logging is silenced. Text from the resume, the
job description or the model is escaped before it is rendered as Markdown, so
a crafted document cannot inject links or images into the page.

### Tests

```bash
pip install -e ".[dev]" -r frontend/requirements.txt
pytest -m frontend
```

`tests/integration/frontend/test_app_render.py` runs the real app headlessly
with Streamlit's `AppTest` (signed-in user seeded, Firebase and API calls
stubbed) and is skipped when Streamlit is not installed.

## Testing

```bash
pip install -e ".[dev]" -r frontend/requirements.txt
pytest --cov                    # everything, with the coverage floor
pytest -m unit                  # one layer: unit, integration, contract or frontend
ruff check .
```

| Folder | What it covers |
| --- | --- |
| `tests/unit/` | One module at a time: PDF parser, resume service, skills engine, scorer, prompts, JSON parsing, provider adapters and factory, Firebase token checks, OAuth service, config. Frontend modules in `unit/frontend/`. |
| `tests/integration/` | The FastAPI app end to end: health, resume and JD routes, Firebase auth, the Google OAuth flow, the analysis service and route. The Streamlit app in `integration/frontend/`. |
| `tests/contract/` | Interfaces other code relies on: every `AIProvider` adapter, the API route list, error envelope and response models, and the frontend client against the real API. |
| `tests/support/` | Shared helpers: fake Google OAuth server, scripted LLM replies, in-memory PDF builders, the network guard. |

Each test is marked with its layer automatically from its folder. Tests make
no network calls: `tests/support/network_guard.py` fails any connection or
DNS lookup to a non-loopback host, and clears proxy variables so a local
proxy cannot be used to get around it. Every PDF is generated in memory and
every LLM reply is scripted, so no real resume is used.

Coverage (line and branch, `src/` and `frontend/`) must stay at or above the
`fail_under` floor in `pyproject.toml`. The `Tests` workflow runs Ruff and
pytest with coverage on every pull request to `dev` and `main`.
