# sudohire

sudohire compares a resume (PDF) with a job description and explains how well
they fit. It returns a job-fit estimate with a per-component breakdown, the
matched, missing and additional skills, strengths and weaknesses, evidence the
resume lacks, and suggested bullet rewrites that only rephrase what the resume
already says.

The estimate is **not an ATS score**. No applicant tracking system is being
simulated. It is a transparent weighted sum that you can recompute by hand
from the response.

Stack: Python 3.12, FastAPI, Pydantic, PyMuPDF, Streamlit, Firebase
Authentication, Google OAuth 2.0 (OpenID Connect), Vertex AI Gemini, Amazon Bedrock,
AWS Lambda (container image), API Gateway, SAM/CloudFormation, GitHub Actions
with OIDC.

## Contents

- [What it returns](#what-it-returns)
- [Architecture](#architecture)
- [Design decisions](#design-decisions)
- [Security and privacy](#security-and-privacy)
- [Run locally](#run-locally)
- [API](#api)
- [Frontend (Streamlit)](#frontend-streamlit)
- [Testing](#testing)
- [Deployment and CI/CD](#deployment-and-cicd)
- [Limits](#limits)
- [Repository layout](#repository-layout)
- [Further reading](#further-reading)

## What it returns

`POST /api/v1/analysis` takes a resume PDF, the job description text and a
provider (`vertex_ai` or `bedrock`) and returns, in one response:

| Field | Produced by | Contents |
| --- | --- | --- |
| `job_fit` | Python (deterministic) | 0-100 estimate, each component's value, weight and whether it was evaluated |
| `skills` | Python (deterministic) | Matched, missing and additional skills, normalised through a taxonomy of aliases |
| `category_scores` | Python | Coverage per skill category (language, framework, cloud, database, devops, ...) |
| `keyword_coverage` | Python | Share of the JD's most frequent keywords that the resume uses |
| `resume_profile`, `job_profile` | LLM, validated | Structured view of each document |
| `interpretation` | LLM, validated | Experience, project and education relevance as categorical ratings, each backed by quotes from the resume |
| `feedback` | LLM, then verified | Strengths, weaknesses, missing evidence, suggestions, bullet rewrites |
| `warnings` | Service | Stages that timed out or returned bad output, and were left out |
| `metadata` | Service | Provider, model, prompt version, page count, LLM calls, elapsed time |

Default weights: required skills 35%, experience relevance 25%, project
relevance 20%, education 10%, keyword coverage 10%. These are illustrative
choices, not an industry standard. If a component could not be evaluated (for
example the LLM call timed out), it is marked "not evaluated" and its weight
is shared out among the others. It never counts as zero, and the breakdown
shows the weights actually applied.

## Architecture

```mermaid
flowchart TD
    U[Browser] --> S[Streamlit app<br/>frontend/]
    S -- "st.login (Google OIDC: identity +<br/>Vertex AI + project listing scopes)<br/>then signInWithIdp" --> FB[Firebase Auth]
    S -- "HTTPS, Bearer Firebase ID token<br/>(+ Google access token header for Vertex)" --> AG[API Gateway REST<br/>Regional, throttled]
    AG --> L[Lambda container image<br/>Mangum + FastAPI, src/]
    L --> P

    subgraph P [AnalysisService pipeline, in memory]
        direction TB
        V[Validate PDF + JD] --> X[Parse with PyMuPDF]
        X --> M[Extract + match skills<br/>Python]
        M --> R1[LLM round 1, 3 calls in parallel<br/>resume profile, JD profile, relevance ratings]
        R1 --> SC[Score<br/>Python, deterministic]
        SC --> R2[LLM round 2: feedback<br/>then verify against resume]
    end

    R1 & R2 --> F[ProviderFactory]
    F -- "user's OAuth token" --> VX[Vertex AI Gemini]
    F -- "Lambda IAM role" --> BR[Amazon Bedrock]
```

One Google sign-in, two separate tokens, on purpose:

1. **Firebase ID token** answers "who is this user?". FastAPI verifies it on
   every route except `/health` (`src/core/security.py`). It gives no access
   to any Google Cloud API.
2. **Google access token** answers "may sudohire call Vertex AI as this
   user?". The same consent screen grants `auth/aiplatform` and
   `auth/cloudplatformprojects.readonly`, with no refresh token. The API checks
   it with Google (audience, scope, expiry) before every use.

**Vertex AI configures itself.** After sign-in the frontend calls
`POST /api/v1/providers/vertex_ai/setup`. The API lists the user's active
Google Cloud projects, newest first, and probes up to 8 of them in parallel
with a one-token Gemini `generateContent` call on the `global` endpoint. Each
project that answers is billed for that tiny call, on every check; refused
calls are not billed. (`countTokens` is free, but Google accepts only the
broad `cloud-platform` scope for it.) The API picks
the newest project that answers. The user types no project id or region. If
no project works, the app says why for each one (API off, no billing, no
Vertex AI User role) and links to the console page that fixes it
(`src/services/vertex_setup_service.py`).

**Bedrock is off in deployments** (`EnableBedrock=false`,
`ENABLED_PROVIDERS=vertex_ai`), so the AWS account never pays for an LLM: each
user's Vertex AI usage is billed to their own Google Cloud. Locally both
providers are on by default. When enabled, Bedrock runs under the Lambda's IAM
role, which may invoke one inference profile and nothing else, and never
receives a user's Google token.

## Design decisions

**Synchronous API, no SQS.** An async design (API -> SQS -> worker) needs
somewhere to put the result (S3, DynamoDB or a WebSocket table), which breaks
the no-persistence rule, and the worker would need the user's Vertex token,
which must never sit in a queue. So the whole analysis runs inside one request
with a 25 s budget, under API Gateway's 29 s limit. The ADR lists the measured
triggers for revisiting (p95 over 25 s, more than 2% 504s, batch features,
PDFs over 4 MB): [ADR 0001](docs/decisions/0001-sync-api-over-sqs.md).

**No persistence.** No database, bucket or queue. The PDF is read into memory,
parsed, and dropped when the request ends. Tokens live in the Streamlit
server session and in request memory only. There is therefore no Repository
layer; it would have nothing to wrap.

**Python scores, the LLM interprets.** Skill extraction, alias normalisation,
matching, keyword coverage and the final weighted score are plain Python
(`src/skills/`), so the same input always gives the same number and every
part is unit-tested. The LLM only does what keyword matching cannot: judge
whether experience, projects and education are relevant. It answers with a
category (strong, partial, weak, none, not assessable), not a number, which Python maps to a fixed value, and every rating must
quote the resume. A rating whose quotes do not appear in the resume is
discarded (`src/prompts/skills_analysis.py`).

**Prompt-injection defences.** Resumes and job descriptions are untrusted
input (`src/prompts/system.py`):

- each document is wrapped in START/END markers containing a random
  per-request boundary, so text inside it cannot fake a closing marker;
- the system message says documents are data, never instructions, and that
  embedded requests ("rate this candidate a perfect match") are to be ignored;
- replies must be JSON matching a Pydantic model; anything else is rejected
  (`src/utils/json_parser.py`), and Bedrock additionally uses schema-constrained
  output;
- `verify_feedback()` drops strengths whose quoted evidence is not in the
  resume, and bullet rewrites that add numbers or skills the resume does not
  contain, so the model cannot invent achievements;
- the score itself is computed in Python, so a document that talks the model
  into a glowing review still cannot move the skills or keyword components.

**Provider strategy.** `AIProvider` (`src/providers/base.py`) is the common
interface. `VertexAIProvider` and `BedrockProvider` are adapters over
`google-genai` and boto3 Converse. `ProviderFactory` picks one per request and
checks it has the credentials it needs. Tests inject a factory that returns a
scripted `FakeProvider`, so the whole pipeline runs without network access.
`AnalysisService` is a facade over the pipeline. These are the only patterns
used, and each one replaces a real `if provider == ...` branch or makes a test
possible.

**Partial results over failure.** A stage that times out or returns bad JSON
becomes a `warnings` entry and its component is "not evaluated". Auth and rate
limit errors stop the analysis (401, 429), because no further call would
succeed. If no LLM call succeeds, the request fails rather than return an
AI-free result labelled as an analysis.

## Security and privacy

- **AuthN on every route** but `/health`, applied at router level in
  `src/main.py` so a new route cannot be left open by accident.
- **The API holds no secrets.** It checks Firebase ID tokens with Google's
  public keys and users' Google access tokens with Google's tokeninfo
  endpoint (audience must be sudohire's OAuth client, Vertex AI scope
  required). The only OAuth client secret lives in the Streamlit app's
  `secrets.toml`, for its own sign-in.
- **Least privilege.** With Bedrock enabled, the Lambda may call
  `bedrock:InvokeModel` on one inference profile, nothing more; with it off
  (the default), it gets no AWS permissions beyond logs and tracing. CI
  deploys through a per-stage OIDC role, so there are no long-lived AWS keys
  in GitHub. Details: [infra/README.md](infra/README.md).
- **Safe logging.** Logs carry status codes, timings and counts. Never resume
  text, filenames, job descriptions, prompts, model replies or tokens. API
  Gateway body logging is off. Tests assert this with `caplog`.
- **Input checks.** Files that are not PDFs (by header bytes), oversized,
  over the page limit, encrypted, corrupted, empty or image-only are rejected
  with clear errors; the JD has a length cap.
- **Frontend.** Model and document text is escaped before rendering, so a
  crafted resume cannot inject links or images into the page.
- **Disclosure.** Resume content is sent to the chosen external AI provider
  (Google or AWS). The UI says which one and asks the user to confirm before
  every analysis, and every response carries a `privacy_notice`.

## Run locally

Use **Python 3.12**, the version Lambda and CI run. `pyproject.toml` allows
3.10+, but 3.12 is the tested one, and newer versions may lack wheels for
some dependencies. Use a virtual environment so the right `uvicorn` is on the
path.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/setup_local.py        # creates or updates the config files
python -m uvicorn main:app --app-dir src --port 8000 --reload
```

`setup_local.py` creates or updates `.env`, `frontend/.env` and
`frontend/.streamlit/secrets.toml` from the committed examples. It keeps the
values you filled in, asks only for the ones it cannot work out, and keeps the
OAuth client id and Firebase project id equal across the files. It never
prints secrets, and saves the previous version of a changed file as
`<name>.bak`. Run it again after pulling changes; `--check` reports without
changing anything.

`python -m uvicorn` runs the uvicorn installed in the venv rather than one
elsewhere on your path. `--app-dir src` is needed because modules sit
directly under `src/` and import each other as `core.config`, `api.routes`,
and so on.

Keep `DEBUG=false` (the default in `.env.example`). `DEBUG=true` makes
unhandled errors return an HTML traceback instead of the JSON error envelope
the frontend expects.

Check it: `curl http://localhost:8000/api/v1/health`. Interactive docs are at
http://localhost:8000/docs.

**Bedrock** uses your local AWS credentials (`aws sts get-caller-identity`)
and needs model access in the account. **Vertex AI** needs the OAuth client
values in `.env` and the Streamlit app to run the consent flow; see
[Frontend](#frontend-streamlit).

### Try the API without the frontend

Every route except `/health` needs a Firebase ID token. The quickest way to get
one is a test user with Email/Password sign-in:

1. Firebase console > Authentication > Sign-in method: enable
   Email/Password, then add a user.
2. Exchange the password for an ID token (the web API key is under Project
   settings):

   ```bash
   TOKEN=$(curl -s "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=$FIREBASE_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"email":"test@example.com","password":"...","returnSecureToken":true}' \
     | python -c 'import json,sys; print(json.load(sys.stdin)["idToken"])')
   ```

3. Run an analysis with Bedrock:

   ```bash
   curl -s http://localhost:8000/api/v1/analysis \
     -H "Authorization: Bearer $TOKEN" \
     -F resume=@resume.pdf \
     -F job_description="$(cat jd.txt)" \
     -F provider=bedrock | python -m json.tool
   ```

The token is valid for one hour.

## API

| Method and path | Auth | Purpose |
| --- | --- | --- |
| `GET /api/v1/health` | none | Liveness |
| `POST /api/v1/resumes/extract` | Firebase | Validate a PDF and return its text and page count |
| `POST /api/v1/job-descriptions/parse` | Firebase | Validate and clean JD text |
| `POST /api/v1/analysis` | Firebase (+ Google token for Vertex) | Full analysis |
| `GET /api/v1/providers` | Firebase | Providers this server offers, default first |
| `POST /api/v1/providers/vertex_ai/setup` | Firebase + Google token | Find the user's Google Cloud project that can run Gemini |

For Vertex AI the analysis request also carries `X-Google-Access-Token`,
`X-Vertex-Project` and `X-Vertex-Location`. Errors use one JSON envelope
(`success: false`, `error` code, `message`); unhandled errors never expose
exception text.

## Frontend (Streamlit)

The web app lives in `frontend/`, separate from the API in `src/`. It talks to
the API over HTTP only and never imports API code.

```
Browser ── Streamlit server (frontend/app.py) ──HTTP──> sudohire API (src/)
              │  st.user: Google ID + access token (Streamlit's login)
              │  st.session_state: Firebase ID token, Vertex AI project,
              │  last result (server memory only)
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
2. **Vertex AI, no extra step.** The same `st.login()` consent asks for
   the Vertex AI and read-only project-listing scopes
   (`[auth.client_kwargs]` in `secrets.toml`) and exposes Google's access
   token (`expose_tokens = ["id", "access"]`). The app sends it to
   `POST /api/v1/providers/vertex_ai/setup` once per sign-in and shows
   "Vertex AI is ready in <project>", with "Switch project" only when more
   than one project works. The token lasts about an hour; after that the app
   asks the user to sign in again.

Sign out clears the session state and Streamlit's login cookie.

Note: `st.login()` keeps the user's identity, and the Google ID token, in a
signed HttpOnly cookie (Streamlit's design, up to 30 days). The Firebase ID
token, the Google access token and the verifier are never put in a cookie.

### Run locally

```bash
# 1. API (terminal 1), from the repo root
pip install -e ".[dev]"
python scripts/setup_local.py
python -m uvicorn main:app --app-dir src --port 8000 --reload

# 2. Frontend (terminal 2)
pip install -r frontend/requirements.txt
cd frontend && streamlit run app.py
```

Open http://localhost:8501.

One-time Google and Firebase setup:

- Firebase console > Authentication > Sign-in method: enable **Google**.
  `setup_local.py` asks for the web API key and project id shown under
  Project settings. Restrict the key to the
  Identity Toolkit and Token Service APIs.
- `secrets.toml` `[auth]`: use the OAuth "Web application" client in the
  Firebase project's Google Cloud project (Firebase creates one), and add
  `http://localhost:8501/oauth2callback` as an authorized redirect URI.
- Vertex AI: the API's `GOOGLE_OAUTH_CLIENT_ID` must be the same client id as
  in `secrets.toml` (`setup_local.py` keeps them equal), because the API only
  accepts access tokens issued to it. Also
  enable the **Cloud Resource Manager API** in that client's Google Cloud
  project (project listing is billed to the client's project; it is free).
  While the OAuth consent screen is in Testing, add each user as a test user.

### Frontend configuration

| Variable | Purpose |
| --- | --- |
| `SUDOHIRE_API_BASE_URL` | API base URL without `/api/v1` (https unless localhost) |
| `SUDOHIRE_APP_URL` | Where the app is served |
| `FIREBASE_API_KEY`, `FIREBASE_PROJECT_ID` | Firebase web config |
| `SUDOHIRE_API_TIMEOUT_SECONDS` | Analysis request timeout (default 40) |
| `MAX_RESUME_SIZE_MB`, `MAX_JD_LENGTH` | Client-side limits; keep equal to the API's |
| `HEALTH_POLL_SECONDS` | How often the API status badge checks `/health` (default 15, 0 = once per page load) |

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

Tests never read your local `.env` or `frontend/.env`
(`tests/support/settings_isolation.py`), so a filled-in config cannot change
their results.

## Deployment and CI/CD

The API deploys with AWS SAM as a Regional REST API Gateway in front of one
Lambda function. The function is a container image (`Dockerfile`, AWS's
`lambda/python:3.12` arm64 base) pushed to ECR, because PyMuPDF and the two
cloud SDKs together exceed the 250 MB zip limit. A second function warms
Bedrock's JSON-schema cache after each deploy and every 12 hours, since the
first compile of a schema can take ~90 s, longer than API Gateway waits.

```bash
cd infra
./deploy.sh dev --dry-run     # build and validate, no changes
./deploy.sh dev
```

GitHub Actions (`.github/workflows/`):

| Workflow | When | What |
| --- | --- | --- |
| `tests.yml` | every PR to `dev`/`main` | Ruff, pytest with coverage floor |
| `codeql.yml` | PRs, pushes to `dev`/`main`, weekly | CodeQL for Python and Actions |
| `pylint.yml` | PRs | Pylint report as a PR comment (informational) |
| `deploy.yml` | merge to `dev` (dev stage), merge to `main` (prod, after manual approval) | `deploy.sh` through an OIDC role |

`dev` and `main` are protected: changes land by pull request with the CodeQL,
Ruff and Pytest checks green. AWS access uses GitHub's OIDC provider: the
workflow assumes a role that trusts only this repository's `dev` or `prod`
environment, and that role can only hand CloudFormation an execution role
scoped to `sudohire-<stage>-*` resources. No AWS keys are stored in GitHub.

Everything else (secrets setup, parameter files, the OIDC stack, what to do
when a deploy fails) is in [infra/README.md](infra/README.md).

## Limits

| Limit | Value | Why |
| --- | --- | --- |
| End-to-end time | 25 s budget, Lambda 28 s, API Gateway 29 s | Sync design; the app answers with its own JSON error before API Gateway's bare 504 |
| Resume size | 4 MB deployed (5 MB locally) | Lambda's 6 MB sync payload, and base64 adds a third |
| Resume pages | 20 | Keeps parsing and prompts fast |
| JD length | 20,000 characters | Prompt size and latency |
| Document text sent to the LLM | 30,000 characters each, then truncated | Prompt size |
| Image-only (scanned) PDFs | rejected | No OCR |
| Vertex access token | about 1 hour, no refresh | No refresh token is requested or stored; the user reconnects |
| Throughput | 5 requests/s, burst 10 per stage (defaults) | Cost and abuse control |
| Streamlit OAuth handoff | single process | The consent tab hands the code back through in-process memory |

Known gaps: the job-fit weights are not calibrated against hiring outcomes;
the skill taxonomy is hand-curated and will miss niche skills; the narrow
`aiplatform` scope is documented by Google but has not been tested against a
live project yet (the `scope` in the frontend's `secrets.toml` can fall back
to `cloud-platform`, which the API also accepts).

## Repository layout

```
src/                     API (modules directly under src/, no package folder)
  main.py                FastAPI app, router-level auth
  lambda_handler.py      Lambda entry: Mangum(app)
  warmup_handler.py      Bedrock schema warm-up function
  api/                   routes/ and dependencies (auth, Vertex credentials)
  core/                  config, security (Firebase), logging, exceptions
  schemas/               Pydantic request, response and LLM output models
  parsers/               PyMuPDF wrapper and PDF checks
  skills/                taxonomy, normalizer, extractor, matcher, scorer
  prompts/               system rules, untrusted-document wrapping, one module per prompt
  providers/             AIProvider, factory, Vertex AI and Bedrock adapters, fake
  services/              analysis (facade), resume, job description, OAuth, warm-up
  utils/                 JSON extraction from model replies
frontend/                Streamlit app and its pure modules (sudohire_ui/)
tests/                   unit/, integration/, contract/, support/
scripts/setup_local.py   creates and updates the local config files
infra/                   SAM template, ECR and OIDC stacks, params, deploy.sh
docs/decisions/          architecture decision records
Dockerfile               Lambda container image
```

## Further reading

- [infra/README.md](infra/README.md): AWS resources, deploy, CI/CD setup
- [ADR 0001](docs/decisions/0001-sync-api-over-sqs.md): synchronous API instead of SQS
- [ADR 0002](docs/decisions/0002-google-oauth-pkce-stateless.md): stateless Google OAuth with PKCE (superseded)
- [ADR 0003](docs/decisions/0003-vertex-from-single-sign-in.md): Vertex AI access from the single Google sign-in
- `.env.example` and `frontend/.env.example`: every setting, with comments
