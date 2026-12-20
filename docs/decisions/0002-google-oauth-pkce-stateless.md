# ADR 0002: Stateless Google OAuth (PKCE) for per-user Vertex AI

- Status: Superseded by [ADR 0003](0003-vertex-from-single-sign-in.md) on 2026-12-20
- Date: 2026-12-19

## Decision

Vertex AI runs with each user's own Google OAuth access token, obtained
through the Authorization Code flow with PKCE (S256) and a signed `state`.
The API keeps no sign-in state. The Streamlit server holds the PKCE verifier,
the state and the access token in its per-user session memory.

```
Streamlit server            sudohire API (Lambda)               Google
     | POST /auth/google/start  |                                   |
     |------------------------->| make verifier, S256 challenge,    |
     |<-------------------------| HMAC-signed state (uid, redirect, |
     | url, state, verifier     | verifier hash, expiry)            |
     | (kept in session memory) |                                   |
     | browser -> authorization URL ------------------------------->|
     |<------------------ redirect_uri?code=...&state=... ----------|
     | POST /auth/google/callback                                   |
     |------------------------->| check state (signature, expiry,   |
     |                          | uid, redirect URI, verifier hash) |
     |                          |---- POST /token (code, verifier,->|
     |                          |<--- access_token (1 h) -----------|
     |<-------------------------| access_token (no refresh token)   |
     | POST /analysis + X-Google-Access-Token                       |
     |------------------------->|---- POST /tokeninfo ------------->|
     |                          |<--- aud, scope, expires_in -------|
     |                          | Vertex AI generateContent as user |
```

## Why

- Lambda memory does not survive between requests and the project has no
  database, so server-side sessions are not an option. An HMAC-signed state
  carries what the callback must check, and any instance can verify it with
  the shared `OAUTH_STATE_SECRET`.
- The state is bound to the Firebase uid, so a sign-in started by one user
  cannot be finished by another (login CSRF). It also carries a hash of the
  verifier, so the verifier sent back must be the one issued with that state.
- The client secret stays on the API. Streamlit never sees it.
- `access_type=online`: no refresh token. Using one would mean storing it.
  When the one-hour token expires the user signs in to Google again.
- Each analysis asks Google's tokeninfo whether the token is valid, issued to
  our OAuth client (`aud`) and has a Vertex AI scope. A bad token is a 401
  before any work starts. Cost: one extra HTTPS call per Vertex analysis.

## Scope

`https://www.googleapis.com/auth/aiplatform` (Vertex AI only). The Vertex AI
discovery document (revision 20261218) lists it, with `cloud-platform` and
`cloud-platform.read-only`, as accepted for `generateContent`. `cloud-platform`
covers every Google Cloud API, so it is the fallback (`GOOGLE_OAUTH_SCOPE`),
not the default. IAM still applies: the user needs `roles/aiplatform.user` in
their project.

## Trade-offs

- The state cannot be made single-use without storage. Google accepts each
  authorization code once, and PKCE ties the code to the verifier, so a
  replayed state gains nothing.
- The Streamlit server must keep the verifier and token out of the browser
  (no query params, cookies or `st.query_params`).
