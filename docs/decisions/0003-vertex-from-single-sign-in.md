# ADR 0003: Vertex AI access from the single Google sign-in

- Status: Accepted
- Date: 2026-12-20
- Supersedes: [ADR 0002](0002-google-oauth-pkce-stateless.md)

## Decision

Users sign in to sudohire once, with Google. That consent also grants the
Vertex AI scope (`auth/aiplatform`) and read-only project listing
(`auth/cloudplatformprojects.readonly`). The Streamlit app gets Google's
access token from its own sign-in (`st.login`, `expose_tokens = ["id",
"access"]`) and sends it to the API in `X-Google-Access-Token`.

The API never runs an OAuth flow. It only checks the token with Google's
tokeninfo endpoint: valid, issued to sudohire's OAuth client
(`GOOGLE_OAUTH_CLIENT_ID`), holding a Vertex AI scope. With that token,
`POST /api/v1/providers/vertex_ai/setup` lists the user's projects and picks
the newest one where a one-token Vertex AI `generateContent` call succeeds, so
the user types no project id or region.

Amended 2026-12-28: the check first used `countTokens`, which is free. Google's
discovery document (revision 20261218) accepts only `cloud-platform` for
`countTokens`, but also `aiplatform` for `generateContent`, so the free check
could not work with the narrow scope. We kept the narrow scope and changed the
call.

The separate PKCE flow (`/auth/google/start`, `/auth/google/callback`), its
signed state, the OAuth client secret and state key on the API, and the SSM
secret loading they needed are removed.

## Why

- One consent instead of two, and no "Connect Google Cloud" tab hand-off.
- The API holds no secrets at all: less to store, rotate and leak, and the
  Lambda needs no SSM permission.
- The Streamlit app no longer needs a single long-lived process for the
  hand-off between tabs.

## Trade-offs

- Every user sees the Google Cloud scopes at sign-in.
- Each Vertex AI check bills a tiny Gemini call to every project that answers
  (up to 8). Refused calls are not billed.
- The access token lasts about an hour and is not refreshed; after that the
  user signs in again.
- Until the consent screen is verified by Google, these scopes show an
  "unverified app" warning and Testing mode caps users at 100.
- The Streamlit OAuth client's secret still exists, in the frontend's
  `secrets.toml`, because `st.login` is a confidential OIDC client.
