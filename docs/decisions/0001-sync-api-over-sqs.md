# ADR 0001: Synchronous API instead of an SQS worker

- Status: Accepted
- Date: 2026-12-18

## Decision

sudohire is a synchronous API. Streamlit calls a Regional REST API Gateway,
which invokes one Lambda running FastAPI through Mangum. The analysis result is
returned in the same HTTP response. No SQS, no result store.

## Why

- An async flow needs somewhere to hold the result (S3, DynamoDB or a WebSocket
  connection table). That is persistent storage, which the project avoids.
- The worker would need the user's Google OAuth access token to call Vertex AI.
  The token must never go in a queue message and must not be stored. In a sync
  request it lives only in that request's memory.
- Sync means fewer services, IAM roles and failure modes, and it is easier to
  test and explain.

## Limits this sets

| Limit | Value | Consequence |
| --- | --- | --- |
| API Gateway REST integration timeout | 29 s default; raisable by quota request on Regional/private APIs only | Whole pipeline must finish in about 25 s |
| Lambda sync invoke payload | 6 MB | Binary bodies arrive base64-encoded, so PDF cap is 4 MB |
| API Gateway payload | 10 MB | Not the binding limit |
| SQS message size (for reference) | 1 MiB | PDFs and tokens never go in messages anyway |

## Design rules

- Latency budget: auth and validation < 0.5 s, PDF parse < 1 s, skills and
  scoring < 0.5 s, LLM work <= 20 s.
- Provider client timeout 20 s. Lambda timeout 28 s, so the function fails with
  a clear JSON 504 before API Gateway returns a bare one.
- Prefer one structured LLM call; if two are needed, run them concurrently.
- Enforce the 4 MB PDF cap in FastAPI and Streamlit. Register
  `multipart/form-data` as a binary media type in API Gateway.
- Use a Regional REST API (not HTTP API, not edge-optimized).
- Log timings and status only, never resume content or tokens.

## When to revisit (move to async)

Only on measured evidence, after trying the cheaper fix:

| Trigger | Try first |
| --- | --- |
| p95 latency > 25 s or > 2% of requests return 504 | Merge or parallelize LLM calls, faster model tier, request a higher integration timeout, or a Lambda function URL |
| A feature that needs > 29 s by design (batch or multi-JD analysis) | Make only that feature async |
| Users need PDFs > 4 MB | Clear rejection message; presigned S3 upload only if storage is approved |
| Frequent provider 429s needing queued retries | Backoff inside the request, per-user throttling |
| Temporary storage and a server-side Vertex credential are approved | Nothing: this removes the main blockers |

If async is adopted: no PDF bytes or tokens in messages, results expire within
minutes, and no resume text in logs or dead-letter queues.

## Sources

- [API Gateway REST quotas](https://docs.aws.amazon.com/apigateway/latest/developerguide/api-gateway-execution-service-limits-table)
- [Integration timeout above 29 s](https://aws.amazon.com/about-aws/whats-new/2024/06/amazon-api-gateway-integration-timeout-limit-29-seconds)
- [Lambda Invoke API limits](https://docs.aws.amazon.com/lambda/latest/api/API_Invoke.html)
- [SQS 1 MiB messages](https://aws.amazon.com/about-aws/whats-new/2025/08/amazon-sqs-max-payload-size-1mib)
