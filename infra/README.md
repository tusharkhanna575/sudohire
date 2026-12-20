# sudohire infrastructure (AWS SAM)

`template.yaml` deploys the API as a synchronous, stateless service
(decision: [ADR 0001](../docs/decisions/0001-sync-api-over-sqs.md)).

```
Streamlit (runs outside AWS, see below)
   │  HTTPS, Authorization: Bearer <Firebase ID token>
   ▼
API Gateway REST API (Regional, stage throttling, X-Ray, no body logging)
   │  /{proxy+} ANY, multipart/form-data passed through as binary
   ▼
ApiFunction  Lambda container image (ECR) python3.12 arm64, 28 s, lambda_handler.handler
   │  Mangum -> FastAPI app in src/ (Firebase check, PDF parse, skills, LLM calls)
   ├──> Amazon Bedrock (IAM role: InvokeModel on one inference profile only)
   ├──> Vertex AI (user's own Google OAuth token from the request, never stored)
   └──> SSM Parameter Store at cold start: 2 SecureString secrets

WarmupFunction  same image, 300 s, warmup_handler.handler  (only if structured output is on)
   └──> Bedrock: one tiny request per analysis JSON schema, after deploy + every 12 h
```

No database, S3 bucket, queue or Secrets Manager secret. Resumes and tokens
exist only in memory for the length of one request.

## What each piece is for

| Resource | Why |
| --- | --- |
| `SudohireApi` | Regional REST API: the only type whose 29 s integration timeout can be raised later. `multipart~1form-data` is a binary media type so PDF bytes reach Lambda intact (base64, decoded by Mangum). Stage throttling (5 rps, burst 10 by default) limits cost and abuse; the app checks Firebase tokens itself. `DataTraceEnabled: false` so API Gateway never logs bodies. |
| `ApiFunction` | FastAPI via Mangum. Timeout 28 s: the app's analysis budget is 25 s, so the client gets the app's JSON error before API Gateway's bare 504. `MAX_RESUME_SIZE_MB=4` because Lambda's sync payload limit is 6 MB and base64 adds a third. |
| Container image | Both functions run one image built from the repo-root `Dockerfile` on AWS's `public.ecr.aws/lambda/python:3.12` base, arm64, with the full `requirements.txt` (minus uvicorn). Images may be up to 10 GB, so there is no 250 MB zip/layer squeeze: dependencies install with the same version ranges as local (PyMuPDF 2.x included). `.dockerignore` is an allow-list (`requirements.txt` and `src/` only), so `.env`, tests and the frontend never enter the image. |
| `ecr.yaml` (stack `sudohire-<stage>-ecr`) | The ECR repository, deployed first because an image must exist before a function can use it. Scan on push, AES-256, untagged images deleted after 1 day, newest 10 kept for rollback. The stack refuses to delete while images exist. |
| `BedrockInvokePolicy` | `bedrock:InvokeModel` on the inference profile, and on the foundation model only when called through that profile (`bedrock:InferenceProfileArn` condition). Shared by both functions. |
| SSM policy | `ssm:GetParameters` on `/sudohire/<Stage>/*` only. API function only; the warm-up function cannot read secrets. |
| Log groups | One per function, retention 14 days by default. App logs hold metadata only (status, timings, counts), never resume text, filenames or tokens. |
| X-Ray | Active tracing on both functions and the API stage. |
| Alarms | API 5xx, Lambda errors, and Lambda p95 duration > 25 s (the ADR's trigger to revisit async). Email only if `AlarmEmail` is set. |
| `WarmupFunction` | See "Bedrock warm-up" below. |

### Secrets

Two values are secret: the Google OAuth client secret and the OAuth state
HMAC key. They are **not** in the template, the stack parameters or the
Lambda environment. You store them once as SSM SecureString parameters; the
function reads them at cold start (`src/core/secrets.py`) and logs only
parameter names. SecureString with the default `aws/ssm` key costs nothing
and needs no extra KMS permission. If a parameter is missing, the app still
starts and the Vertex AI sign-in routes answer 503.

Non-secret settings (Firebase project id, OAuth client id, redirect URIs,
model ids) are stack parameters.

### Bedrock warm-up

With structured output on, Bedrock compiles each new JSON schema into a
grammar the first time it sees it, which can take ~90 s. API Gateway stops
waiting at 29 s, so the first real analysis after a deploy, or after
Bedrock's ~24 h cache expires, would time out.

`WarmupFunction` sends one tiny request per analysis schema (same schema and
name the analysis uses, no user data) with a 150 s read timeout. `deploy.sh` runs it after
every deploy, and EventBridge re-runs it every 12 hours (`WarmupSchedule`).
Cost: 8 short Bedrock calls a day.

The fallback is `BedrockStructuredOutput=false`: no warm-up function is
created and Bedrock replies are validated by Pydantic only (the prompts
already demand JSON), at the cost of more malformed replies, which the
analysis reports as warnings.

## One-time setup (per AWS account and Region)

1. Tools: [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html), AWS CLI v2, Docker, credentials for the target account (`aws sts get-caller-identity`).
2. Bedrock model access: invoke the model once as an admin who has
   `aws-marketplace:Subscribe` (for example in the Bedrock console playground
   with Claude Haiku 5.5). Bedrock then enables it for the account. The
   Lambda role deliberately has no Marketplace permissions.
3. Secrets (replace the values; `dev` is the stage):

   ```bash
   aws ssm put-parameter --type SecureString --name /sudohire/dev/google-oauth-client-secret --value 'GOCSPX-...'
   aws ssm put-parameter --type SecureString --name /sudohire/dev/oauth-state-secret \
     --value "$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
   ```

   Type the client secret interactively or read it from a file so it does
   not stay in your shell history.
4. Optional, only for `EnableApiAccessLogs=true`: API Gateway needs an
   account-level CloudWatch role (API Gateway console > Settings > CloudWatch
   log role ARN, with the `AmazonAPIGatewayPushToCloudWatchLogs` managed
   policy). Without it the deploy fails, so access logs are off by default.

## Build, validate, deploy

The function code ships as a Docker image in ECR, and stack parameters come
from a file per stage.

| File | Purpose |
| --- | --- |
| `params/dev.json`, `params/prod.json` | Every non-secret stack parameter for that stage, in CloudFormation's `ParameterKey`/`ParameterValue` format. Edit the `change-me` values before the first deploy. Commit them: they hold no secrets. |
| `../Dockerfile`, `../.dockerignore` | The Lambda image. `sam build` runs `docker build` for linux/arm64. |
| `ecr.yaml` | The image repository (its own small stack). |
| `deploy.sh` | validate, ECR stack, `docker login`, `sam build`, `sam package --image-repository` (pushes the image), then `aws cloudformation deploy --parameter-overrides file://params/<stage>.json` (`sam deploy` cannot read a parameter file; the AWS CLI can), then the Bedrock warm-up. |

Docker must be running. The image targets arm64, so an x86 machine needs
arm64 emulation: Docker Desktop (Mac, Windows) has it built in; on Linux run
`docker run --privileged --rm tonistiigi/binfmt --install arm64` once. Only
wheels are installed, nothing is compiled, so emulation is slower but works.

```bash
infra/deploy.sh dev                 # ECR + build + push + deploy sudohire-dev + warm Bedrock
infra/deploy.sh prod --dry-run      # same up to a change set for sudohire-prod, to review it
infra/deploy.sh prod
```

The same steps by hand (PowerShell or without bash), from `infra/`:

```bash
sam validate --lint
aws cloudformation deploy --template-file ecr.yaml --stack-name sudohire-dev-ecr --parameter-overrides Stage=dev
REPO=$(aws cloudformation describe-stacks --stack-name sudohire-dev-ecr \
  --query "Stacks[0].Outputs[?OutputKey=='RepositoryUri'].OutputValue" --output text)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
sam build
sam package --image-repository "$REPO" --resolve-s3 --output-template-file .aws-sam/packaged-dev.yaml
aws cloudformation deploy --template-file .aws-sam/packaged-dev.yaml --stack-name sudohire-dev \
  --capabilities CAPABILITY_IAM --parameter-overrides file://params/dev.json --tags project=sudohire stage=dev
```

On first deploy Lambda adds a repository policy to the ECR repository so the
service can pull the image; the deploying identity needs
`ecr:SetRepositoryPolicy` and `ecr:GetRepositoryPolicy` (step 17's CI role too).

Try the image locally before pushing: `docker build --platform linux/arm64
-t sudohire-api .` from the repo root, or `sam local start-api` from `infra/`
after `sam build`.

`tests/unit/test_infra_params.py` checks each parameter file against the
template: every required parameter present, no unknown names, values inside
`AllowedValues`/`AllowedPattern`/min-max, the stage matching the file name,
and no secret-looking keys.

After a deploy (deploy.sh does the warm-up itself):

```bash
STACK=sudohire-dev
out() { aws cloudformation describe-stacks --stack-name $STACK \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }

curl -s "$(out HealthUrl)"                                    # {"success":true,"status":"healthy",...}
aws lambda invoke --function-name "$(out WarmupFunctionName)" \
  --cli-read-timeout 310 /dev/stdout                          # {"ok": true, "outcomes": {...}}
```

Logs and traces: `sam logs --stack-name sudohire-dev --tail`, X-Ray in the
CloudWatch console. Remove everything: `sam delete --stack-name sudohire-dev`
(the SSM parameters stay until you delete them).

## Running the Streamlit frontend

Not deployed by this stack. Run it as before (`cd frontend && streamlit run
app.py`) with `SUDOHIRE_API_BASE_URL` set to the `ApiBaseUrl` output (it
already ends in the stage, e.g. `https://abc123.execute-api.us-east-1.amazonaws.com/dev`).
Keep `MAX_RESUME_SIZE_MB=4` in the frontend to match the API. For Vertex AI,
the API's `GoogleOAuthRedirectUris` parameter must equal the frontend's
`SUDOHIRE_APP_URL`. Hosting Streamlit (App Runner or ECS Fargate, both keep
the single long-lived process the OAuth hand-off needs) is a later step.

## Tests

`tests/unit/test_infra_template.py` checks the rules above without AWS:
timeouts inside API Gateway's 29 s, the 4 MB cap fitting Lambda's payload
limit after base64, no secrets or persistence resources, least-privilege
IAM, no body logging, env vars that exist in `Settings`, handlers that
exist in the image, both functions built from the Dockerfile for arm64,
the `.dockerignore` allow-list, the ECR repository settings, and cfn-lint
on both templates (it expands the SAM transform locally).
`tests/integration/test_lambda_handler.py` sends API Gateway proxy events,
including a base64 multipart PDF upload, through Mangum into the real app.

```bash
pytest tests/unit/test_infra_template.py tests/integration/test_lambda_handler.py \
       tests/unit/test_ssm_secrets.py tests/unit/test_bedrock_warmup.py
```
