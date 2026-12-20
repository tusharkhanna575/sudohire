# Lambda container image for the sudohire API and the Bedrock warm-up.
# Built by `sam build` (infra/template.yaml, PackageType: Image) for arm64 and
# pushed to ECR by infra/deploy.sh. Container images may be up to 10 GB, so
# dependencies are not limited by the 250 MB zip/layer limit.
#
# Local check: docker build --platform linux/arm64 -t sudohire-api .
FROM public.ecr.aws/lambda/python:3.12

# Runtime dependencies only; uvicorn is the local dev server and is not needed on Lambda.
COPY requirements.txt /tmp/requirements.txt
RUN grep -v '^uvicorn' /tmp/requirements.txt > /tmp/requirements-lambda.txt \
    && pip install --no-cache-dir -r /tmp/requirements-lambda.txt \
    && rm /tmp/requirements*.txt

# Application code: the flat src/ layout becomes the task root, so imports such
# as `from core.config import ...` work unchanged. .dockerignore keeps .env,
# tests and the frontend out of the image.
COPY src/ ${LAMBDA_TASK_ROOT}/

# API handler by default; the warm-up function overrides it with ImageConfig.Command.
CMD ["lambda_handler.handler"]
