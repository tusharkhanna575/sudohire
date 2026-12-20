#!/usr/bin/env bash
# Build the stack in Docker and deploy it with a per-stage parameter file.
#
#   infra/deploy.sh dev              # build, package, deploy sudohire-dev, warm Bedrock
#   infra/deploy.sh prod --dry-run   # create a change set to review, do not execute it
#
# Steps:
#   1. sam validate --lint
#   2. sam build --use-container: dependencies are installed inside AWS's
#      Lambda build image for python3.12 arm64 (Docker), so native wheels
#      match the Lambda runtime exactly.
#   3. sam package: uploads the built code and layer to the SAM-managed bucket.
#   4. aws cloudformation deploy with --parameter-overrides file://params/<stage>.json.
#      sam deploy cannot read a parameter file; the AWS CLI can.
#   5. Invokes the Bedrock warm-up function, if the stack has one.
#
# Needs: Docker (with arm64 emulation on x86 hosts), SAM CLI, AWS CLI v2,
# credentials for the target account. Secrets are not handled here: they are
# SSM SecureString parameters (see infra/README.md).
set -euo pipefail

usage() { echo "usage: $0 dev|prod [--dry-run]" >&2; exit 2; }

stage="${1:-}"
[[ "$stage" == "dev" || "$stage" == "prod" ]] || usage
dry_run=false
if [[ $# -ge 2 ]]; then
  [[ "$2" == "--dry-run" ]] || usage
  dry_run=true
fi

cd "$(dirname "$0")"
params="params/${stage}.json"
stack="sudohire-${stage}"
packaged=".aws-sam/packaged-${stage}.yaml"

if grep -q 'change-me' "$params"; then
  echo "Fill in the change-me values in infra/${params} first." >&2
  exit 1
fi

sam validate --lint
sam build --use-container
sam package --resolve-s3 --output-template-file "$packaged"

deploy_args=(
  --template-file "$packaged"
  --stack-name "$stack"
  --capabilities CAPABILITY_IAM
  --parameter-overrides "file://${params}"
  --tags project=sudohire stage="$stage"
  --no-fail-on-empty-changeset
)
if $dry_run; then
  aws cloudformation deploy "${deploy_args[@]}" --no-execute-changeset
  echo "Change set created for ${stack}; review it in the CloudFormation console."
  exit 0
fi
aws cloudformation deploy "${deploy_args[@]}"

output() {
  aws cloudformation describe-stacks --stack-name "$stack" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

warmup="$(output WarmupFunctionName)"
if [[ -n "$warmup" && "$warmup" != "None" ]]; then
  echo "Warming Bedrock schemas (can take ~90 s the first time)..."
  aws lambda invoke --function-name "$warmup" --cli-read-timeout 310 \
    ".aws-sam/warmup-${stage}.json" >/dev/null
  cat ".aws-sam/warmup-${stage}.json"; echo
fi

echo "API base URL: $(output ApiBaseUrl)"
echo "Health check: $(output HealthUrl)"
