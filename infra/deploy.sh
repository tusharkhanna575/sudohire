#!/usr/bin/env bash
# Build the Lambda container image, push it to ECR and deploy with a per-stage parameter file.
#
#   infra/deploy.sh dev              # ECR stack, build, push, deploy sudohire-dev, warm Bedrock
#   infra/deploy.sh prod --dry-run   # same up to a change set to review; does not execute it
#
# Steps:
#   1. sam validate --lint
#   2. aws cloudformation deploy ecr.yaml -> stack sudohire-<stage>-ecr (the repository
#      must exist before an image can be pushed and a function created from it).
#   3. docker login to ECR, then sam build: builds the image from the repo-root
#      Dockerfile for linux/arm64.
#   4. sam package --image-repository: pushes the image and writes its URI into
#      the packaged template.
#   5. aws cloudformation deploy --parameter-overrides file://params/<stage>.json.
#      sam deploy cannot read a parameter file; the AWS CLI can.
#   6. Invokes the Bedrock warm-up function, if the stack has one.
#
# Needs: Docker (with arm64 emulation on x86 hosts), SAM CLI, AWS CLI v2 and
# credentials for the target account.
#
# CFN_EXECUTION_ROLE_ARN (optional): CloudFormation creates the stacks' resources with
# this role instead of the caller's own permissions. The CI deploy role
# (infra/github-oidc.yaml) may only deploy this way; .github/workflows/deploy.yml sets it.
#
# Secrets are not handled here: they are SSM SecureString parameters (see infra/README.md).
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
ecr_stack="${stack}-ecr"
packaged=".aws-sam/packaged-${stage}.yaml"
# The ${a[@]+...} form below keeps an empty array safe under set -u in bash 3.2 (macOS).
role_args=()
if [[ -n "${CFN_EXECUTION_ROLE_ARN:-}" ]]; then
  role_args=(--role-arn "$CFN_EXECUTION_ROLE_ARN")
fi

if grep -q 'change-me' "$params"; then
  echo "Fill in the change-me values in infra/${params} first." >&2
  exit 1
fi

output() {  # output <stack> <OutputKey>
  aws cloudformation describe-stacks --stack-name "$1" \
    --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text
}

sam validate --lint

aws cloudformation deploy --template-file ecr.yaml --stack-name "$ecr_stack" \
  --parameter-overrides "Stage=${stage}" --tags project=sudohire stage="$stage" \
  --no-fail-on-empty-changeset ${role_args[@]+"${role_args[@]}"}
repo="$(output "$ecr_stack" RepositoryUri)"
aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%%/*}"

sam build
# Image-only template: nothing goes to S3, so no SAM-managed bucket is needed.
sam package --image-repository "$repo" --output-template-file "$packaged"

deploy_args=(
  --template-file "$packaged"
  --stack-name "$stack"
  --capabilities CAPABILITY_IAM
  --parameter-overrides "file://${params}"
  --tags project=sudohire stage="$stage"
  --no-fail-on-empty-changeset
  ${role_args[@]+"${role_args[@]}"}
)
if $dry_run; then
  aws cloudformation deploy "${deploy_args[@]}" --no-execute-changeset
  echo "Change set created for ${stack}; review it in the CloudFormation console."
  exit 0
fi
aws cloudformation deploy "${deploy_args[@]}"

warmup="$(output "$stack" WarmupFunctionName)"
if [[ -n "$warmup" && "$warmup" != "None" ]]; then
  echo "Warming Bedrock schemas (can take ~90 s the first time)..."
  aws lambda invoke --function-name "$warmup" --cli-read-timeout 310 \
    ".aws-sam/warmup-${stage}.json" >/dev/null
  cat ".aws-sam/warmup-${stage}.json"; echo
fi

echo "API base URL: $(output "$stack" ApiBaseUrl)"
echo "Health check: $(output "$stack" HealthUrl)"
