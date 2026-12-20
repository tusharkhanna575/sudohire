"""Static checks on infra/template.yaml: the rules the deployment must keep.

These read the template as data; nothing is deployed and no AWS call is made.
cfn-lint (when installed) also expands the SAM transform locally and checks
every resource against the CloudFormation spec.
"""

import importlib.util
import json
import re

import pytest
from cfn_template import ROOT, TEMPLATE, load_template

from core.config import Settings
from core.secrets import PREFIX_ENV_VAR, SECRET_PARAMETERS

SRC = ROOT / "src"

API_GATEWAY_TIMEOUT_SECONDS = 29
LAMBDA_SYNC_PAYLOAD_BYTES = 6 * 1024 * 1024


@pytest.fixture(scope="module")
def template() -> dict:
    return load_template()


@pytest.fixture(scope="module")
def resources(template) -> dict:
    return template["Resources"]


def _functions(resources) -> dict:
    return {k: v for k, v in resources.items() if v["Type"] == "AWS::Serverless::Function"}


def _env(template, resource) -> dict:
    merged = dict(template["Globals"]["Function"]["Environment"]["Variables"])
    merged.update(resource["Properties"].get("Environment", {}).get("Variables", {}))
    return merged


def _inline_statements(resources):
    """Every IAM statement written in the template (managed policy + inline function policies)."""
    for resource in resources.values():
        props = resource.get("Properties", {})
        if resource["Type"] == "AWS::IAM::ManagedPolicy":
            yield from props["PolicyDocument"]["Statement"]
        for policy in props.get("Policies", []) if isinstance(props.get("Policies"), list) else []:
            if isinstance(policy, dict) and "Statement" in policy:
                yield from policy["Statement"]


def _as_list(value):
    return value if isinstance(value, list) else [value]


# --- shape -------------------------------------------------------------------


def test_is_a_sam_template(template):
    assert template["Transform"] == "AWS::Serverless-2016-10-31"


def test_no_persistence_or_queue_resources(resources):
    forbidden = ("DynamoDB", "S3::Bucket", "SQS", "RDS", "ElastiCache", "SecretsManager")
    for name, resource in resources.items():
        assert not any(word in resource["Type"] for word in forbidden), name


def test_api_is_regional_rest_with_tracing_and_binary_uploads(resources):
    api = resources["SudohireApi"]
    assert api["Type"] == "AWS::Serverless::Api"  # REST (v1), not HttpApi
    props = api["Properties"]
    assert props["EndpointConfiguration"]["Type"] == "REGIONAL"
    assert props["TracingEnabled"] is True
    assert "multipart~1form-data" in props["BinaryMediaTypes"]


def test_api_never_logs_bodies_and_is_throttled(resources):
    for setting in resources["SudohireApi"]["Properties"]["MethodSettings"]:
        assert setting["DataTraceEnabled"] is False
        assert "ThrottlingRateLimit" in setting and "ThrottlingBurstLimit" in setting


def test_access_log_format_has_no_personal_data(resources):
    access = resources["SudohireApi"]["Properties"]["AccessLogSetting"]["Fn::If"][1]
    fmt = access["Format"]
    json.loads(fmt)  # one JSON object per line
    for field in ("sourceIp", "userAgent", "authorizer", "identity", "requestOverride"):
        assert field not in fmt


def test_api_function_is_proxied_for_every_path(resources):
    events = resources["ApiFunction"]["Properties"]["Events"]
    proxy = events["Proxy"]
    assert proxy["Type"] == "Api"
    assert proxy["Properties"]["Path"] == "/{proxy+}"
    assert proxy["Properties"]["Method"] == "ANY"


# --- timeouts and limits ------------------------------------------------------


def test_timeouts_fit_inside_api_gateway(template, resources):
    fn = resources["ApiFunction"]
    timeout = fn["Properties"]["Timeout"]
    budget = float(_env(template, fn)["ANALYSIS_TIME_BUDGET_SECONDS"])
    assert timeout < API_GATEWAY_TIMEOUT_SECONDS
    assert budget + 2 <= timeout
    # The app itself refuses a budget that would not fit.
    assert Settings(analysis_time_budget_seconds=budget).analysis_time_budget_seconds == budget


def test_resume_cap_fits_lambda_payload_after_base64(template, resources):
    max_mb = int(_env(template, resources["ApiFunction"])["MAX_RESUME_SIZE_MB"])
    base64_bytes = 4 * -(-max_mb * 1024 * 1024 // 3)
    # Leave room for the JD text, multipart boundaries and the event envelope.
    assert base64_bytes + 512 * 1024 < LAMBDA_SYNC_PAYLOAD_BYTES


def test_warmup_function_outlasts_a_schema_compile(template, resources):
    warmup = resources["WarmupFunction"]
    assert warmup["Condition"] == "WarmBedrock"
    read_timeout = float(_env(template, warmup)["BEDROCK_READ_TIMEOUT_SECONDS"])
    assert read_timeout >= 120  # first compile can take ~90 s
    assert warmup["Properties"]["Timeout"] > read_timeout
    assert "Events" in warmup["Properties"]
    assert "Api" not in {e["Type"] for e in warmup["Properties"]["Events"].values()}


# --- configuration and secrets -------------------------------------------------


def test_every_environment_variable_is_a_real_setting(template, resources):
    known = {name.upper() for name in Settings.model_fields} | {PREFIX_ENV_VAR}
    for name, fn in _functions(resources).items():
        unknown = set(_env(template, fn)) - known
        assert not unknown, f"{name}: {unknown}"


def test_production_settings(template, resources):
    env = _env(template, resources["ApiFunction"])
    assert env["APP_ENV"] == "production"
    assert env["DEBUG"] == "false"


def test_no_secret_values_in_template(template, resources):
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "resolve:secretsmanager" not in text and "resolve:ssm" not in text
    for fn in _functions(resources).values():
        assert not set(_env(template, fn)) & set(SECRET_PARAMETERS.values())
    for name in template["Parameters"]:
        assert "secret" not in name.lower(), name


def test_secrets_prefix_matches_ssm_policy(template, resources):
    fn = resources["ApiFunction"]
    prefix = _env(template, fn)[PREFIX_ENV_VAR]["Fn::Sub"]
    inline = [p for p in fn["Properties"]["Policies"] if isinstance(p, dict) and "Statement" in p]
    (statement,) = [s for p in inline for s in p["Statement"] if s["Sid"] == "ReadOwnSecrets"]
    assert statement["Action"] == "ssm:GetParameters"
    assert statement["Resource"]["Fn::Sub"].endswith(f":parameter{prefix}/*")


# --- IAM ---------------------------------------------------------------------


def test_no_wildcard_actions_or_resources(resources):
    for statement in _inline_statements(resources):
        for action in _as_list(statement["Action"]):
            assert "*" not in action, action
        for resource in _as_list(statement["Resource"]):
            assert resource != "*"


def test_bedrock_policy_is_invoke_only_through_the_profile(resources):
    statements = {
        s["Sid"]: s
        for s in resources["BedrockInvokePolicy"]["Properties"]["PolicyDocument"]["Statement"]
    }
    profile = statements["InvokeInferenceProfile"]
    model = statements["InvokeFoundationModelThroughProfile"]
    for statement in (profile, model):
        assert statement["Action"] == "bedrock:InvokeModel"
    profile_arn = profile["Resource"]["Fn::Sub"]
    assert ":inference-profile/${BedrockModelId}" in profile_arn
    assert ":foundation-model/${BedrockFoundationModelId}" in model["Resource"]["Fn::Sub"]
    condition = model["Condition"]["StringLike"]["bedrock:InferenceProfileArn"]["Fn::Sub"]
    assert condition == profile_arn


BEDROCK_POLICY_IF_ENABLED = {
    "Fn::If": ["BedrockEnabled", {"Ref": "BedrockInvokePolicy"}, {"Ref": "AWS::NoValue"}]
}


def test_both_functions_use_the_shared_bedrock_policy(resources):
    assert BEDROCK_POLICY_IF_ENABLED in resources["ApiFunction"]["Properties"]["Policies"]
    assert {"Ref": "BedrockInvokePolicy"} in resources["WarmupFunction"]["Properties"]["Policies"]


def test_bedrock_off_by_default_leaves_no_bedrock_cost_or_permission(template, resources):
    assert template["Parameters"]["EnableBedrock"]["Default"] == "false"
    assert template["Conditions"]["BedrockEnabled"] == {
        "Fn::Equals": [{"Ref": "EnableBedrock"}, "true"]
    }
    assert resources["BedrockInvokePolicy"]["Condition"] == "BedrockEnabled"
    assert {"Fn::Condition": "BedrockEnabled"} in template["Conditions"]["WarmBedrock"]["Fn::And"]
    assert resources["WarmupFunctionLogGroup"]["Condition"] == "WarmBedrock"
    assert template["Outputs"]["WarmupFunctionName"]["Condition"] == "WarmBedrock"
    providers = _env(template, resources["ApiFunction"])["ENABLED_PROVIDERS"]
    assert providers == {"Fn::If": ["BedrockEnabled", "vertex_ai,bedrock", "vertex_ai"]}


def test_warmup_cannot_read_secrets(resources):
    policies = resources["WarmupFunction"]["Properties"]["Policies"]
    assert policies == [{"Ref": "BedrockInvokePolicy"}]


# --- logging and tracing ------------------------------------------------------


def test_functions_trace_and_log_to_groups_with_retention(template, resources):
    assert template["Globals"]["Function"]["Tracing"] == "Active"
    for name, fn in _functions(resources).items():
        group = fn["Properties"]["LoggingConfig"]["LogGroup"]["Ref"]
        assert "RetentionInDays" in resources[group]["Properties"], name


# --- code wiring --------------------------------------------------------------


@pytest.mark.parametrize("function", ["ApiFunction", "WarmupFunction"])
def test_handler_points_at_real_code(resources, function):
    (command,) = resources[function]["Properties"]["ImageConfig"]["Command"]
    module, attr = command.rsplit(".", 1)
    path = SRC / f"{module}.py"
    assert path.is_file()
    assert re.search(rf"^(def {attr}\(|{attr} = )", path.read_text(encoding="utf-8"), re.MULTILINE)
    assert importlib.util.find_spec(module) is not None


@pytest.mark.parametrize("function", ["ApiFunction", "WarmupFunction"])
def test_functions_are_arm64_images_built_from_the_dockerfile(template, resources, function):
    assert template["Globals"]["Function"]["Architectures"] == ["arm64"]
    fn = resources[function]
    assert fn["Properties"]["PackageType"] == "Image"
    meta = fn["Metadata"]
    context = (TEMPLATE.parent / meta["DockerContext"]).resolve()
    assert context == ROOT
    assert (context / meta["Dockerfile"]).is_file()


def _dockerfile() -> str:
    return (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_dockerfile_uses_lambda_python_base_and_runtime_requirements():
    dockerfile = _dockerfile()
    assert re.search(r"^FROM public\.ecr\.aws/lambda/python:3\.12\b", dockerfile, re.MULTILINE)
    assert "COPY requirements.txt" in dockerfile
    assert "pip install --no-cache-dir -r" in dockerfile
    assert "COPY src/ ${LAMBDA_TASK_ROOT}/" in dockerfile
    assert 'CMD ["lambda_handler.handler"]' in dockerfile
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^mangum\b", requirements, re.MULTILINE)


def test_dockerignore_is_an_allow_list_that_keeps_secrets_out():
    lines = [
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines[0] == "*"  # ignore everything ...
    allowed = {line[1:] for line in lines if line.startswith("!")}
    assert allowed == {"requirements.txt", "src/"}  # ... except these
    # Nothing under src/ is a secrets file that the allow-list would let in.
    assert not list(SRC.rglob(".env*")) and not list(SRC.rglob("secrets.toml"))


@pytest.mark.parametrize("path", [TEMPLATE, TEMPLATE.parent / "ecr.yaml"], ids=lambda p: p.name)
def test_cfn_lint_passes(path):
    """cfn-lint expands the SAM transform locally and checks every resource and property."""
    lint = pytest.importorskip("cfnlint.api")
    matches = lint.lint_file(path)
    assert not matches, "\n".join(str(m) for m in matches)


def test_ecr_repository_scans_and_expires_images():
    repo = load_template(TEMPLATE.parent / "ecr.yaml")["Resources"]["Repository"]["Properties"]
    assert repo["ImageScanningConfiguration"]["ScanOnPush"] is True
    assert repo["EmptyOnDelete"] is False
    assert "expire" in repo["LifecyclePolicy"]["LifecyclePolicyText"]["Fn::Sub"]
