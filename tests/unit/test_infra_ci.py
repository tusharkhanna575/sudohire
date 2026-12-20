"""CI/CD guardrails: infra/github-oidc.yaml and .github/workflows/deploy.yml, read as data.

Nothing is deployed and no AWS or GitHub call is made. These pin the rules that keep
the pipeline keyless and least-privilege, so a later edit cannot quietly widen them.
"""

import fnmatch
import json

import pytest
import yaml
from cfn_template import INFRA, ROOT, load_template

OIDC_TEMPLATE = INFRA / "github-oidc.yaml"
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"
STAGES = ("dev", "prod")


@pytest.fixture(scope="module")
def oidc() -> dict:
    return load_template(OIDC_TEMPLATE)["Resources"]


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _statements(role: dict) -> dict:
    (policy,) = role["Properties"]["Policies"]
    return {s["Sid"]: s for s in policy["PolicyDocument"]["Statement"]}


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _subs(value) -> list[str]:
    """The !Sub strings of a Resource entry (single value or list)."""
    return [r["Fn::Sub"] for r in _as_list(value) if isinstance(r, dict) and "Fn::Sub" in r]


def _render(pattern: str, stage: str = "dev") -> str:
    return (
        pattern.replace("${Stage}", stage)
        .replace("${AWS::Partition}", "aws")
        .replace("${AWS::Region}", "us-east-1")
        .replace("${AWS::AccountId}", "123456789012")
    )


# --- trust: who can become the deploy role -------------------------------------------


def test_deploy_role_trusts_only_this_repo_and_environment(oidc):
    (statement,) = oidc["GitHubDeployRole"]["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    assert statement["Action"] == "sts:AssumeRoleWithWebIdentity"
    # StringEquals, not StringLike: no wildcard can widen the subject.
    claims = statement["Condition"]["StringEquals"]
    assert set(claims) == {
        "token.actions.githubusercontent.com:aud",
        "token.actions.githubusercontent.com:sub",
    }
    assert claims["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
    sub = claims["token.actions.githubusercontent.com:sub"]["Fn::Sub"]
    assert sub == "repo:${GitHubRepository}:environment:${Stage}"


def test_oidc_provider_is_github_for_sts_and_survives_stack_deletion(oidc):
    provider = oidc["GitHubOidcProvider"]
    assert provider["Properties"]["Url"] == "https://token.actions.githubusercontent.com"
    assert provider["Properties"]["ClientIdList"] == ["sts.amazonaws.com"]
    assert provider["DeletionPolicy"] == "Retain"


def test_execution_role_is_for_cloudformation_only(oidc):
    role = oidc["CloudFormationExecutionRole"]["Properties"]
    (statement,) = role["AssumeRolePolicyDocument"]["Statement"]
    assert statement["Principal"] == {"Service": "cloudformation.amazonaws.com"}


# --- what the deploy role can do -----------------------------------------------------


def test_change_sets_must_use_the_execution_role(oidc):
    statements = _statements(oidc["GitHubDeployRole"])
    create = statements["ChangeSetsThroughExecutionRole"]
    assert create["Action"] == "cloudformation:CreateChangeSet"
    role_arn = create["Condition"]["StringEquals"]["cloudformation:RoleArn"]
    assert role_arn == {"Fn::GetAtt": "CloudFormationExecutionRole.Arn"}
    # No other statement grants CreateChangeSet on a stack.
    for sid, statement in statements.items():
        if sid in {"ChangeSetsThroughExecutionRole", "UseSamTransform"}:
            continue
        assert "cloudformation:CreateChangeSet" not in _as_list(statement["Action"]), sid
    assert _subs(statements["UseSamTransform"]["Resource"])[0].endswith(
        ":aws:transform/Serverless-2016-10-31"
    )


def test_deploy_role_touches_only_its_own_stage(oidc):
    for sid, statement in _statements(oidc["GitHubDeployRole"]).items():
        if statement["Resource"] == "*":
            assert statement["Action"] == "ecr:GetAuthorizationToken", sid
            continue
        for pattern in _subs(statement["Resource"]):
            if ":transform/" in pattern:
                continue
            assert "sudohire-${Stage}" in pattern, (sid, pattern)


def test_deploy_role_cannot_create_resources_itself(oidc):
    actions = {
        a for s in _statements(oidc["GitHubDeployRole"]).values() for a in _as_list(s["Action"])
    }
    for action in actions:
        service, verb = action.split(":")
        assert "*" not in action, action
        if service in {"iam"}:
            assert verb == "PassRole", action
        assert not verb.startswith(("Create", "Delete", "Update", "Put")) or action in {
            "cloudformation:CreateChangeSet",
            "cloudformation:DeleteChangeSet",
            "ecr:PutImage",
        }, action


def test_roles_pass_only_to_the_intended_service(oidc):
    deploy = _statements(oidc["GitHubDeployRole"])["PassExecutionRole"]
    assert deploy["Condition"]["StringEquals"]["iam:PassedToService"] == (
        "cloudformation.amazonaws.com"
    )
    exec_pass = _statements(oidc["CloudFormationExecutionRole"])["PassOwnRolesToLambda"]
    assert exec_pass["Condition"]["StringEquals"]["iam:PassedToService"] == "lambda.amazonaws.com"


# --- what CloudFormation can do with the execution role ------------------------------


def test_new_roles_must_carry_the_boundary(oidc):
    statements = _statements(oidc["CloudFormationExecutionRole"])
    create = statements["CreateRolesOnlyWithBoundary"]
    assert set(create["Action"]) == {"iam:CreateRole", "iam:PutRolePermissionsBoundary"}
    boundary = create["Condition"]["StringEquals"]["iam:PermissionsBoundary"]
    assert boundary == {"Ref": "LambdaPermissionsBoundary"}
    assert statements["NeverRemoveTheBoundary"]["Effect"] == "Deny"
    assert statements["NeverRemoveTheBoundary"]["Action"] == "iam:DeleteRolePermissionsBoundary"
    for sid, statement in statements.items():
        if sid != "CreateRolesOnlyWithBoundary" and statement["Effect"] == "Allow":
            assert "iam:CreateRole" not in _as_list(statement["Action"]), sid


@pytest.mark.parametrize("stage", STAGES)
def test_execution_role_cannot_reach_ci_resources(oidc, stage):
    """The exec role may only touch sudohire-<stage>-*; the ci-* roles and boundary stay out."""
    ci_names = [
        _render(oidc[name]["Properties"][key]["Fn::Sub"], stage)
        for name, key in (
            ("GitHubDeployRole", "RoleName"),
            ("CloudFormationExecutionRole", "RoleName"),
            ("LambdaPermissionsBoundary", "ManagedPolicyName"),
        )
    ]
    other = "prod" if stage == "dev" else "dev"
    for sid, statement in _statements(oidc["CloudFormationExecutionRole"]).items():
        if statement["Effect"] != "Allow":
            continue
        patterns = [_render(p, stage) for p in _subs(statement["Resource"])]
        if statement["Resource"] == "*":
            assert all(
                a.split(":")[1].startswith(("Describe", "List", "Get")) for a in statement["Action"]
            ), sid
            continue
        for pattern in patterns:
            for name in ci_names:
                for kind in ("role", "policy"):
                    arn = f"arn:aws:iam::123456789012:{kind}/{name}"
                    assert not fnmatch.fnmatchcase(arn, pattern), (sid, pattern, name)
            # Nor the other stage's resources.
            assert f"sudohire-{other}" not in pattern, (sid, pattern)


def test_execution_role_actions_are_named(oidc):
    for sid, statement in _statements(oidc["CloudFormationExecutionRole"]).items():
        for action in _as_list(statement["Action"]):
            assert "*" not in action, (sid, action)


def test_boundary_covers_what_the_app_template_grants(oidc):
    boundary = oidc["LambdaPermissionsBoundary"]["Properties"]["PolicyDocument"]["Statement"]
    allowed = {a for s in boundary for a in _as_list(s["Action"])}
    assert {"bedrock:InvokeModel", "ssm:GetParameters", "logs:PutLogEvents"} <= allowed
    assert "xray:PutTraceSegments" in allowed
    assert not any(a.startswith(("iam:", "sts:")) for a in allowed)
    (ssm,) = [s for s in boundary if s["Sid"] == "ReadOwnSecrets"]
    assert ssm["Resource"]["Fn::Sub"].endswith(":parameter/sudohire/${Stage}/*")


# --- the app template uses the boundary ----------------------------------------------


def test_app_functions_attach_the_boundary_when_enabled(oidc):
    app = load_template()
    boundary_name = oidc["LambdaPermissionsBoundary"]["Properties"]["ManagedPolicyName"]["Fn::Sub"]
    for name in ("ApiFunction", "WarmupFunction"):
        condition, arn, absent = app["Resources"][name]["Properties"]["PermissionsBoundary"][
            "Fn::If"
        ]
        assert condition == "HasPermissionsBoundary"
        assert arn["Fn::Sub"].endswith(f":policy/{boundary_name}")
        assert absent == {"Ref": "AWS::NoValue"}


@pytest.mark.parametrize("stage", STAGES)
def test_stage_parameter_files_turn_the_boundary_on(stage):
    entries = json.loads((INFRA / "params" / f"{stage}.json").read_text(encoding="utf-8"))
    values = {e["ParameterKey"]: e["ParameterValue"] for e in entries}
    assert values["UsePermissionsBoundary"] == "true"


def test_cfn_lint_passes_on_oidc_template():
    lint = pytest.importorskip("cfnlint.api")
    matches = lint.lint_file(OIDC_TEMPLATE)
    assert not matches, "\n".join(str(m) for m in matches)


# --- the workflow --------------------------------------------------------------------


def test_workflow_uses_oidc_and_no_stored_aws_keys(workflow):
    text = WORKFLOW.read_text(encoding="utf-8")
    for forbidden in (
        "aws-access-key-id",
        "aws-secret-access-key",
        "AWS_SECRET_ACCESS_KEY",
        "secrets.",
    ):
        assert forbidden not in text, forbidden
    steps = workflow["jobs"]["deploy"]["steps"]
    (login,) = [
        s for s in steps if s.get("uses", "").startswith("aws-actions/configure-aws-credentials@")
    ]
    assert login["with"]["role-to-assume"] == "${{ vars.AWS_DEPLOY_ROLE_ARN }}"


def test_only_the_deploy_job_gets_an_id_token(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in workflow["jobs"].items():
        token = job.get("permissions", {}).get("id-token")
        assert token == ("write" if name == "deploy" else None), name


def test_deploy_job_runs_in_the_stage_environment_one_at_a_time(workflow):
    job = workflow["jobs"]["deploy"]
    assert job["environment"]["name"] == "${{ needs.plan.outputs.stage }}"
    assert job["concurrency"]["group"] == "deploy-${{ needs.plan.outputs.stage }}"
    assert job["concurrency"]["cancel-in-progress"] is False
    assert job["runs-on"].endswith("-arm")  # the image is arm64
    assert "vars.AWS_REGION" in job["if"]  # skipped, not failed, until set up


def test_branches_map_to_stages(workflow):
    # PyYAML reads the bare key `on` as True.
    triggers = workflow[True]
    assert set(triggers["push"]["branches"]) == {"dev", "main"}
    assert triggers["workflow_dispatch"]["inputs"]["stage"]["options"] == list(STAGES)
    script = workflow["jobs"]["plan"]["steps"][0]["run"]
    assert '"$BRANCH" == "main" ]]; then\n  stage=prod' in script


def test_workflow_runs_deploy_script_with_execution_role(workflow):
    steps = workflow["jobs"]["deploy"]["steps"]
    (deploy,) = [s for s in steps if "infra/deploy.sh" in s.get("run", "")]
    assert deploy["env"]["CFN_EXECUTION_ROLE_ARN"] == "${{ vars.CFN_EXECUTION_ROLE_ARN }}"
    # Untrusted inputs reach the shell through env, never inline ${{ }} in run.
    for step in steps + workflow["jobs"]["plan"]["steps"]:
        assert "${{" not in step.get("run", ""), step.get("name")
