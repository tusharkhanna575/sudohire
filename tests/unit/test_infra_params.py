"""infra/params/*.json and the Docker build settings: checked against the template, no AWS."""

import json
import re
from pathlib import Path

import pytest
from cfn_template import INFRA, load_template

PARAM_FILES = sorted((INFRA / "params").glob("*.json"))


@pytest.fixture(scope="module")
def declared() -> dict:
    return load_template()["Parameters"]


def _load(path: Path) -> dict[str, str]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(entries, list)
    for entry in entries:
        # aws cloudformation deploy rejects any other key in this format.
        assert set(entry) == {"ParameterKey", "ParameterValue"}, entry
        assert isinstance(entry["ParameterValue"], str), entry
    keys = [e["ParameterKey"] for e in entries]
    assert len(keys) == len(set(keys)), "duplicate parameter"
    return {e["ParameterKey"]: e["ParameterValue"] for e in entries}


def test_one_file_per_stage(declared):
    assert {p.stem for p in PARAM_FILES} == set(declared["Stage"]["AllowedValues"])


@pytest.mark.parametrize("path", PARAM_FILES, ids=lambda p: p.name)
def test_file_matches_template(path, declared):
    values = _load(path)
    assert values["Stage"] == path.stem
    assert set(values) <= set(declared), set(values) - set(declared)
    required = {name for name, spec in declared.items() if "Default" not in spec}
    assert required <= set(values), required - set(values)

    for name, value in values.items():
        spec = declared[name]
        if "AllowedValues" in spec:
            assert value in [str(v) for v in spec["AllowedValues"]], name
        if "AllowedPattern" in spec:
            assert re.fullmatch(spec["AllowedPattern"], value), name
        if spec["Type"] == "Number":
            number = float(value)
            assert spec.get("MinValue", number) <= number <= spec.get("MaxValue", number), name


@pytest.mark.parametrize("path", PARAM_FILES, ids=lambda p: p.name)
def test_file_holds_no_secrets(path):
    for key in _load(path):
        assert not re.search(r"secret|password|token|key$", key, re.IGNORECASE), key


def test_build_runs_in_docker():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    config = tomllib.loads((INFRA / "samconfig.toml").read_text(encoding="utf-8"))
    assert config["default"]["build"]["parameters"]["use_container"] is True


def test_deploy_script_uses_parameter_file_and_container_build():
    script = (INFRA / "deploy.sh").read_text(encoding="utf-8")
    assert '--parameter-overrides "file://${params}"' in script
    assert "sam build --use-container" in script
    assert "change-me" in script  # refuses placeholder values
    assert (INFRA / "deploy.sh").stat().st_mode & 0o111, "deploy.sh must be executable"
