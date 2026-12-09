"""Verify touchstone.toml snippets in docs/backends.md parse cleanly."""

from __future__ import annotations

import json
import re
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import EnvironmentConfig

from touchstone.backends import RemoteSSHBackend
from touchstone.settings import load_settings

DOCS_BACKENDS = Path(__file__).resolve().parents[1] / "docs" / "backends.md"


def test_documented_toml_examples_load_cleanly(tmp_path: Path) -> None:
    text = DOCS_BACKENDS.read_text(encoding="utf-8")
    toml_blocks = re.findall(r"```toml\n(.*?)```", text, flags=re.DOTALL)
    assert len(toml_blocks) == 4

    seen_backends: list[str] = []
    parsed_settings = []
    for idx, block in enumerate(toml_blocks):
        cfg_file = tmp_path / f"example-{idx}.toml"
        cfg_file.write_text(block, encoding="utf-8")
        settings = load_settings(config_path=cfg_file, env={})
        seen_backends.append(settings.backend)
        parsed_settings.append(settings)
    assert seen_backends == ["local", "ssh", "ssh", "ec2"]
    assert parsed_settings[0].gate.solver_agent == "terminus-2"
    assert parsed_settings[0].gate.solver_model == "deepseek/deepseek-v4-pro"

    ssh_ec2 = RemoteSSHBackend(parsed_settings[2].options_for("ssh"))
    assert ssh_ec2.host == "ubuntu@ec2-worker-1.example"

    ec2_opts = parsed_settings[3].options_for("ec2")
    EnvironmentFactory.validate_options(
        EnvironmentConfig(type=EnvironmentType.EC2, kwargs=ec2_opts)
    )


def test_documented_iam_policy_is_valid_json() -> None:
    text = DOCS_BACKENDS.read_text(encoding="utf-8")
    json_blocks = re.findall(r"```json\n(.*?)```", text, flags=re.DOTALL)
    assert len(json_blocks) == 1
    policy = json.loads(json_blocks[0])
    actions = set(policy["Statement"][0]["Action"])
    assert {
        "ec2:RunInstances",
        "ec2:CreateTags",
        "ec2:DescribeInstances",
        "ec2:DescribeInstanceStatus",
        "ec2:DescribeImages",
        "ec2:TerminateInstances",
    }.issubset(actions)
