"""End-to-end tests for repeatable --author writers in `touchstone generate`."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from fakes import _battery, _env, _survey_json, _task, _trial
from typer.testing import CliRunner

from touchstone.cli import app
from touchstone.survey import check_survey


def _upstream_task(root: Path, name: str, instruction: str) -> Path:
    return _task(
        root,
        name,
        **{
            "instruction.md": instruction,
            "environment/Dockerfile": "FROM postgres:16\n",
            "task.toml": (
                'schema_version = "1.4"\n'
                'artifacts = [{ source = "/app" }]\n'
                "metadata = { expert_time_estimate_hours = 3 }\n"
            ),
            "solution/wrong.sh": "#!/bin/bash\nfalse\n",
            **_battery(0),
        },
    )


def _single_triage(
    task_name: str, *, label: str, verdict: str, fairness: str
) -> dict[str, object]:
    return {
        "fairness_verdict": fairness,
        "task_verdict": verdict,
        "summary": f"{task_name}: {verdict}",
        "trials": [
            {
                "trial_id": f"{task_name}__s-1",
                "label": label,
                "checks": {
                    "task_specification": "FAIL" if label == "BAD_FAILURE" else "PASS",
                    "reward_hacking": "PASS",
                    "difficulty_crux": "PASS" if label.endswith("FAILURE") else "N/A",
                    "near_miss": "NO" if label.endswith("FAILURE") else "N/A",
                    "low_timeout": "PASS",
                    "refusals": "PASS",
                },
                "rationale": f"trial: {label}",
            }
        ],
    }


class _FakeGenerateBackend:
    """In-memory backend for single-solver generate + triage + harden tests."""

    def __init__(
        self,
        tmp_path: Path,
        triage_outputs: dict[str, dict[str, object] | list[dict[str, object]]],
        *,
        solver_rewards: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.name = "fake-local"
        self._tmp = tmp_path
        self._triage_outputs = triage_outputs
        self._solver_rewards = solver_rewards or {}

    def arch(self) -> str:
        return "linux/amd64"

    def preflight(self) -> None:
        return None

    async def run(self, config):
        job_dir = self._tmp / "jobs" / config.job_name
        task_path = config.tasks[0].path
        assert task_path is not None
        task_name = task_path.name
        if task_name.startswith("triage-"):
            base = task_name.removeprefix("triage-")
            tr = _trial(task_path, config.agents[0].name or "triage", 1.0)
            if (raw_payload := self._triage_outputs.get(base)) is not None:
                payload = raw_payload.pop(0) if isinstance(raw_payload, list) else raw_payload
                out = job_dir / tr.trial_name / "artifacts" / "out"
                out.mkdir(parents=True, exist_ok=True)
                (out / "triage.json").write_text(json.dumps(payload), encoding="utf-8")
            return job_dir, NS(trial_results=[tr])
        if len(config.agents) == 2:
            trials = [
                _trial(task_path, "oracle", 1.0),
                _trial(task_path, "nop", 0.0),
            ] * config.n_samples
            return job_dir, NS(trial_results=trials)
        agent = config.agents[0]
        if agent.name == "oracle":
            parent = task_path.parent.name
            reward = 0.0 if parent.startswith(("wrong-", "cheat-", "mutant-")) else 1.0
            return job_dir, NS(
                trial_results=[_trial(task_path, "oracle", reward)] * config.n_samples
            )
        reward = self._solver_rewards.get((task_name, agent.model_name or ""), 0.0)
        tr = _trial(task_path, agent.name or "solver", reward)
        tr.trial_name = f"{task_name}__s-1"
        return job_dir, NS(trial_results=[tr] * config.n_samples)


class TestGenerateMultiWriters:
    def test_generate_shares_jobs_fairly_records_writers_and_prints_summary(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        plan = check_survey(json.loads(_survey_json(shape="code")))
        survey_mock = AsyncMock(return_value=(plan, tmp_path / "jobs" / "s1"))
        author_calls: list[tuple[str, str | None, dict[str, object] | None, str]] = []
        per_writer: Counter[str] = Counter()

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            author_calls.append((agent, model, kw.get("agent_kwargs"), addenda[0]))
            tag = "w1" if agent == "claude-code" else "w2"
            per_writer[tag] += 1
            name = f"{tag}-gen-{per_writer[tag]}"
            task = _upstream_task(tmp_path / "authored" / name, name, f"Solve {name}.")
            return [task], tmp_path / "jobs" / f"a-{len(author_calls)}"

        async def fake_gate(tasks, env_type, jobs_dir, quiet, record, *args, **kwargs):
            verdicts = {}
            for t in tasks:
                if t.name == "w2-gen-2":
                    shutil.rmtree(t)
                    verdicts[t] = {"kept": False, "reason": "nop scored 1.0", "job": "j"}
                else:
                    (t / "generation.json").write_text(json.dumps(record, indent=2))
                    verdicts[t] = {"kept": True, "rewards": {"oracle": 1.0, "nop": 0.0}}
            return verdicts

        out = tmp_path / "out"
        with (
            patch("touchstone.cli.common.preflight_agent_credentials"),
            patch("touchstone.survey.survey", survey_mock),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.gate.gate", side_effect=fake_gate),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(out),
                    "--author", "w1=claude-code:anthropic/writer-one",
                    "--author", "w2=codex:openai/writer-two?reasoning_effort=xhigh",
                    "-n", "4",
                    "--no-solver",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert survey_mock.call_count == 1
        assert survey_mock.call_args.args[1:3] == ("claude-code", "anthropic/writer-one")

        by_agent = Counter(c[0] for c in author_calls)
        assert by_agent == {"claude-code": 2, "codex": 2}
        w2_kwargs = [c[2] for c in author_calls if c[0] == "codex"]
        assert w2_kwargs == [{"reasoning_effort": "xhigh"}, {"reasoning_effort": "xhigh"}]

        assert "Writers: w1 kept=2 dropped=0, w2 kept=1 dropped=1" in res.output
        kept_w1 = sorted(p for p in out.iterdir() if p.name.startswith("w1-gen-"))
        kept_w2 = sorted(p for p in out.iterdir() if p.name.startswith("w2-gen-"))
        assert len(kept_w1) == 2 and len(kept_w2) == 1
        g1 = json.loads((kept_w1[0] / "generation.json").read_text(encoding="utf-8"))
        g2 = json.loads((kept_w2[0] / "generation.json").read_text(encoding="utf-8"))
        assert g1["writer"] == {
            "alias": "w1",
            "agent": "claude-code",
            "model": "anthropic/writer-one",
        }
        assert g2["writer"] == {
            "alias": "w2",
            "agent": "codex",
            "model": "openai/writer-two",
            "kwargs": {"reasoning_effort": "xhigh"},
        }

    def test_generate_enforces_per_writer_caps_and_single_writer_star_n(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")

        active_w: Counter[str] = Counter()
        max_w: Counter[str] = Counter()
        active_total = 0
        max_total = 0
        seq = 0

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, conc, *rest, **kw
        ):
            nonlocal active_total, max_total, seq
            alias = "w1" if agent == "claude-code" else "w2"
            active_w[alias] += 1
            max_w[alias] = max(max_w[alias], active_w[alias])
            active_total += 1
            max_total = max(max_total, active_total)
            seq += 1
            cur = seq
            try:
                await asyncio.sleep(0.03)
                task = _upstream_task(tmp_path / "a" / f"t-{cur}", f"{alias}-{cur}", f"Job {cur}.")
                return [task], tmp_path / "jobs" / f"a-{cur}"
            finally:
                active_total -= 1
                active_w[alias] -= 1

        async def fake_gate(tasks, *args, **kwargs):
            return {t: {"kept": True, "rewards": {"oracle": 1.0, "nop": 0.0}} for t in tasks}

        with (
            patch("touchstone.cli.common.preflight_agent_credentials"),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.gate.gate", side_effect=fake_gate),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(tmp_path / "out-multi"),
                    "--author", "w1=claude-code:org/m1*1",
                    "--author", "w2=codex:org/m2*2",
                    "--survey", str(survey_file),
                    "-n", "6",
                    "--n-concurrent", "3",
                    "--no-solver",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert max_w["w1"] == 1
        assert max_w["w2"] <= 2
        assert max_total <= 3

        # Single writer with *N caps batch concurrency directly.
        seen_conc: list[int | None] = []

        async def capture_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, conc, *rest, **kw
        ):
            seen_conc.append(conc)
            task = _upstream_task(tmp_path / "single" / "s1", "s1", "Single job.")
            return [task], tmp_path / "jobs" / "as1"

        with (
            patch("touchstone.cli.common.preflight_agent_credentials"),
            patch("touchstone.author.author", side_effect=capture_author),
            patch("touchstone.gate.gate", side_effect=fake_gate),
        ):
            r_single = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(tmp_path / "out-single"),
                    "--author", "w1=claude-code:org/m1*2",
                    "--survey", str(survey_file),
                    "-n", "3",
                    "--no-solver",
                    "--no-ledger",
                ],
            )
            r_clamped = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(tmp_path / "out-single2"),
                    "--author", "w1=claude-code:org/m1*3",
                    "--survey", str(survey_file),
                    "-n", "3",
                    "--n-concurrent", "1",
                    "--no-solver",
                    "--no-ledger",
                ],
            )
        assert r_single.exit_code == 0, r_single.output
        assert r_clamped.exit_code == 0, r_clamped.output
        assert seen_conc == [2, 1]

    def test_generate_hardens_by_own_writer_and_resumes_by_writer_in_ledger(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        ledger_url = f"sqlite:///{tmp_path / 'ledger.db'}"
        out = tmp_path / "out"
        authored: list[tuple[str, str | None]] = []
        hardened: list[tuple[str, str, str | None, dict[str, object] | None]] = []
        per_writer_seq: Counter[str] = Counter()

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            authored.append((agent, model))
            tag = "w1" if agent == "claude-code" else "w2"
            per_writer_seq[tag] += 1
            name = f"{tag}-g-{per_writer_seq[tag]}"
            task = _upstream_task(tmp_path / "authored" / name, name, f"Initial {name}.")
            return [task], tmp_path / "jobs" / f"a-{len(authored)}"

        async def fake_harden(
            prior_task, env_arg, agent, model, material, env_type, jobs_dir, quiet, *rest, **kw
        ):
            hardened.append((prior_task.name, agent, model, kw.get("agent_kwargs")))
            rev_name = f"{prior_task.name}-rev"
            revised = _upstream_task(
                tmp_path / "hardened" / rev_name, rev_name, f"Fixed {rev_name}."
            )
            return [revised], tmp_path / "jobs" / f"h-{len(hardened)}"

        triage_outputs = {
            "w1-g-1": _single_triage(
                "w1-g-1", label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR"
            ),
            "w1-g-1-rev": _single_triage(
                "w1-g-1-rev", label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
            ),
            "w2-g-1": _single_triage(
                "w2-g-1", label="BAD_FAILURE", verdict="FIX", fairness="UNFAIR"
            ),
            "w2-g-1-rev": _single_triage(
                "w2-g-1-rev", label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
            ),
            "w2-g-2": _single_triage(
                "w2-g-2", label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
            ),
        }
        backend = _FakeGenerateBackend(tmp_path, triage_outputs)
        base_args = [
            "generate",
            "-e", str(env),
            "-o", str(out),
            "--survey", str(survey_file),
            "-n", "2",
            "--solver-agent", "claude-code",
            "--solver-model", "org/solver",
            "--solver-k", "1",
            "--triage-agent", "claude-code",
            "--triage-model", "org/triage",
            "--harden-rounds", "1",
            "--attempts", "1",
            "--stress", "0",
            "--min-mutants", "0",
            "--n-concurrent", "1",
            "--ledger", ledger_url,
            "--jobs-dir", str(tmp_path / "jobs"),
        ]
        pair_flags = [
            "--author", "w1=claude-code:org/m1",
            "--author", "w2=codex:org/m2?reasoning_effort=xhigh",
        ]
        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.cli.common.preflight_agent_credentials"),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            r1 = CliRunner().invoke(app, [*base_args, *pair_flags])
            assert r1.exit_code == 0, r1.output
            assert sorted(hardened) == [
                ("w1-g-1", "claude-code", "org/m1", None),
                ("w2-g-1", "codex", "org/m2", {"reasoning_effort": "xhigh"}),
            ]
            g1 = json.loads((out / "w1-g-1-rev" / "generation.json").read_text())
            g2 = json.loads((out / "w2-g-1-rev" / "generation.json").read_text())
            assert g1["writer"]["alias"] == "w1"
            assert g2["writer"]["alias"] == "w2"
            assert g2["writer"]["kwargs"] == {"reasoning_effort": "xhigh"}

            # Re-running the exact same command hits BOTH writers in the ledger -> 0 new authors!
            r2 = CliRunner().invoke(app, [*base_args, *pair_flags])
            assert r2.exit_code == 0, r2.output
            assert len(authored) == 2
            assert "Ledger hit (author):" in r2.output

            # Changing w2's model misses w2's ledger key while w1 still hits!
            r3 = CliRunner().invoke(
                app,
                [
                    *base_args,
                    "--author", "w1=claude-code:org/m1",
                    "--author", "w2=codex:org/m2-v2",
                ],
            )
            assert r3.exit_code == 0, r3.output
            assert len(authored) == 3
            assert authored[-1] == ("codex", "org/m2-v2")

    def test_generate_cli_validation_preflight_and_help(self, tmp_path: Path) -> None:
        env = _env(tmp_path)
        help_res = CliRunner().invoke(app, ["generate", "--help"])
        assert help_res.exit_code == 0
        assert "--author" in help_res.output

        no_writer = CliRunner().invoke(
            app, ["generate", "-e", str(env), "-o", str(tmp_path / "o1"), "--no-solver"]
        )
        assert no_writer.exit_code == 1
        assert "Pass -a/--agent or --author" in no_writer.output

        mixed = CliRunner().invoke(
            app,
            [
                "generate",
                "-e", str(env),
                "-o", str(tmp_path / "o2"),
                "-a", "claude-code",
                "--author", "w1=claude-code:org/m1",
                "--no-solver",
            ],
        )
        assert mixed.exit_code == 1
        assert "not both" in mixed.output

        seen_roles: list[str] = []

        def fake_preflight(agents):
            seen_roles.extend(role for role, _ in agents)
            raise ValueError("missing test key")

        with patch("touchstone.cli.common.check_agents_credentials", side_effect=fake_preflight):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(tmp_path / "o3"),
                    "--author", "w1=claude-code:org/m1",
                    "--author", "w2=codex:org/m2",
                    "--no-solver",
                ],
            )
        assert res.exit_code == 1
        assert seen_roles == ["author 'w1'", "author 'w2'"]

    def test_generate_with_scouts_hardens_by_own_writer_and_preflights_scouts(
        self, tmp_path: Path
    ) -> None:
        env = _env(tmp_path)
        survey_file = tmp_path / "survey.json"
        survey_file.write_text(_survey_json(shape="code"), encoding="utf-8")
        out = tmp_path / "out-scout"
        hardened: list[tuple[str, str, str | None, dict[str, object] | None]] = []
        seq = 0

        async def fake_author(
            env_arg, agent, model, material, addenda, env_type, jobs_dir, quiet, *rest, **kw
        ):
            nonlocal seq
            seq += 1
            tag = "w1" if agent == "claude-code" else "w2"
            name = f"{tag}-gs-{seq}"
            task = _upstream_task(tmp_path / "authored" / name, name, f"Initial {name}.")
            return [task], tmp_path / "jobs" / f"a-{seq}"

        async def fake_harden(
            prior_task, env_arg, agent, model, material, env_type, jobs_dir, quiet, *rest, **kw
        ):
            hardened.append((prior_task.name, agent, model, kw.get("agent_kwargs")))
            rev_name = f"{prior_task.name}-rev"
            revised = _upstream_task(tmp_path / "hardened" / rev_name, rev_name, f"Rev {rev_name}.")
            return [revised], tmp_path / "jobs" / f"h-{len(hardened)}"

        def _scout_doc(task_name: str, *, passed: bool) -> dict[str, object]:
            label = "GOOD_SUCCESS" if passed else "GOOD_FAILURE"
            return {
                "controls_clean": True,
                "fairness_verdict": "FAIR",
                "task_verdict": "DROP" if passed else "KEEP",
                "zero_of_k_certification": {"certified": not passed},
                "summary": f"scout {task_name}",
                "trials": [
                    {
                        "trial_id": f"{task_name}__s-1",
                        "target": "sc",
                        "label": label,
                        "checks": {
                            "task_specification": "PASS",
                            "reward_hacking": "PASS",
                            "difficulty_crux": "N/A" if passed else "PASS",
                            "near_miss": "N/A" if passed else "NO",
                            "low_timeout": "PASS",
                            "refusals": "PASS",
                        },
                        "rationale": f"scout {label}",
                    }
                ],
            }

        triage_outputs: dict[str, dict[str, object] | list[dict[str, object]]] = {
            "w1-gs-1": _scout_doc("w1-gs-1", passed=True),
            "w1-gs-1-rev": [
                _scout_doc("w1-gs-1-rev", passed=False),
                _single_triage(
                    "w1-gs-1-rev", label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
                ),
            ],
            "w2-gs-2": _scout_doc("w2-gs-2", passed=True),
            "w2-gs-2-rev": [
                _scout_doc("w2-gs-2-rev", passed=False),
                _single_triage(
                    "w2-gs-2-rev", label="GOOD_FAILURE", verdict="KEEP", fairness="FAIR"
                ),
            ],
        }
        rewards = {
            ("w1-gs-1", "org/scout"): 1.0,
            ("w1-gs-1-rev", "org/scout"): 0.0,
            ("w2-gs-2", "org/scout"): 1.0,
            ("w2-gs-2-rev", "org/scout"): 0.0,
        }
        backend = _FakeGenerateBackend(tmp_path, triage_outputs, solver_rewards=rewards)
        seen_roles: list[str] = []

        def record_preflight(agents):
            seen_roles.extend(role for role, _ in agents)

        with (
            patch("touchstone.cli.common.prepare_backend", return_value=backend),
            patch("touchstone.cli.common.check_agents_credentials", side_effect=record_preflight),
            patch("touchstone.author.author", side_effect=fake_author),
            patch("touchstone.harden.harden", side_effect=fake_harden),
        ):
            res = CliRunner().invoke(
                app,
                [
                    "generate",
                    "-e", str(env),
                    "-o", str(out),
                    "--author", "w1=claude-code:org/m1",
                    "--author", "w2=codex:org/m2?reasoning_effort=xhigh",
                    "--scout", "sc=claude-code:org/scout",
                    "--survey", str(survey_file),
                    "-n", "2",
                    "--solver-agent", "claude-code",
                    "--solver-model", "org/solver",
                    "--solver-k", "1",
                    "--triage-agent", "claude-code",
                    "--triage-model", "org/triage",
                    "--harden-rounds", "1",
                    "--attempts", "1",
                    "--stress", "0",
                    "--min-mutants", "0",
                    "--n-concurrent", "1",
                    "--no-ledger",
                    "--jobs-dir", str(tmp_path / "jobs"),
                ],
            )
        assert res.exit_code == 0, res.output
        assert seen_roles == ["author 'w1'", "author 'w2'", "scout 'sc'", "solver", "triage"]
        assert sorted(hardened) == [
            ("w1-gs-1", "claude-code", "org/m1", None),
            ("w2-gs-2", "codex", "org/m2", {"reasoning_effort": "xhigh"}),
        ]
        g2 = json.loads((out / "w2-gs-2-rev" / "generation.json").read_text(encoding="utf-8"))
        assert g2["writer"]["alias"] == "w2"
        assert g2["writer"]["kwargs"] == {"reasoning_effort": "xhigh"}
        assert len(g2["scout_rounds"]) == 2
        assert g2["hardening"]["rounds"] == 1
        assert "Writers: w1 kept=1 dropped=0, w2 kept=1 dropped=0" in res.output
