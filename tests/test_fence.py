# SPDX-License-Identifier: Apache-2.0
# Adapted from Harbor's generator tests to exercise the Touchstone package and CLI.
"""Stage 3: fencing a task."""

import json
import tomllib

import pytest
from fakes import ART, HOURS
from fakes import _task as _fenced_task

from touchstone.fence import fence
from touchstone.policy import MAX_WORDS


def _task(root, name, **files):
    """Unfenced task factory so Stage 3 tests verify fence() sets separate mode."""
    files.setdefault("task.toml", 'schema_version = "1.4"\n' + ART)
    return _fenced_task(root, name, **files)


class TestFence:
    def test_strips_student_image_and_keeps_verifier_image(self, tmp_path):
        dockerfile = "FROM python:3.13\nCOPY db.json /app/db.json\n"
        task = _task(
            tmp_path,
            "t",
            **{
                "environment/Dockerfile": dockerfile,
                "environment/db.json": "{}",
                "environment/docker-compose.yaml": "services: {}\n",
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + "\n[verifier]\ntimeout_sec = 120.0",
            },
        )
        fence(task, ["/app/db.json", "/opt/it's"])
        assert (task / "tests" / "Dockerfile").read_text() == (
            dockerfile + "\nRUN mkdir -p -- '/tmp'\nCOPY --chmod=700 . /tests/\n"
        )
        assert (task / "tests" / "db.json").exists()
        assert (task / "tests" / "test.sh").exists()
        assert not (task / "tests" / "docker-compose.yaml").exists()
        assert (task / "environment" / "Dockerfile").read_text() == (
            dockerfile + "\nRUN rm -rf -- '/app/db.json' '/opt/it'\\''s'\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"] == {"timeout_sec": 120.0, "environment_mode": "separate"}

    def test_strips_as_root_and_restores_the_image_user(self, tmp_path):
        task = _task(
            tmp_path, "t", **{"environment/Dockerfile": "FROM x\nUSER app\nCMD true\n"}
        )
        fence(task, ["/srv/data"])
        assert (
            (task / "environment" / "Dockerfile")
            .read_text()
            .endswith("\nUSER root\nRUN rm -rf -- '/srv/data'\nUSER app\n")
        )

    def test_fences_a_snapshot_task_without_internals(self, tmp_path):
        task = _task(tmp_path, "t")
        before = (task / "environment" / "Dockerfile").read_text()
        fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == before
        assert (task / "tests" / "Dockerfile").read_text() == (
            before + "\nRUN mkdir -p -- '/tmp'\nCOPY --chmod=700 . /tests/\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["environment_mode"] == "separate"

    @pytest.mark.parametrize(
        "artifacts, want_mkdir",
        [
            ('artifacts = [{ source = "/app/project" }]\n', "RUN mkdir -p -- '/app'\n"),
            (
                'artifacts = [{ source = "/app/project", service = "main" }]\n',
                "RUN mkdir -p -- '/app'\n",
            ),
            (
                'artifacts = ["/app/project", "/etc/app.conf"]\n',
                "RUN mkdir -p -- '/app' '/etc'\n",
            ),
        ],
    )
    def test_grades_the_code_shape_in_a_fresh_container(self, tmp_path, artifacts, want_mkdir):
        task = _task(
            tmp_path,
            "t",
            **{"task.toml": 'schema_version = "1.4"\n' + artifacts + HOURS},
        )
        before = (task / "environment" / "Dockerfile").read_text()
        fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == before
        assert (task / "tests" / "Dockerfile").read_text() == (
            before + "\n" + want_mkdir + "COPY --chmod=700 . /tests/\n"
        )
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["environment_mode"] == "separate"
        assert cfg["agent"]["timeout_sec"] == 1800.0

    @pytest.mark.parametrize(
        "hours",
        ["", "metadata = { expert_time_estimate_hours = 0 }\n",
         'metadata = { expert_time_estimate_hours = "four" }\n',
         "metadata = { expert_time_estimate_hours = true }\n",
         "metadata = { difficulty = 3 }\n"],
    )
    def test_refuses_a_task_without_an_expert_time_estimate(self, tmp_path, hours):
        toml_text = 'schema_version = "1.4"\nartifacts = ["/app"]\n' + hours
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="expert_time_estimate_hours"):
            fence(task, [])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()

    def test_refuses_an_instruction_that_spells_out_a_checklist(self, tmp_path):
        assert MAX_WORDS == 450
        long = " ".join(["word"] * (MAX_WORDS + 1))
        task = _task(tmp_path, "t", **{"instruction.md": long})
        with pytest.raises(
            ValueError, match=f"{MAX_WORDS + 1} words; a request is at most {MAX_WORDS}"
        ):
            fence(task, [], True)
        assert not (task / "tests" / "Dockerfile").exists()

    def test_keeps_an_instruction_at_the_word_limit(self, tmp_path):
        task = _task(tmp_path, "t", **{"instruction.md": "word " * MAX_WORDS})
        fence(task, [], True)
        assert (task / "tests" / "Dockerfile").exists()

    def test_keeps_the_expert_time_estimate_in_task_toml(self, tmp_path):
        toml_text = (
            'schema_version = "1.4"\nartifacts = ["/app"]\n'
            "[metadata]\nexpert_time_estimate_hours = 3.5\n"
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        fence(task, [])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["metadata"] == {"expert_time_estimate_hours": 3.5}

    @pytest.mark.parametrize(
        "artifacts",
        [
            "",
            'artifacts = [{ source = "/" }]\n',
            'artifacts = [{ source = "app/project" }]\n',
            'artifacts = [{ source = "/logs/verifier" }]\n',
            'artifacts = [{ source = "/tests/out" }]\n',
            'artifacts = [{ source = "/app" }, { source = "/logs/agent/x" }]\n',
        ],
    )
    def test_refuses_a_code_shape_task_without_workspace_paths(
        self, tmp_path, artifacts
    ):
        toml_text = 'schema_version = "1.4"\n' + artifacts
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="fresh container"):
            fence(task, [])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()

    def test_normalizes_a_collect_table_without_internals(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + '\n[verifier.collect]\nservice = "svc"\ncommand = "true"\n'
            },
        )
        fence(task, [])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["collect"] == [{"service": "svc", "command": "true"}]
        assert cfg["verifier"]["environment_mode"] == "separate"

    def test_sets_the_mode_in_an_inline_verifier_table_and_keeps_the_rest(
        self, tmp_path
    ):
        collect_cmd = (
            "rm -f /tmp/state.json && echo '{\"a\": 1}' > /tmp/state.json"
        )
        toml_text = (
            'schema_version = "1.4"\n'
            + ART
            + "verifier = { timeout_sec = 1, collect = [{ service = 'svc', "
            + f'command = {json.dumps(collect_cmd)} }}] }}\n'
            + '[[environment.mcp_servers]]\nname = "m"\ntransport = "streamable-http"\n'
            + 'url = "http://svc:8000/mcp"\n'
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        want = tomllib.loads(toml_text)
        fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg.pop("agent") == {"timeout_sec": 1800.0}
        assert cfg["verifier"].pop("environment_mode") == "separate"
        assert cfg == want

    @pytest.mark.parametrize(
        "extra, match",
        [
            ('[verifier.environment]\ndocker_image = "x"\n', "bypass the fence"),
            ("[verifier\n", "does not parse"),
        ],
    )
    def test_leaves_the_task_untouched_when_it_refuses(self, tmp_path, extra, match):
        toml_text = 'schema_version = "1.4"\n' + ART + extra
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match=match):
            fence(task, ["/opt/x"])
        assert (task / "task.toml").read_text() == toml_text
        assert not (task / "tests" / "Dockerfile").exists()
        assert "rm -rf" not in (task / "environment" / "Dockerfile").read_text()

    def test_a_service_task_without_a_snapshot_is_refused(self, tmp_path):
        toml_text = 'schema_version = "1.4"\n'
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="cannot touch"):
            fence(task, [], True)
        assert (task / "task.toml").read_text() == toml_text

    def test_a_service_task_cannot_be_graded_on_the_students_own_files(self, tmp_path):
        toml_text = (
            'schema_version = "1.4"\nartifacts = [{ source = "/app/project" }]\n' + HOURS
        )
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        with pytest.raises(ValueError, match="cannot touch"):
            fence(task, [], True)
        fence(task, [])  # the same task is fine as the code shape

    @pytest.mark.parametrize("named", ["/opt/x/rules.md", "/privileged/material"])
    def test_refuses_an_instruction_naming_what_the_student_lacks(
        self, tmp_path, named
    ):
        task = _task(tmp_path, "t", **{"instruction.md": f"read {named} first"})
        with pytest.raises(ValueError, match="will not have"):
            fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    def test_deletes_the_setup_script_from_a_code_shape_image(self, tmp_path):
        dockerfile = "FROM x\nUSER app\nCOPY setup.sh /setup.sh\nRUN bash /setup.sh\n"
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\nartifacts = ["/app"]\n' + HOURS,
                "environment/Dockerfile": dockerfile,
                "environment/setup.sh": "sed -i s/a/b/ /app/f.py\n",
            },
        )
        fence(task, [])
        assert (task / "environment" / "Dockerfile").read_text() == (
            dockerfile + "\nUSER root\nRUN rm -rf -- '/setup.sh'\nUSER app\n"
        )
        # The verifier image keeps the arranged situation, switches to root for root-only
        # /tests (700), and omits mkdir when the only artifact parent is /.
        assert (task / "tests" / "Dockerfile").read_text() == (
            dockerfile + "\nUSER root\nCOPY --chmod=700 . /tests/\n"
        )
        assert (task / "tests" / "setup.sh").exists()

    def test_deletes_the_setup_script_with_the_internals(self, tmp_path):
        task = _task(tmp_path, "t", **{"environment/setup.sh": "true\n"})
        fence(task, ["/opt/x"])
        assert (
            (task / "environment" / "Dockerfile")
            .read_text()
            .endswith("RUN rm -rf -- '/opt/x' '/setup.sh'\n")
        )
        assert "rm -rf" not in (task / "tests" / "Dockerfile").read_text()

    @pytest.mark.parametrize(
        "artifacts",
        [
            "",
            'artifacts = [{ source = "/logs/agent/state.json", service = "svc" }]\n',
            'artifacts = [{ source = "/tmp/state.json" }]\n',
            'artifacts = [{ source = "/tmp/state.json", service = "main" }]\n',
            'artifacts = ["/tmp/state.json"]\n',
        ],
    )
    def test_refuses_snapshots_the_student_can_touch(self, tmp_path, artifacts):
        task = _task(
            tmp_path, "t", **{"task.toml": 'schema_version = "1.4"\n' + artifacts}
        )
        with pytest.raises(ValueError, match="cannot touch"):
            fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    @pytest.mark.parametrize(
        "compose, test",
        [
            (
                "services:\n  svc:\n    volumes:\n"
                "      - ${HOST_AGENT_LOGS_PATH}:/tmp\n",
                "cat /tmp/state.json\n",
            ),
            (
                "services:\n  svc:\n    volumes:\n"
                "      - type: bind\n        source: ./x\n        target: /tmp/\n",
                "cat /tmp/state.json\n",
            ),
            ("services:\n  svc:\n    volumes_from: [main]\n", "cat /tmp/state.json\n"),
            ("services:\n  svc: {}\n", "cat /logs/agent/state.json\n"),
            ("services:\n  svc: {}\n", "cat /logs/artifacts/state.json\n"),
            ("services:\n  svc: {}\n", "echo 1\n"),
        ],
    )
    def test_refuses_mounted_or_unread_snapshots(self, tmp_path, compose, test):
        task = _task(
            tmp_path,
            "t",
            **{"environment/docker-compose.yaml": compose, "tests/test.sh": test},
        )
        with pytest.raises(ValueError, match="cannot touch"):
            fence(task, ["/opt/x"])

    def test_accepts_the_artifacts_table_form_and_a_private_sidecar_path(
        self, tmp_path
    ):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": (
                    'schema_version = "1.4"\n' + HOURS + ""
                    '[[artifacts]]\nsource = "/var/x/state.json"\nservice = "svc"\n'
                ),
                "environment/docker-compose.yaml": (
                    "services:\n  svc:\n    volumes:\n      - ./data:/data\n"
                ),
                "tests/test.sh": "cat /var/x/state.json\n",
            },
        )
        fence(task, ["/opt/x"])
        assert (task / "tests" / "Dockerfile").exists()

    def test_normalizes_a_collect_table_into_the_list(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + '[verifier.collect]\nservice = "svc"\ncommand = "true"\n'
            },
        )
        fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["verifier"]["collect"] == [{"service": "svc", "command": "true"}]
        assert cfg["verifier"]["environment_mode"] == "separate"

    def test_refuses_a_task_toml_harbor_would_not_load(self, tmp_path):
        task = _task(
            tmp_path,
            "t",
            **{
                "task.toml": 'schema_version = "1.4"\n'
                + ART
                + "[agent]\ntimeout_sec = 'x'\n"
            },
        )
        with pytest.raises(ValueError, match="valid Harbor task config"):
            fence(task, ["/opt/x"])
        assert not (task / "tests" / "Dockerfile").exists()

    @pytest.mark.parametrize(
        "toml_text, want",
        [
            ('schema_version = "1.4"\n' + ART, 1800.0),
            ('schema_version = "1.4"\n' + ART + "[agent]\nmax_steps = 5\n", 1800.0),
            # A teacher may lengthen the student's time but not cut it below the floor.
            (
                'schema_version = "1.4"\n' + ART + "[agent]\ntimeout_sec = 300.0\n",
                1800.0,
            ),
            (
                'schema_version = "1.4"\n' + ART + "[agent]\ntimeout_sec = 5400.0\n",
                5400.0,
            ),
        ],
    )
    def test_gives_the_student_an_agent_timeout(self, tmp_path, toml_text, want):
        task = _task(tmp_path, "t", **{"task.toml": toml_text})
        fence(task, ["/opt/x"])
        cfg = tomllib.loads((task / "task.toml").read_text())
        assert cfg["agent"]["timeout_sec"] == want
        assert cfg["verifier"]["environment_mode"] == "separate"

    def test_honors_custom_max_words(self, tmp_path):
        task_150 = _task(tmp_path, "long", **{"instruction.md": "word " * 150})
        fence(task_150, [], True, max_words=200)
        assert (task_150 / "tests" / "Dockerfile").exists()

        task_60 = _task(tmp_path, "short", **{"instruction.md": "word " * 60})
        with pytest.raises(ValueError, match="60 words; a request is at most 50"):
            fence(task_60, [], True, max_words=50)
        assert not (task_60 / "tests" / "Dockerfile").exists()

        with pytest.raises(ValueError, match="max_words"):
            fence(task_60, [], True, max_words=0)

    def test_deduplicates_and_quotes_artifact_parents_and_switches_user_for_verifier(
        self, tmp_path
    ):
        dockerfile = "FROM python:3.13\nUSER app\n"
        toml_text = (
            'schema_version = "1.4"\n'
            + HOURS
            + "artifacts = [\n"
            + '  { source = "/tmp/grade/shop.json", service = "svc" },\n'
            + '  { source = "/tmp/grade/pg.json", service = "svc" },\n'
            + '  { source = "/var/it\'s/out.json", service = "svc" },\n'
            + "]\n"
        )
        task = _task(
            tmp_path,
            "t",
            **{
                "environment/Dockerfile": dockerfile,
                "task.toml": toml_text,
                "tests/test.sh": (
                    "cat /tmp/grade/shop.json /tmp/grade/pg.json /var/it's/out.json\n"
                ),
            },
        )
        fence(task, [], service=True)
        assert (task / "tests" / "Dockerfile").read_text() == (
            dockerfile
            + "\nUSER root\n"
            + "RUN mkdir -p -- '/tmp/grade' '/var/it'\\''s'\n"
            + "COPY --chmod=700 . /tests/\n"
        )
