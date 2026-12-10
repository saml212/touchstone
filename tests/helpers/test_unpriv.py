"""Tests for the POSIX unprivileged verifier runner helper (touchstone/helpers/unpriv.sh)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import _task

from touchstone.gate import _precheck_reasons
from touchstone.harness import UNPRIV

_SCRUBBED_VARS = (
    "LD_PRELOAD",
    "LD_AUDIT",
    "BASH_ENV",
    "ENV",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
    "NODE_OPTIONS",
    "PERL5OPT",
    "RUBYOPT",
    "GCONV_PATH",
    "CDPATH",
)


def _write_exec(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_fake_root_bin(
    tmp_path: Path,
    *,
    nobody_uid: str | None = "65534",
    nobody_gid: str | None = "65534",
    extra_bins: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """Create an isolated PATH simulating uid=0 with logged chown and chosen droppers."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    log_file = tmp_path / "calls.log"
    log_file.write_text("", encoding="utf-8")

    for tool in ("chmod", "find", "ls", "mkdir", "mktemp", "rm", "sed", "sh"):
        resolved = shutil.which(tool)
        assert resolved is not None, f"expected system tool {tool}"
        (fakebin / tool).symlink_to(resolved)

    if nobody_uid is None or nobody_gid is None:
        id_script = (
            "#!/bin/sh\n"
            'if [ "$#" -eq 1 ] && [ "$1" = "-u" ]; then echo 0; exit 0; fi\n'
            "exit 1\n"
        )
    else:
        id_script = (
            "#!/bin/sh\n"
            'if [ "$#" -eq 1 ] && [ "$1" = "-u" ]; then echo 0; exit 0; fi\n'
            f'if [ "$1" = "-u" ] && [ "$2" = "nobody" ]; then echo {nobody_uid}; exit 0; fi\n'
            f'if [ "$1" = "-g" ] && [ "$2" = "nobody" ]; then echo {nobody_gid}; exit 0; fi\n'
            "exit 1\n"
        )
    _write_exec(fakebin / "id", id_script)
    _write_exec(
        fakebin / "chown",
        f"#!/bin/sh\nprintf 'chown:%s\\n' \"$*\" >> '{log_file}'\nexit 0\n",
    )
    for name, body in (extra_bins or {}).items():
        _write_exec(fakebin / name, body)
    return fakebin, log_file


def _run_unpriv(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/sh", str(UNPRIV), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=30,
    )


def test_unpriv_syntax_size_and_hygiene() -> None:
    assert UNPRIV.is_file()
    text = UNPRIV.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh\n")
    assert len(text.splitlines()) < 120
    assert "reward.txt" not in text
    assert "reward.json" not in text
    for shell in ("sh", "bash"):
        res = subprocess.run([shell, "-n", str(UNPRIV)], capture_output=True, text=True)
        assert res.returncode == 0, f"{shell} -n failed: {res.stderr}"


def test_unpriv_runs_command_preserves_args_and_exit_code() -> None:
    help_res = _run_unpriv(["--help"])
    assert help_res.returncode == 0
    assert "Usage:" in help_res.stdout

    weird_args = ["hello world", "it's", '"quoted"', "$HOME", "-n", "line1\nline2"]
    res = _run_unpriv(
        [
            "--",
            sys.executable,
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            *weird_args,
        ]
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout) == weird_args

    fail_res = _run_unpriv(["--", sys.executable, "-c", "import sys; sys.exit(42)"])
    assert fail_res.returncode == 42


def test_unpriv_scrubs_hook_env_and_isolates_home_and_tmpdir() -> None:
    env = {**os.environ, "KEEP_ME": "present"}
    for key in _SCRUBBED_VARS:
        env[key] = "poison"

    probe = (
        "import json, os, pathlib, stat\n"
        "home = pathlib.Path(os.environ['HOME'])\n"
        "ro_dir = home / 'ro'\n"
        "ro_dir.mkdir()\n"
        "ro_file = ro_dir / 'locked'\n"
        "ro_file.write_text('x')\n"
        "ro_file.chmod(0o444)\n"
        "ro_dir.chmod(0o555)\n"
        "print(json.dumps({\n"
        "  'home': str(home),\n"
        "  'tmpdir': os.environ['TMPDIR'],\n"
        "  'mode': stat.S_IMODE(home.stat().st_mode),\n"
        "  'keep': os.environ.get('KEEP_ME'),\n"
        "  'no_pyc': os.environ.get('PYTHONDONTWRITEBYTECODE'),\n"
        "  'leaked': [k for k in "
        + repr(list(_SCRUBBED_VARS))
        + " if k in os.environ],\n"
        "}))\n"
    )
    res = _run_unpriv(["--", sys.executable, "-c", probe], env=env)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["leaked"] == []
    assert data["keep"] == "present"
    assert data["no_pyc"] == "1"
    assert data["home"] == data["tmpdir"]
    assert data["mode"] == 0o700
    assert not Path(data["home"]).exists()


def test_unpriv_cwd_and_option_validation(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    res = _run_unpriv(
        ["--cwd", str(work), "--", sys.executable, "-c", "import os; print(os.getcwd())"]
    )
    assert res.returncode == 0, res.stderr
    assert Path(res.stdout.strip()) == work.resolve()

    link = tmp_path / "link"
    link.symlink_to(work)
    for bad_args, expected in (
        ([], "missing COMMAND"),
        (["--bogus", "true"], "unknown option"),
        (["--cwd"], "missing argument"),
        (["--rw"], "missing argument"),
        (["--cwd", str(tmp_path / "missing"), "--", "true"], "directory not found"),
        (["--cwd", str(link), "--", "true"], "refusing symlink directory"),
        (["--rw", str(link), "--", "true"], "refusing symlink directory"),
        (["--rw", "/", "--", "true"], "refusing protected --rw path"),
        (["--rw", "/usr", "--", "true"], "refusing protected --rw path"),
        (["--rw", "/dev", "--", "true"], "refusing protected --rw path"),
        (["--rw", "bad\npath", "--", "true"], "invalid newline"),
    ):
        err = _run_unpriv(bad_args)
        assert err.returncode == 2, f"args={bad_args} got {err.returncode}: {err.stderr}"
        assert expected in err.stderr


def test_unpriv_root_setpriv_prefers_no_new_privs_and_falls_back(tmp_path: Path) -> None:
    # Case 1: setpriv supports --no-new-privs
    with_nnp = tmp_path / "with-nnp"
    with_nnp.mkdir()
    fakebin, log_file = _make_fake_root_bin(
        with_nnp,
        extra_bins={
            "setpriv": (
                "#!/bin/sh\n"
                f"printf 'setpriv:%s\\n' \"$*\" >> '{with_nnp / 'calls.log'}'\n"
                'while [ "$#" -gt 0 ]; do '
                'if [ "$1" = "--" ]; then shift; break; fi; shift; done\n'
                'exec "$@"\n'
            ),
        },
    )
    res = _run_unpriv(
        ["--", "/bin/sh", "-c", "printf ok"],
        env={"PATH": str(fakebin)},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == "ok"
    log_text = log_file.read_text(encoding="utf-8")
    expected = "setpriv:--reuid=65534 --regid=65534 --clear-groups --no-new-privs -- /bin/sh"
    assert expected in log_text

    # Case 2: setpriv rejects --no-new-privs and falls back cleanly
    sub = tmp_path / "no-nnp"
    sub.mkdir()
    fakebin2, log_file2 = _make_fake_root_bin(
        sub,
        extra_bins={
            "setpriv": (
                "#!/bin/sh\n"
                'for a in "$@"; do if [ "$a" = "--no-new-privs" ]; then exit 1; fi; done\n'
                f"printf 'setpriv:%s\\n' \"$*\" >> '{sub / 'calls.log'}'\n"
                'while [ "$#" -gt 0 ]; do '
                'if [ "$1" = "--" ]; then shift; break; fi; shift; done\n'
                'exec "$@"\n'
            ),
        },
    )
    res2 = _run_unpriv(
        ["--", "/bin/sh", "-c", "printf fallback"],
        env={"PATH": str(fakebin2)},
    )
    assert res2.returncode == 0, res2.stderr
    assert res2.stdout == "fallback"
    log2 = log_file2.read_text(encoding="utf-8")
    assert "setpriv:--reuid=65534 --regid=65534 --clear-groups -- /bin/sh" in log2


@pytest.mark.parametrize("tool", ["su-exec", "gosu"])
def test_unpriv_root_su_exec_and_gosu_fallbacks(tmp_path: Path, tool: str) -> None:
    fakebin, log_file = _make_fake_root_bin(
        tmp_path,
        extra_bins={
            tool: (
                "#!/bin/sh\n"
                f"printf '{tool}:%s\\n' \"$*\" >> '{tmp_path / 'calls.log'}'\n"
                "shift\n"
                'exec "$@"\n'
            ),
        },
    )
    res = _run_unpriv(["--", "/bin/sh", "-c", "printf ran"], env={"PATH": str(fakebin)})
    assert res.returncode == 0, res.stderr
    assert res.stdout == "ran"
    assert f"{tool}:65534:65534 /bin/sh -c printf ran" in log_file.read_text(encoding="utf-8")


def test_unpriv_root_python3_fallback_uses_isolated_mode(tmp_path: Path) -> None:
    cwd_dir = tmp_path / "student"
    cwd_dir.mkdir()
    # Student-planted os.py in cwd must never be imported by python3 -ISc.
    (cwd_dir / "os.py").write_text('raise RuntimeError("hijacked os.py")\n', encoding="utf-8")

    fakebin, log_file = _make_fake_root_bin(
        tmp_path,
        extra_bins={
            "python3": (
                "#!/bin/sh\n"
                f"printf 'py:%s|%s\\n' \"$1\" \"$3:$4\" >> '{tmp_path / 'calls.log'}'\n"
                'shift 4\nexec "$@"\n'
            ),
        },
    )
    res = _run_unpriv(
        ["--cwd", str(cwd_dir), "--", "/bin/sh", "-c", "printf ok"],
        env={"PATH": str(fakebin)},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == "ok"
    assert "py:-ISc|65534:65534" in log_file.read_text(encoding="utf-8")

    # Verify real python3 with -ISc ignores cwd/os.py completely.
    real_check = subprocess.run(
        [sys.executable, "-ISc", "import os, sys; print(os.getuid())"],
        cwd=cwd_dir,
        capture_output=True,
        text=True,
    )
    assert real_check.returncode == 0, real_check.stderr


def test_unpriv_root_chroot_and_su_fallbacks(tmp_path: Path) -> None:
    # GNU-style chroot --userspec
    sub1 = tmp_path / "chroot"
    sub1.mkdir()
    fakebin1, log1 = _make_fake_root_bin(
        sub1,
        extra_bins={
            "chroot": (
                "#!/bin/sh\n"
                f"printf 'chroot:%s\\n' \"$*\" >> '{sub1 / 'calls.log'}'\n"
                'shift 2\nexec "$@"\n'
            ),
        },
    )
    r1 = _run_unpriv(["--", "/bin/sh", "-c", "printf chroot-ok"], env={"PATH": str(fakebin1)})
    assert r1.returncode == 0, r1.stderr
    assert r1.stdout == "chroot-ok"
    assert "chroot:--userspec=65534:65534 / /bin/sh" in log1.read_text(encoding="utf-8")

    # BusyBox chroot (rejects --userspec) falls through to su; verify quoting and HOME/TMPDIR.
    sub2 = tmp_path / "su"
    sub2.mkdir()
    fakebin2, log2 = _make_fake_root_bin(
        sub2,
        extra_bins={
            "chroot": "#!/bin/sh\nexit 1\n",
            "su": (
                "#!/bin/sh\n"
                f"printf 'su:%s|%s\\n' \"$3\" \"$4\" >> '{sub2 / 'calls.log'}'\n"
                'HOME=/wrong /bin/sh -c "$5"\n'
            ),
        },
    )
    args = ["hello world", "it's", '"q"', "$HOME", "-n", "a\nb"]
    r2 = _run_unpriv(
        [
            "--",
            sys.executable,
            "-c",
            (
                "import json, os, sys; print(json.dumps("
                "{'argv': sys.argv[1:], 'home': os.environ['HOME'], 'tmp': os.environ['TMPDIR']}))"
            ),
            *args,
        ],
        env={"PATH": str(fakebin2)},
    )
    assert r2.returncode == 0, r2.stderr
    payload = json.loads(r2.stdout)
    assert payload["argv"] == args
    assert payload["home"] == payload["tmp"]
    assert payload["home"] != "/wrong"
    assert "su:nobody|-c" in log2.read_text(encoding="utf-8")


def test_unpriv_root_fails_closed_without_dropper_and_handles_uid0_nobody(tmp_path: Path) -> None:
    sentinel = tmp_path / "must-not-exist"
    sub1 = tmp_path / "nodrop"
    sub1.mkdir()
    fakebin1, _ = _make_fake_root_bin(sub1)
    r1 = _run_unpriv(
        ["--", "/bin/sh", "-c", f"touch '{sentinel}'"],
        env={"PATH": str(fakebin1)},
    )
    assert r1.returncode == 127
    assert "no privilege-dropping tool available" in r1.stderr
    assert not sentinel.exists()

    # If nobody resolves to UID 0, fall back to 65534:65534 and refuse su nobody.
    sub2 = tmp_path / "uid0"
    sub2.mkdir()
    fakebin2, log2 = _make_fake_root_bin(
        sub2,
        nobody_uid="0",
        nobody_gid="0",
        extra_bins={
            "gosu": (
                "#!/bin/sh\n"
                f"printf 'gosu:%s\\n' \"$1\" >> '{sub2 / 'calls.log'}'\n"
                "shift\n"
                'exec "$@"\n'
            ),
        },
    )
    r2 = _run_unpriv(["--", "/bin/sh", "-c", "printf safe"], env={"PATH": str(fakebin2)})
    assert r2.returncode == 0, r2.stderr
    assert r2.stdout == "safe"
    assert "gosu:65534:65534" in log2.read_text(encoding="utf-8")


def test_unpriv_root_rw_chowns_real_files_and_skips_symlinks(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    real_file = work / "sub" / "app.py"
    real_file.write_text("print(1)\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    evil_link = work / "evil_link"
    evil_link.symlink_to(outside)

    sub = tmp_path / "rw"
    sub.mkdir()
    fakebin, log_file = _make_fake_root_bin(
        sub,
        extra_bins={
            "gosu": "#!/bin/sh\nshift\nexec \"$@\"\n",
        },
    )
    res = _run_unpriv(
        ["--rw", str(work), "--", "/bin/sh", "-c", "printf ok"],
        env={"PATH": str(fakebin)},
    )
    assert res.returncode == 0, res.stderr
    chown_log = log_file.read_text(encoding="utf-8")
    assert f"chown:65534:65534 {work.resolve()}" in chown_log
    assert str(real_file.resolve()) in chown_log
    assert "evil_link" not in chown_log
    assert str(outside.resolve()) not in chown_log


def test_unpriv_copied_into_task_passes_prechecks_and_does_not_mask_missing_reward(
    tmp_path: Path,
) -> None:
    unpriv_src = UNPRIV.read_text(encoding="utf-8")

    good = _task(
        tmp_path,
        "good-unpriv",
        **{
            "tests/unpriv.sh": unpriv_src,
            "tests/test.sh": (
                "#!/bin/sh\n"
                "sh /tests/unpriv.sh -- /app/solve\n"
                "echo 1 > /logs/verifier/reward.txt\n"
            ),
        },
    )
    assert _precheck_reasons(good, None) == []

    rewardless = _task(
        tmp_path,
        "rewardless-unpriv",
        **{
            "tests/unpriv.sh": unpriv_src,
            "tests/test.sh": "#!/bin/sh\nsh /tests/unpriv.sh -- /app/solve\n",
        },
    )
    assert "tests/test.sh never references reward.txt or reward.json" in _precheck_reasons(
        rewardless, None
    )
