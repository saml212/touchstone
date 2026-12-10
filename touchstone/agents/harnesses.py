"""Harness CLI, credential, and backend detection plus model-to-harness selection.

Never reads credential file contents and never returns or prints environment variable values.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from harbor.agents.agent_auth_resolution import PROVIDERS, provider_aliases
from harbor.utils.env import parse_bool_env_value

from ..backends import local as local_backend
from ..backends.base import CommandRunner, env_with_docker_host, normalize_arch
from ..backends.harbor import ec2_instance_arch
from ..settings import Settings, load_settings
from . import AGENT_ALIASES, agent_config, validate_agent_options
from .auth import (
    CHATGPT_TOKEN_DIR_ENV,
    CLAUDE_CODE_OAUTH_TOKEN_ENV,
    CODEX_AUTH_JSON_PATH_ENV,
    CODEX_FORCE_AUTH_JSON_ENV,
    chatgpt_auth_file_path,
    check_agent_credentials,
    codex_auth_file_path,
    gemini_oauth_file_path,
    is_chatgpt_model,
    require_auth_file,
)

WhichFn = Callable[[str], str | None]

DOCKER_ONLY_HARNESSES = frozenset({"agy-host"})
DOCKER_BACKENDS = frozenset({"local", "ssh", "docker"})
MODELLESS_AGENTS = frozenset({"oracle", "nop", "agy-host"})

_CLAUDE_ENV_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("ANTHROPIC_API_KEY", "Anthropic API key (ANTHROPIC_API_KEY)"),
    ("ANTHROPIC_AUTH_TOKEN", "Anthropic auth token (ANTHROPIC_AUTH_TOKEN)"),
    (CLAUDE_CODE_OAUTH_TOKEN_ENV, f"Claude Code OAuth ({CLAUDE_CODE_OAUTH_TOKEN_ENV})"),
    ("ANTHROPIC_BASE_URL", "Custom Anthropic endpoint (ANTHROPIC_BASE_URL)"),
)
_CLAUDE_CLOUD_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("CLAUDE_CODE_USE_BEDROCK", "AWS Bedrock (CLAUDE_CODE_USE_BEDROCK)"),
    ("CLAUDE_CODE_USE_VERTEX", "Google Vertex AI (CLAUDE_CODE_USE_VERTEX)"),
    ("CLAUDE_CODE_USE_FOUNDRY", "Azure Foundry (CLAUDE_CODE_USE_FOUNDRY)"),
)
_CODEX_ENV_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "OpenAI API key (OPENAI_API_KEY)"),
    ("CODEX_API_KEY", "Codex API key (CODEX_API_KEY)"),
    ("OPENAI_BASE_URL", "Custom OpenAI endpoint (OPENAI_BASE_URL)"),
)
_GEMINI_ENV_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("GEMINI_API_KEY", "Gemini API key (GEMINI_API_KEY)"),
    ("GOOGLE_API_KEY", "Google API key (GOOGLE_API_KEY)"),
    ("GOOGLE_GENERATIVE_AI_API_KEY", "Google GenAI key (GOOGLE_GENERATIVE_AI_API_KEY)"),
    ("GOOGLE_APPLICATION_CREDENTIALS", "Google Cloud credentials (GOOGLE_APPLICATION_CREDENTIALS)"),
    ("GOOGLE_GEMINI_BASE_URL", "Custom Gemini endpoint (GOOGLE_GEMINI_BASE_URL)"),
)
_BARE_MODEL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("codex", "openai"),
    ("gemini", "gemini"),
    ("grok", "xai"),
    ("deepseek", "deepseek"),
    ("mistral", "mistral"),
    ("codestral", "mistral"),
)
_NATIVE_HARNESS_FOR_PROVIDER: dict[str, str] = {
    "anthropic": "claude-code",
    "openai": "codex",
    "gemini": "gemini-cli",
}


@dataclass(frozen=True)
class HarnessInfo:
    """Detected availability and credential presence for one agent harness."""

    name: str
    cli: str | None
    installed: bool
    credentials_present: bool
    providers: tuple[str, ...] = ()
    accounts: tuple[str, ...] = ()
    backends: str = "any"
    missing: str = ""
    setup_step: str = ""

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["providers"] = list(self.providers)
        doc["accounts"] = list(self.accounts)
        if not self.missing:
            doc.pop("missing")
        if not self.setup_step:
            doc.pop("setup_step")
        return doc


@dataclass(frozen=True)
class BackendInfo:
    """Detected active execution backend and capacity information."""

    name: str
    usable: bool | None
    arch: str | None = None
    cpus: int | None = None
    memory_gb: float | None = None
    disk_free_gb: float | None = None
    size: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DetectedEnvironment:
    """Snapshot of detected backend capacity and available agent harnesses."""

    backend: BackendInfo
    harnesses: tuple[HarnessInfo, ...]

    def harness(self, name: str) -> HarnessInfo | None:
        return next((h for h in self.harnesses if h.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend.to_dict(),
            "harnesses": [h.to_dict() for h in self.harnesses],
        }


@dataclass(frozen=True)
class ResolvedModel:
    """Resolved harness, canonical model name, reason, and account description."""

    agent: str
    model: str | None
    reason: str
    account: str
    credentials_present: bool
    kwargs: Mapping[str, Any] = field(default_factory=dict)


def _has_env(env: Mapping[str, str], name: str) -> bool:
    return bool((env.get(name) or "").strip())


def _bool_env(env: Mapping[str, str], name: str) -> bool:
    try:
        return parse_bool_env_value(env.get(name), name=name, default=False)
    except ValueError:
        return False


def _auth_file_present(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        require_auth_file(path, "")
        return True
    except ValueError:
        return False


def _find_cli(name: str, which: WhichFn, home: Path) -> bool:
    if which(name):
        return True
    return name == "agy" and (home / ".local" / "bin" / "agy").is_file()


def _claude_accounts(env: Mapping[str, str]) -> list[str]:
    accounts = [label for var, label in _CLAUDE_ENV_ACCOUNTS if _has_env(env, var)]
    accounts.extend(label for var, label in _CLAUDE_CLOUD_ACCOUNTS if _bool_env(env, var))
    return accounts


def _codex_accounts(env: Mapping[str, str], home: Path) -> list[str]:
    accounts: list[str] = []
    if _auth_file_present(codex_auth_file_path(env, home=home)):
        src = (
            CODEX_AUTH_JSON_PATH_ENV
            if _has_env(env, CODEX_AUTH_JSON_PATH_ENV)
            else CODEX_FORCE_AUTH_JSON_ENV
        )
        accounts.append(f"Codex subscription auth file ({src})")
    accounts.extend(label for var, label in _CODEX_ENV_ACCOUNTS if _has_env(env, var))
    return accounts


def _gemini_accounts(env: Mapping[str, str], home: Path) -> list[str]:
    accounts: list[str] = []
    try:
        oauth_path = gemini_oauth_file_path(env, home=home)
    except ValueError:
        oauth_path = None
    if _auth_file_present(oauth_path):
        accounts.append("Gemini OAuth credentials file")
    accounts.extend(label for var, label in _GEMINI_ENV_ACCOUNTS if _has_env(env, var))
    if _bool_env(env, "GOOGLE_GENAI_USE_VERTEXAI"):
        accounts.append("Google Vertex AI (GOOGLE_GENAI_USE_VERTEXAI)")
    return accounts


def _terminus_provider_accounts(env: Mapping[str, str], home: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    try:
        cgpt_path = chatgpt_auth_file_path(env, home=home)
    except ValueError:
        cgpt_path = None
    if _auth_file_present(cgpt_path):
        found["chatgpt"] = f"ChatGPT subscription ({CHATGPT_TOKEN_DIR_ENV} / auth.json)"
    for provider, spec in sorted(PROVIDERS.items()):
        for var in spec.api_key_candidate_names:
            if _has_env(env, var):
                found[provider] = f"{provider} API key ({var})"
                break
    return found


def _codex_missing_guidance(home: Path) -> tuple[str, str]:
    if _auth_file_present(home / ".codex" / "auth.json"):
        return (
            f"Found ChatGPT sign-in at ~/.codex/auth.json, but {CODEX_FORCE_AUTH_JSON_ENV}=1 "
            "is not set (and OPENAI_API_KEY is unset).",
            f"Run: export {CODEX_FORCE_AUTH_JSON_ENV}=1 (to use your ChatGPT sign-in) "
            "or export OPENAI_API_KEY=<key>.",
        )
    return (
        "No OPENAI_API_KEY/CODEX_API_KEY or ~/.codex/auth.json found.",
        "Run: export OPENAI_API_KEY=<key>, or sign in with 'codex login' and run: "
        f"export {CODEX_FORCE_AUTH_JSON_ENV}=1.",
    )


def _gemini_missing_guidance(home: Path) -> tuple[str, str]:
    if _auth_file_present(home / ".gemini" / "oauth_creds.json"):
        return (
            "Found Gemini OAuth credentials at ~/.gemini/oauth_creds.json, "
            "but GEMINI_FORCE_OAUTH=1 is not set (and GEMINI_API_KEY is unset).",
            "Run: export GEMINI_FORCE_OAUTH=1 or export GEMINI_API_KEY=<key>.",
        )
    return (
        "No GEMINI_API_KEY, GOOGLE_API_KEY, or Gemini OAuth credentials found.",
        "Run: export GEMINI_API_KEY=<key>.",
    )


def _harness_guidance(name: str, ready: bool, home: Path) -> tuple[str, str]:
    if ready:
        return "", ""
    if name == "codex":
        return _codex_missing_guidance(home)
    if name == "gemini-cli":
        return _gemini_missing_guidance(home)
    defaults = {
        "claude-code": (
            "No ANTHROPIC_API_KEY or Claude OAuth token is set.",
            "Run: export ANTHROPIC_API_KEY=<key> "
            f"(or export {CLAUDE_CODE_OAUTH_TOKEN_ENV}=<token>).",
        ),
        "agy-host": (
            "agy CLI is not installed on PATH or ~/.local/bin/agy.",
            "Install the agy CLI and sign in on this machine.",
        ),
        "terminus-2": (
            "No provider API key or ChatGPT subscription auth file is configured.",
            "Export a provider API key (for example ANTHROPIC_API_KEY or OPENAI_API_KEY) "
            "or sign in for ChatGPT auth.",
        ),
    }
    return defaults.get(name, ("", ""))


def detect_harnesses(
    environ: Mapping[str, str] | None = None,
    *,
    home: Path | None = None,
    which: WhichFn | None = None,
) -> tuple[HarnessInfo, ...]:
    """Detect locally installed harness CLIs and which have credentials present."""
    env = os.environ if environ is None else environ
    home_dir = Path.home() if home is None else home
    lookup = shutil.which if which is None else which

    claude_accts = _claude_accounts(env)
    codex_accts = _codex_accounts(env, home_dir)
    gemini_accts = _gemini_accounts(env, home_dir)
    agy_installed = _find_cli("agy", lookup, home_dir)
    term_map = _terminus_provider_accounts(env, home_dir)

    specs: tuple[tuple[str, str | None, bool, bool, tuple[str, ...], tuple[str, ...], str], ...] = (
        (
            "claude-code", "claude", _find_cli("claude", lookup, home_dir),
            bool(claude_accts), ("anthropic",) if claude_accts else (), tuple(claude_accts), "any",
        ),
        (
            "codex", "codex", _find_cli("codex", lookup, home_dir),
            bool(codex_accts), ("openai",) if codex_accts else (), tuple(codex_accts), "any",
        ),
        (
            "gemini-cli", "gemini", _find_cli("gemini", lookup, home_dir),
            bool(gemini_accts), ("gemini",) if gemini_accts else (), tuple(gemini_accts), "any",
        ),
        (
            "agy-host", "agy", agy_installed, agy_installed,
            ("gemini",) if agy_installed else (), ("Host agy login",) if agy_installed else (),
            "docker",
        ),
        (
            "terminus-2", None, True, bool(term_map),
            tuple(sorted(term_map)), tuple(term_map[p] for p in sorted(term_map)), "any",
        ),
    )
    return tuple(
        HarnessInfo(
            name, cli, installed, ready, providers, accounts, backends,
            *_harness_guidance(name, ready, home_dir),
        )
        for name, cli, installed, ready, providers, accounts, backends in specs
    )


def _disk_free_gb(cwd: Path) -> float | None:
    try:
        return round(shutil.disk_usage(cwd).free / (1024**3), 1)
    except OSError:
        return None


def _parse_positive_int(raw: str) -> int | None:
    try:
        val = int(raw.strip())
    except ValueError:
        return None
    return val if val > 0 else None


def _parse_docker_info(stdout: str) -> tuple[str | None, int | None, float | None]:
    line = stdout.strip().splitlines()[0] if stdout.strip() else ""
    if not line:
        return None, None, None
    parts = line.split("|")
    arch = normalize_arch(parts[0]) if parts[0].strip() else None
    cpus = _parse_positive_int(parts[1]) if len(parts) > 1 else None
    mem_bytes = _parse_positive_int(parts[2]) if len(parts) > 2 else None
    mem_gb = round(mem_bytes / (1024**3), 1) if mem_bytes is not None else None
    return arch, cpus, mem_gb


def _format_local_size(
    cpus: int | None, memory_gb: float | None, disk_free_gb: float | None
) -> str:
    parts = [
        *(f"{cpus} CPUs" for _ in (1,) if cpus is not None),
        *(f"{memory_gb:g} GB RAM" for _ in (1,) if memory_gb is not None),
        *(f"{disk_free_gb:g} GB free disk" for _ in (1,) if disk_free_gb is not None),
    ]
    return ", ".join(parts)


def _detect_local_backend(
    settings: Settings,
    *,
    runner: CommandRunner | None,
    environ: Mapping[str, str] | None,
    disk_free_gb: float | None,
) -> BackendInfo:
    env = env_with_docker_host(settings.options_for("local").get("docker_host"), environ)
    active_runner = local_backend.run_subprocess if runner is None else runner
    res = active_runner(
        ["docker", "info", "--format", "{{.OSType}}/{{.Architecture}}|{{.NCPU}}|{{.MemTotal}}"],
        env=env,
        timeout=5,
    )
    if res.returncode != 0 or not res.stdout.strip():
        detail = (res.stderr or res.stdout).strip() or f"exit {res.returncode}"
        return BackendInfo(
            "local", False, disk_free_gb=disk_free_gb,
            size=_format_local_size(None, None, disk_free_gb),
            detail=f"Local Docker daemon not reachable: {detail}",
        )
    arch, cpus, memory_gb = _parse_docker_info(res.stdout)
    return BackendInfo(
        "local", True, arch=arch, cpus=cpus, memory_gb=memory_gb,
        disk_free_gb=disk_free_gb, size=_format_local_size(cpus, memory_gb, disk_free_gb),
    )


def _detect_remote_backend(
    active: str, opts: Mapping[str, Any], disk_free: float | None
) -> BackendInfo:
    if active == "ssh":
        host = str(opts.get("host") or "").strip()
        return BackendInfo(
            "ssh", None, disk_free_gb=disk_free,
            size=f"remote ssh host ({host})" if host else "remote ssh host",
            detail="Run touchstone check --json to verify the remote Docker host.",
        )
    if active == "ec2":
        itype = str(opts.get("instance_type") or "m7i-flex.large")
        return BackendInfo(
            "ec2", None, arch=ec2_instance_arch(itype), disk_free_gb=disk_free,
            size=f"ec2 {itype}",
            detail="Run touchstone check --json to verify AWS credentials and EC2.",
        )
    return BackendInfo(
        active, None, disk_free_gb=disk_free, size=f"harbor {active} backend",
        detail="Run touchstone check --json to verify this backend.",
    )


def detect_backend(
    settings: Settings | None = None,
    *,
    backend: str | None = None,
    runner: CommandRunner | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> BackendInfo:
    """Detect the active backend and its reported machine size without starting jobs."""
    base_dir = Path.cwd() if cwd is None else cwd
    resolved = (
        load_settings(backend=backend, env=environ, cwd=base_dir) if settings is None else settings
    )
    active = backend.strip() if backend and backend.strip() else resolved.backend
    disk_free = _disk_free_gb(base_dir)
    if active == "local":
        return _detect_local_backend(
            resolved, runner=runner, environ=environ, disk_free_gb=disk_free
        )
    return _detect_remote_backend(active, resolved.options_for(active), disk_free)


def detect_environment(
    *,
    backend: str | None = None,
    settings: Settings | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    which: WhichFn | None = None,
    runner: CommandRunner | None = None,
    cwd: Path | None = None,
) -> DetectedEnvironment:
    """Detect both backend capacity and available agent harnesses."""
    return DetectedEnvironment(
        backend=detect_backend(
            settings, backend=backend, runner=runner, environ=environ, cwd=cwd
        ),
        harnesses=detect_harnesses(environ=environ, home=home, which=which),
    )


def infer_model_provider(model: str) -> tuple[str | None, str, bool]:
    """Return ``(provider, canonical_model, had_prefix)`` for a model string."""
    cleaned = model.strip()
    if "/" in cleaned:
        raw_provider, rest = cleaned.split("/", 1)
        lowered = raw_provider.strip().lower()
        if lowered == "chatgpt":
            return "chatgpt", cleaned, True
        canonical_provider = provider_aliases().get(lowered, lowered)
        if canonical_provider in PROVIDERS:
            return canonical_provider, f"{canonical_provider}/{rest.strip()}", True
        return lowered, cleaned, True
    lowered = cleaned.lower()
    for prefix, provider in _BARE_MODEL_PREFIXES:
        if lowered.startswith(prefix):
            return provider, f"{provider}/{cleaned}", False
    return None, cleaned, False


def _normalize_agent_model(agent: str, model: str | None) -> str | None:
    if not model:
        return None
    if agent == "agy-host":
        return model.split("/", 1)[1] if model.startswith(("gemini/", "google/")) else model
    return infer_model_provider(model)[1]


def _missing_creds_hint(provider: str | None, model: str) -> str:
    hints = {
        "chatgpt": (
            f"Sign in once for ChatGPT subscription auth or set {CHATGPT_TOKEN_DIR_ENV} "
            "to a directory containing auth.json."
        ),
        "anthropic": (
            "Set ANTHROPIC_API_KEY (for claude-code or terminus-2) "
            f"or {CLAUDE_CODE_OAUTH_TOKEN_ENV} (for claude-code)."
        ),
        "openai": (
            f"Set OPENAI_API_KEY (for codex or terminus-2), {CODEX_FORCE_AUTH_JSON_ENV}=1 "
            "(for codex), or use chatgpt/<model> with ChatGPT subscription auth on terminus-2."
        ),
        "gemini": (
            "Set GEMINI_API_KEY (for gemini-cli or terminus-2), "
            "or install the agy CLI for local/ssh Docker runs."
        ),
    }
    if provider in hints:
        return hints[provider]
    spec = PROVIDERS.get(provider or "")
    if spec and spec.api_key_candidate_names:
        return f"Set {' or '.join(spec.api_key_candidate_names)} to run {model} with terminus-2."
    return f"Specify a provider prefix (provider/model) or explicit harness:model for {model}."


def _account_for_provider(harness: HarnessInfo | None, provider: str | None) -> str:
    if harness is None or not harness.accounts:
        return "Credentials missing"
    if harness.name != "terminus-2" or not provider:
        return harness.accounts[0]
    for acct in harness.accounts:
        if acct.lower().startswith(provider.lower()):
            return acct
    return harness.accounts[0]


def _pick_native_or_terminus(
    provider: str, canonical_model: str, detected: DetectedEnvironment
) -> ResolvedModel | None:
    native_name = _NATIVE_HARNESS_FOR_PROVIDER.get(provider)
    native = detected.harness(native_name) if native_name else None
    term = detected.harness("terminus-2")

    if native and native.installed and native.credentials_present:
        return ResolvedModel(
            native.name, canonical_model,
            f"{native.cli} CLI is installed and {provider} credentials are present.",
            _account_for_provider(native, provider), True,
        )
    if term and provider in term.providers:
        return ResolvedModel(
            "terminus-2", canonical_model,
            f"Built-in terminus-2 has {provider} credentials present.",
            _account_for_provider(term, provider), True,
        )
    if native and native.credentials_present:
        return ResolvedModel(
            native.name, canonical_model,
            f"{native.name} credentials are present (Harbor runs it in-container).",
            _account_for_provider(native, provider), True,
        )
    return None


def _pick_agy_fallback(raw_model: str, detected: DetectedEnvironment) -> ResolvedModel | None:
    agy = detected.harness("agy-host")
    if agy is None or not agy.installed or detected.backend.name not in DOCKER_BACKENDS:
        return None
    bare = raw_model.split("/", 1)[1] if "/" in raw_model else raw_model.strip()
    return ResolvedModel(
        "agy-host", bare, "agy CLI is installed for host-side Docker runs.", "Host agy login", True
    )


def _pick_fallback_harness(
    provider: str | None, raw_model: str, had_prefix: bool, detected: DetectedEnvironment
) -> ResolvedModel | None:
    term = detected.harness("terminus-2")
    if provider == "openai" and not had_prefix and term and "chatgpt" in term.providers:
        return ResolvedModel(
            "terminus-2", f"chatgpt/{raw_model.strip()}",
            "ChatGPT subscription auth is present (terminus-2 supports chatgpt/* models).",
            _account_for_provider(term, "chatgpt"), True,
        )
    return _pick_agy_fallback(raw_model, detected) if provider == "gemini" else None


def _validate_backend_compat(agent: str, backend_name: str) -> None:
    if agent in DOCKER_ONLY_HARNESSES and backend_name not in DOCKER_BACKENDS:
        raise ValueError(
            f"Harness {agent!r} requires a Docker backend ('local' or 'ssh') and cannot run on "
            f"{backend_name!r}."
        )


def _split_explicit_harness(raw: str) -> tuple[str | None, str | None]:
    if ":" not in raw:
        is_known = raw in MODELLESS_AGENTS or raw in AGENT_ALIASES
        return (raw, None) if is_known else (None, raw)
    parts = raw.split(":")
    if "." in parts[0] and parts[1].isidentifier():
        return f"{parts[0].strip()}:{parts[1].strip()}", ":".join(parts[2:]).strip() or None
    return parts[0].strip(), ":".join(parts[1:]).strip() or None


def _account_label_for_ready(
    agent: str, model: str | None, harnesses: Mapping[str, HarnessInfo]
) -> str:
    if agent in {"claude-code", "codex", "gemini-cli"} and harnesses[agent].accounts:
        return harnesses[agent].accounts[0]
    if agent in {"terminus-2", "terminus-2-realism"}:
        provider = "chatgpt" if is_chatgpt_model(model) else infer_model_provider(model or "")[0]
        if provider and provider in harnesses["terminus-2"].providers:
            return _account_for_provider(harnesses["terminus-2"], provider)
    return f"Configured credentials for {agent}"


def describe_account(
    agent: str,
    model: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    which: WhichFn | None = None,
) -> tuple[str, bool]:
    """Return ``(account_label, credentials_present)`` without reading or leaking secrets."""
    if agent in {"oracle", "nop"}:
        return "Built-in control agent (no model account)", True
    env = os.environ if environ is None else environ
    home_dir = Path.home() if home is None else home
    lookup = shutil.which if which is None else which
    if agent == "agy-host":
        if _find_cli("agy", lookup, home_dir):
            return "Host agy login", True
        return "agy CLI not found on PATH or ~/.local/bin/agy", False
    try:
        check_agent_credentials(agent_config(agent, model), environ=env, home=home_dir)
    except ValueError as exc:
        return f"Credentials missing ({exc})", False
    harnesses = {h.name: h for h in detect_harnesses(env, home=home_dir, which=lookup)}
    return _account_label_for_ready(agent, model, harnesses), True


def _resolve_override(
    agent: str,
    model: str | None,
    detected: DetectedEnvironment,
    *,
    kwargs: Mapping[str, Any] | None,
    environ: Mapping[str, str] | None,
    home: Path | None,
    which: WhichFn | None,
) -> ResolvedModel:
    _validate_backend_compat(agent, detected.backend.name)
    norm_model = _normalize_agent_model(agent, model)
    cfg = agent_config(agent, norm_model, kwargs=kwargs or None)
    if not cfg.model_name and cfg.import_path is None and agent not in MODELLESS_AGENTS:
        raise ValueError(f"Harness {agent!r} requires a model (e.g. {agent}:provider/model).")
    validate_agent_options(cfg)
    account, present = describe_account(
        agent, norm_model, environ=environ, home=home, which=which
    )
    if not present:
        raise ValueError(f"Harness {agent!r} cannot run {norm_model or agent}: {account}")
    return ResolvedModel(
        agent, norm_model, f"Explicit harness override ({agent}).", account, True,
        dict(kwargs or {}),
    )


def _no_harness_error(raw: str, provider: str, detected: DetectedEnvironment) -> ValueError:
    extra = ""
    agy = detected.harness("agy-host")
    non_docker = detected.backend.name not in DOCKER_BACKENDS
    if provider == "gemini" and agy and agy.installed and non_docker:
        extra = (
            f" (agy-host is installed but only runs on local/ssh Docker, "
            f"not {detected.backend.name!r})"
        )
    return ValueError(
        f"No installed and signed-in harness can run {raw!r}{extra}. "
        f"{_missing_creds_hint(provider, raw)}"
    )


def choose_harness_for_model(
    model_or_spec: str,
    detected: DetectedEnvironment,
    *,
    override_harness: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    which: WhichFn | None = None,
) -> ResolvedModel:
    """Pick a signed-in harness for ``model_or_spec`` (or apply an explicit harness override)."""
    raw = model_or_spec.strip()
    if not raw:
        raise ValueError("Model name cannot be empty.")
    explicit_agent, extracted_model = _split_explicit_harness(raw)
    forced = (override_harness.strip() if override_harness else "") or explicit_agent
    if forced:
        return _resolve_override(
            forced, extracted_model, detected,
            kwargs=kwargs, environ=environ, home=home, which=which,
        )
    provider, canonical, had_prefix = infer_model_provider(raw)
    if provider is None:
        raise ValueError(
            f"Cannot infer provider for model {raw!r}. "
            "Use 'provider/model' (for example anthropic/claude-opus-5-5) or 'harness:model'."
        )
    chosen = _pick_native_or_terminus(provider, canonical, detected) or _pick_fallback_harness(
        provider, raw, had_prefix, detected
    )
    if chosen is not None:
        if kwargs:
            validate_agent_options(agent_config(chosen.agent, chosen.model, kwargs=kwargs))
            return replace(chosen, kwargs=dict(kwargs))
        return chosen
    raise _no_harness_error(raw, provider, detected)
