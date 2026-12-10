# Execution Backends and Ledger

Touchstone runs Harbor jobs through one backend. `touchstone.toml` (in the working directory or
at `TOUCHSTONE_CONFIG`) holds only `[backend]` and `[ledger]`.

Precedence: CLI flags (`--backend`, `--ledger` / `--no-ledger`) > env vars
(`TOUCHSTONE_BACKEND`, `TOUCHSTONE_LEDGER`) > `touchstone.toml` > defaults (`local`,
`sqlite:///.touchstone/ledger.db`).

## CLI flags

- `--backend NAME` selects `local`, `ssh`, or any Harbor environment type (`ec2`, `modal`,
  `podman`, ...). `--env-type TYPE` is a Harbor alias (`docker` maps to `local`; pass at most
  one).
- Startup validates credentials (skipping `oracle`, `nop`, and `agy-host`) and runs backend
  `preflight()` once (never in `inspect`).
- `--ledger URL` / `--no-ledger` configures deduplication (`sqlite:///...`, `s3://bucket/prefix`,
  or `off`). Reruns skip finished work (`(ledger hit)`); infra errors release leases without
  recording terminal failures.

## Backends

- **`local`**: Harbor's Docker environment on this machine (Linux Docker, Docker Desktop, or
  Colima). `[backend.local] docker_host` applies only when `DOCKER_HOST` is unset.
- **`ssh`** *(recommended for remote hosts and AWS at scale)*: Runs Harbor jobs over SSH on a
  long-lived remote Docker host—warm Docker layers, sub-second container starts, and no VM leak
  risk. Touchstone stages tasks and subscription auth files (`0600`, removed on exit), runs the
  matching Harbor version via `uvx`, forwards API keys over stdin, and pulls results back. Share
  an S3 ledger across hosts.
- **Harbor cloud and alternate engines (`ec2`, `modal`, `daytona`, `e2b`, `gke`, `podman`,
  `apple-container`, ...)**: Passes `[backend.<type>]` options through Harbor's validators and
  uploads host bind mounts (such as `/privileged/*`) read-only via `PrivilegedUploadEnvironment`.

## Agent authentication

Commands validate authoring, solver, target, and triage credentials before running any Harbor
job (skipping `oracle`, `nop`, and `agy-host`):

| Agent / model | Credentials | `local` | `ssh` | `ec2` / cloud |
|---|---|---|---|---|
| `terminus-2:chatgpt/<model>` | `$CHATGPT_TOKEN_DIR/auth.json` (default `~/.config/litellm/chatgpt/auth.json`) | Host-side | Staged `0600` | Host-side |
| `codex` | `OPENAI_API_KEY`/`CODEX_API_KEY`, or `CODEX_AUTH_JSON_PATH` / `CODEX_FORCE_AUTH_JSON=1` (`~/.codex/auth.json`) | Container upload | Stdin key or `0600` file | Container upload |
| `claude-code`, `gemini-cli`, `terminus-2` (Claude/Gemini) | `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN`, `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Host env | Stdin | Host env |
| `agy-host` | Host `agy` login | Supported | Remote `agy` + Docker | Unsupported |

Sign in interactively once for `chatgpt/*` models so headless runs fail fast instead of hanging
on device-code login. On `ssh`, auth files are staged in a `0700` per-run directory with mode
`0600`, exported via `CHATGPT_TOKEN_DIR` / `CODEX_AUTH_JSON_PATH`, and deleted on exit or error.

## Ephemeral `ec2` notes

Prefer long-lived EC2 hosts over `ssh` unless you need per-trial VM isolation:

- Separate verifier mode launches two VMs per trial (cold builds and boot latency).
- Ephemeral instances are tagged (`project=touchstone`, `touchstone:run=<id>`) and terminated on
  exit, error, or `Ctrl-C` (other workloads and `attach` hosts are untouched). Set
  `keep_instances = true` in `[backend.ec2]` to debug, and run a scheduled reaper on
  `project=touchstone` for `kill -9`.
- Pre-baking Docker (`bootstrap_docker = false`) avoids VM setup; ephemeral `ec2` defaults
  `start_timeout_multiplier = 8.0`. `launch_mode = "attach"` requires `--n-concurrent 1`.

## Configuration examples

### Local Docker (Linux or macOS Colima)

```toml
[backend]
active = "local"

[backend.local]
# Optional on Linux or default Docker sockets; used only when $DOCKER_HOST is unset.
docker_host = "unix:///path/to/.colima/default/docker.sock"
delete = true

[ledger]
url = "sqlite:///.touchstone/ledger.db"
```

### Remote Docker host over SSH

Remote host needs OpenSSH server, `rsync`, `uv` (`uvx`), and Docker or Colima.

```toml
[backend]
active = "ssh"

[backend.ssh]
host = "user@docker-host.example"
remote_root = "~/touchstone-runs"
# Optional: non-default socket such as Colima.
docker_host = "unix:///path/to/.colima/default/docker.sock"
# Optional extra env vars to forward over stdin (API keys are auto-detected).
forward_env = []
delete = true

[ledger]
url = "sqlite:///.touchstone/ledger.db"
```

### Long-lived AWS EC2 host over SSH with shared S3 ledger

```toml
[backend]
active = "ssh"

[backend.ssh]
host = "ubuntu@ec2-worker-1.example"
remote_root = "~/touchstone-runs"
ssh_options = ["-i", "~/.ssh/touchstone-ci.pem"]
delete = true

[ledger]
url = "s3://your-bucket/touchstone-ledger"
aws_region = "us-west-2"
```

### AWS EC2 ephemeral VMs

Needs standard AWS credentials, `ssh` on `PATH`, and the key pair private key.

```toml
[backend]
active = "ec2"

[backend.ec2]
region = "us-west-2"
ami_id = "ami-0123456789abcdef0"
instance_type = "m7i-flex.large"
launch_mode = "ephemeral"
subnet_id = "subnet-0123456789abcdef0"
security_group_ids = ["sg-0123456789abcdef0"]
key_name = "touchstone-ci"
ssh_key_path = "~/.ssh/touchstone-ci.pem"
ssh_user = "ubuntu"
bootstrap_docker = false
root_volume_size_gb = 50
tags = { owner = "your-team" }

[ledger]
url = "s3://your-bucket/touchstone-ledger"
aws_region = "us-west-2"
```

## AWS IAM permissions

For an S3 ledger, grant `s3:GetObject`, `s3:PutObject`, and `s3:ListBucket` on your bucket and
prefix (`s3:DeleteObject` is not needed). For ephemeral `ec2`, also allow:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "HarborEC2Instances",
      "Effect": "Allow",
      "Action": [
        "ec2:RunInstances",
        "ec2:CreateTags",
        "ec2:DescribeInstances",
        "ec2:DescribeInstanceStatus",
        "ec2:DescribeImages",
        "ec2:TerminateInstances"
      ],
      "Resource": "*"
    }
  ]
}
```

Add `iam:PassRole` only if setting `iam_instance_profile`. The security group must allow inbound
TCP 22 from the controller and outbound HTTPS.

## Checking a backend and credentials

Verify preflight, architecture detection, and a minimal `oracle` smoke trial (plus optional agent
credentials):

```bash
touchstone check --backend local
touchstone check --backend ssh --host user@docker-host.example
touchstone check --agent claude-code --model anthropic/claude-opus-5-5 --no-backend
```

Pass `-i ~/.ssh/<key>` or `--docker-host unix:///path/to/docker.sock` with `--host` when needed,
or `--json` for machine-readable output.
