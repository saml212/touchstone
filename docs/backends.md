# Execution Backends

Touchstone runs Harbor jobs through one backend selected by configuration.
`touchstone.toml` (in the current directory or at `TOUCHSTONE_CONFIG`) holds only
`[backend]` and `[ledger]`. Keep rules and thresholds are never configured here.

Precedence: CLI flag > `TOUCHSTONE_BACKEND` / `TOUCHSTONE_LEDGER` > `touchstone.toml` > defaults (`local` and `sqlite:///.touchstone/ledger.db`).

## Backends

- **`local`**: Runs Harbor's Docker environment on this machine (Linux Docker, Docker Desktop, or Colima). If `[backend.local] docker_host` is set, it applies only when `DOCKER_HOST` is unset in the environment, using a refcounted guard safe for concurrent in-process jobs.
- **`ssh`** *(recommended for remote boxes and AWS at scale)*: Runs Harbor jobs on one or more long-lived remote Docker hosts (a Mac mini over SSH/Tailscale, or one or more long-lived `linux/amd64` EC2 Docker instances). Touchstone stages tasks in a single batched `rsync` (preserving exact task directory names), rewrites paths in `JobConfig`, runs the matching Harbor version remotely via `uvx`, forwards only the model API keys resolved by Harbor over stdin (with `</dev/null` on `harbor run`), pulls results back, and remaps trial paths to local paths.
  - Set `host = "user@box"` for a single host or `hosts = ["ubuntu@ec2-1", "ubuntu@ec2-2"]` for a host pool; concurrent jobs spread across the least-loaded host (round-robin on ties), and `preflight()` verifies that every host in the pool shares the same Docker architecture.
  - (`DOCKER_HOST=ssh://` is not used because remote daemons resolve bind mounts on the wrong filesystem and cannot reach non-default Colima sockets.)
- **Harbor environment types (`ec2`, `modal`, `daytona`, `e2b`, `gke`, `podman`, `apple-container`, ...)**: Passes `[backend.<type>]` options through to Harbor after validating them with `EnvironmentFactory.validate_options` and `EnvironmentFactory.validate_resource_policies`. Because Harbor's cloud providers turn host bind mounts into empty directories, any job with bind mounts (such as `/privileged/*` during survey/author) is wrapped in `PrivilegedUploadEnvironment`, which creates `/privileged/*`, uploads local files after container start, and marks read-only targets non-writable as `root`.
  - **Agent compatibility:** `agy-host` drives a host-local `agy` binary against Docker (`docker ps` / `docker exec`), so it works only with `local` Docker or `ssh` to a Docker host with `agy` installed. `podman`, `apple-container`, and cloud backends use Harbor's in-container agents (`claude-code`, `codex`, `terminus-2`, `oracle`, `nop`).

## AWS at scale: long-lived EC2 hosts over `ssh` vs. ephemeral `ec2`

Use **one or more long-lived EC2 Docker hosts over `ssh`** as the primary AWS path for `generate` and `gate` at scale:

- **Warm Docker layer cache & sub-second container starts:** All seven sequential `gate()` phases (`oracle`, `nop`, `wrong`, `cheat`, `mutants`, `alternate`, `stress`, `solver`) reuse cached layers and start containers in milliseconds.
- **No per-trial VM explosion or orphan leaks:** A long-lived host pool (e.g., `m7i.4xlarge` or `c7i.4xlarge` instances reached over SSH or Tailscale/SSM) runs `linux/amd64` containers with predictable cost and zero leaked VMs when a controller stops.

Keep Harbor's **ephemeral `ec2`** backend as an opt-in path when you specifically need per-trial VM isolation:

- Because fenced tasks set `verifier.environment_mode = "separate"`, ephemeral `ec2` launches **two** EC2 VMs per trial — roughly **660 VMs for a 10-task gate** across all phases — incurring repeated `instance_status_ok` boot waits, cold `docker compose build`s with no layer cache, and vCPU quota pressure.
- Every instance a run launches is tagged `project=touchstone` and `touchstone:run=<run id>`,
  plus any `tags` you set. When the run ends, normally, on an error, or on Ctrl-C,
  Touchstone terminates every instance with that run id that is still alive. Set
  `keep_instances = true` to leave them for debugging. A controller killed with `kill -9` or
  a lost machine cannot clean up after itself, so in a shared account also run a scheduled
  reaper on the `project=touchstone` tag.
- Pre-baking Docker into the AMI (`bootstrap_docker = false`) avoids repeating Docker installation on every VM. `launch_mode = "attach"` is rejected when `n_concurrent_trials > 1` because concurrent trials share `/logs/*` on the attached host.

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

### Remote Docker host over SSH / Tailscale (single host)

Prerequisites on the remote host: OpenSSH server, `rsync`, `uv` (providing `uvx`), and a running Docker or Colima daemon.

```toml
[backend]
active = "ssh"

[backend.ssh]
host = "user@docker-host.example"
remote_root = "~/touchstone-runs"
# Optional: set when Docker runs on a non-default socket such as a named Colima profile.
docker_host = "unix:///path/to/.colima/default/docker.sock"
# Optional extra env var names to forward over stdin (model API keys are auto-detected).
forward_env = []
delete = true

[ledger]
url = "sqlite:///.touchstone/ledger.db"
```

### AWS EC2 host pool over `ssh` (recommended for AWS at scale, `linux/amd64`)

Provision one or more long-lived Ubuntu `x86_64` EC2 instances with Docker, `rsync`, and `uv` installed, and pair them with a shared S3 ledger:

```toml
[backend]
active = "ssh"

[backend.ssh]
hosts = [
  "ubuntu@ec2-worker-1.example",
  "ubuntu@ec2-worker-2.example",
]
remote_root = "~/touchstone-runs"
ssh_options = ["-i", "~/.ssh/touchstone-ci.pem"]
delete = true

[ledger]
url = "s3://your-bucket/touchstone-ledger"
aws_region = "us-west-2"
```

### AWS EC2 ephemeral VMs (per-trial VM isolation, `linux/amd64`)

Prerequisites on the controller: AWS credentials via the standard chain (`AWS_PROFILE`, `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, SSO, or IAM role), OpenSSH `ssh` on `PATH`, and the EC2 key pair's private key file.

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
tags = { owner = "your-team" }   # added to project=touchstone and the run tag

[ledger]
url = "s3://your-bucket/touchstone-ledger"
aws_region = "us-west-2"
```

## IAM permissions for AWS

For the shared S3 ledger (used with either the `ssh` EC2 host pool or ephemeral `ec2`), grant `s3:GetObject`, `s3:PutObject`, and `s3:ListBucket` on your ledger bucket and prefix (`s3:DeleteObject` is not required).

If you also use Harbor's ephemeral `ec2` backend, attach this minimal EC2 policy to the IAM user or role running Touchstone:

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

Optional additions:

- Add `iam:PassRole` on the target instance profile role only if you set `iam_instance_profile` in `[backend.ec2]`.
- Add `s3:GetObject`, `s3:PutObject`, and `s3:ListBucket` on your ledger bucket and prefix if `[ledger] url` uses `s3://`.

The EC2 security group must allow inbound TCP port 22 from the controller machine and outbound HTTPS for container image pulls and model API calls.

## Checking a remote host end to end

With `touchstone.toml` configured for the target backend, run one command to execute `preflight()`, detect the target architecture, run a tiny `oracle` trial, and verify reward `1`:

```bash
uv run python -m touchstone.backends.check --backend ssh
```

Replace `ssh` with `ec2` (or `local`), or omit `--backend` to check the active backend in `touchstone.toml`. A working host prints:

```text
OK: backend=ssh:user@docker-host.example arch=linux/amd64 oracle_reward=1
```
