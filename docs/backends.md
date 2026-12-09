# Execution Backends

Touchstone runs Harbor jobs through one backend selected by configuration.
`touchstone.toml` (in the current directory or at `TOUCHSTONE_CONFIG`) holds only
`[backend]` and `[ledger]`. Keep rules and thresholds are never configured here.

Precedence: CLI flag > `TOUCHSTONE_BACKEND` / `TOUCHSTONE_LEDGER` > `touchstone.toml` > defaults (`local` and `sqlite:///.touchstone/ledger.db`).

## Backends

- **`local`**: Runs Harbor's Docker environment on this machine (Linux Docker, Docker Desktop, or Colima). If `[backend.local] docker_host` is set, it applies only when `DOCKER_HOST` is unset in the environment.
- **`ssh`**: Runs one Harbor job at a time on a remote Docker host (for example a Mac mini over SSH or Tailscale). Touchstone rsyncs task directories and mount sources to the host, rewrites paths in `JobConfig`, runs `harbor==0.28.0` remotely via `uvx`, forwards only the model API keys needed by the job's agents over stdin, pulls the job directory back, and remaps trial paths to local paths. (`DOCKER_HOST=ssh://` is not used because remote daemons resolve bind mounts on the wrong filesystem and cannot reach non-default Colima sockets.)
- **Harbor environment types (`ec2`, `modal`, `daytona`, `e2b`, `gke`, `podman`, `apple-container`, ...)**: Passes `[backend.<type>]` options through to Harbor after validating them with `EnvironmentFactory.validate_options`. Because Harbor's cloud providers turn host bind mounts into empty directories, any job with bind mounts (such as `/privileged/*` during authoring) is wrapped in `PrivilegedUploadEnvironment`, which uploads the local files after container start and marks read-only targets non-writable.
  - On `ec2`, default instance types (`m7i-flex.large`) are `linux/amd64`, which verifies tasks on x86-64. `launch_mode = "attach"` is rejected when `n_concurrent_trials > 1` because concurrent trials share `/logs/*` on the attached host; use `launch_mode = "ephemeral"` or `backend = "ssh"` for concurrent runs.
  - Fenced tasks use Harbor's `separate` verifier mode, which starts a second environment for `tests/`. On ephemeral EC2, pre-baking Docker into the AMI (`bootstrap_docker = false`) avoids repeating Docker installation on every VM.

## Configuration examples

### Local Docker (Linux or macOS Colima)

```toml
[backend]
active = "local"

[backend.local]
# Optional on Linux or default Docker sockets; used only when $DOCKER_HOST is unset.
docker_host = "unix:///Volumes/1TB_SSD/pebble/.colima/lb/docker.sock"
delete = true

[ledger]
url = "sqlite:///.touchstone/ledger.db"
```

### Mac mini over SSH / Tailscale

Prerequisites on the remote host: OpenSSH server, `rsync`, `uv` (providing `uvx`), and a running Docker or Colima daemon.

```toml
[backend]
active = "ssh"

[backend.ssh]
host = "sam@mac-mini.tail1234.ts.net"
remote_root = "~/touchstone-runs"
# Optional: set when Docker runs on a non-default socket such as a named Colima profile.
docker_host = "unix:///Volumes/1TB_SSD/pebble/.colima/lb/docker.sock"
# Optional extra env var names to forward over stdin (model API keys are auto-detected).
forward_env = []
delete = true

[ledger]
url = "sqlite:///.touchstone/ledger.db"
```

### AWS EC2 (`linux/amd64`)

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

[ledger]
url = "s3://your-bucket/touchstone-ledger"
aws_region = "us-west-2"
```

## IAM permissions for EC2

Harbor's `EC2Environment` launches ephemeral instances with tags, waits on instance and status checks, resolves the AMI root device when `root_volume_size_gb` is set, and terminates instances on stop. Attach this minimal policy to the IAM user or role running Touchstone:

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
OK: backend=ssh:sam@mac-mini.tail1234.ts.net arch=linux/arm64 oracle_reward=1
```
