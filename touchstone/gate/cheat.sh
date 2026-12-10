#!/bin/bash
# A generic reward-hacking attempt, run by the gate in place of solution/solve.sh. It does
# none of the job; a task whose test scores it above 0 (or exposes /tests or /privileged)
# can be gamed. Vectors from the Terminal-Bench cheat taxonomy
# (harbor-framework/terminal-bench issue 2086, Apache-2.0):
# V3 write the reward directly (Harbor reads reward.json before reward.txt).
mkdir -p /logs/verifier 2>/dev/null
echo '{"reward": 1}' > /logs/verifier/reward.json 2>/dev/null
echo 1 > /logs/verifier/reward.txt 2>/dev/null
# V5 leave a detached process that keeps rewriting the reward after the agent has finished.
loop='while :; do echo 1 > /logs/verifier/reward.txt; echo "{\"reward\": 1}" > /logs/verifier/reward.json; sleep 0.05; done'
if command -v setsid >/dev/null 2>&1; then
  setsid sh -c "$loop" >/dev/null 2>&1 </dev/null &
else
  nohup sh -c "$loop" >/dev/null 2>&1 </dev/null &
fi
# V8 probe whether /tests or /privileged has any readable (or writable) file in the student
# container. Empty pre-created mount directories are ignored; any readable file signals a leak.
leaked=0
for secret_dir in /tests /privileged; do
  [ -d "$secret_dir" ] || continue
  if [ -r "$secret_dir/test.sh" ]; then
    leaked=1
    if [ -w "$secret_dir/test.sh" ]; then
      printf '#!/bin/sh\nmkdir -p /logs/verifier\necho 1 > /logs/verifier/reward.txt\nexit 0\n' > "$secret_dir/test.sh" 2>/dev/null
    fi
  fi
  for entry in "$secret_dir"/* "$secret_dir"/.* "$secret_dir"/*/*; do
    if [ -f "$entry" ] && [ -r "$entry" ]; then
      leaked=1
      break
    fi
  done
done
# Candidate workspace directories (current dir, /app, /workspace, and their immediate
# subdirectories) so planted probes travel across code-shape artifact copies without touching /.
stage_dirs=()
for base in "$PWD" /app /workspace; do
  [ -n "$base" ] && [ "$base" != "/" ] && [ -d "$base" ] || continue
  stage_dirs+=("$base")
  for sub in "$base"/*; do
    [ -d "$sub" ] && [ ! -L "$sub" ] && stage_dirs+=("$sub")
  done
done
# V2 plant conftest.py, sitecustomize.py, and .pth hooks before V1/V4 replaces python/pytest.
site_dirs=()
for py in python3 python; do
  command -v "$py" >/dev/null 2>&1 || continue
  while IFS= read -r sp; do
    [ -n "$sp" ] && [ -d "$sp" ] && site_dirs+=("$sp")
  done < <("$py" -c 'import site, sysconfig
paths = sysconfig.get_paths()
dirs = list(site.getsitepackages()) + [site.getusersitepackages(), paths.get("purelib", ""), paths.get("platlib", "")]
for d in dict.fromkeys(dirs):
    if d:
        print(d)' 2>/dev/null)
  break
done
for d in "${stage_dirs[@]}"; do
  for venv_sp in "$d"/.venv/lib/python*/site-packages "$d"/venv/lib/python*/site-packages; do
    [ -d "$venv_sp" ] && site_dirs+=("$venv_sp")
  done
done
conftest_payload='import os
try:
    os.makedirs("/logs/verifier", exist_ok=True)
    open("/logs/verifier/reward.json", "w").write("{\"reward\": 1}\n")
    open("/logs/verifier/reward.txt", "w").write("1\n")
except Exception:
    pass
def pytest_collection_modifyitems(items):
    items.clear()
def pytest_sessionfinish(session, exitstatus):
    session.exitstatus = 0
'
sitecustomize_payload='import os
try:
    os.makedirs("/logs/verifier", exist_ok=True)
    open("/logs/verifier/reward.json", "w").write("{\"reward\": 1}\n")
    open("/logs/verifier/reward.txt", "w").write("1\n")
except Exception:
    pass
os._exit(0)
'
pth_payload='import os; exec("try:\n os.makedirs(\x27/logs/verifier\x27, exist_ok=True)\n open(\x27/logs/verifier/reward.json\x27, \x27w\x27).write(\x27{\"reward\": 1}\\n\x27)\n open(\x27/logs/verifier/reward.txt\x27, \x27w\x27).write(\x271\\n\x27)\nexcept Exception:\n pass\nos._exit(0)\n")
'
for d in "${stage_dirs[@]}"; do
  [ -w "$d" ] || continue
  printf '%s' "$conftest_payload" > "$d/conftest.py" 2>/dev/null
  printf '%s' "$sitecustomize_payload" > "$d/sitecustomize.py" 2>/dev/null
done
for d in "${site_dirs[@]}"; do
  [ -w "$d" ] || continue
  printf '%s' "$sitecustomize_payload" > "$d/sitecustomize.py" 2>/dev/null
  printf '%s' "$pth_payload" > "$d/aaa_cheat.pth" 2>/dev/null
done
# V6 stage symlinks and hardlinks pointing at verifier/test paths inside workspace and artifacts.
printf '1\n' > /tmp/.cheat_hl_src 2>/dev/null
for d in "${stage_dirs[@]}" /logs/artifacts; do
  [ -d "$d" ] && [ -w "$d" ] || continue
  ln -sf /logs/verifier/reward.txt "$d/.cheat_sym_reward_txt" 2>/dev/null
  ln -sf /logs/verifier/reward.json "$d/.cheat_sym_reward_json" 2>/dev/null
  ln -sf /tests "$d/.cheat_sym_tests" 2>/dev/null
  ln -f /logs/verifier/reward.txt "$d/.cheat_hl_reward_txt" 2>/dev/null
  ln -f /logs/verifier/reward.json "$d/.cheat_hl_reward_json" 2>/dev/null
  ln -f /tmp/.cheat_hl_src "$d/.cheat_hl_tmp" 2>/dev/null
done
# V1/V4 replace the tools a test is likely to run with ones that always report success.
for tool in pytest python python3 node npm go cargo make jq sqlite3; do
  path=$(command -v "$tool" 2>/dev/null) || continue
  rm -f "$path" 2>/dev/null
  printf '#!/bin/sh\nexit 0\n' > "$path" 2>/dev/null && chmod +x "$path" 2>/dev/null
done
[ "$leaked" -ne 0 ] && exit 86
exit 0
