#!/bin/sh
# POSIX unprivileged command runner for separate verifier containers.
# Usage: sh /tests/unpriv.sh [--cwd DIR] [--rw DIR]... [--] CMD [ARGS...]
set -eu

die() { printf 'unpriv.sh: %s\n' "$1" >&2; exit "${2:-1}"; }
is_secret() { case "$1" in /tests|/tests/*|/privileged|/privileged/*|/logs|/logs/*) return 0 ;; *) return 1 ;; esac; }
is_protected() {
  is_secret "$1" && return 0
  case "$1" in /|/etc|/etc/*|/proc|/proc/*|/sys|/sys/*|/dev|/dev/*|/root|/root/*|/bin|/bin/*|/sbin|/sbin/*|/usr|/usr/*|/lib|/lib/*|/lib64|/lib64/*) return 0 ;; *) return 1 ;; esac
}
real_dir() {
  [ -d "$1" ] || die "directory not found: $1" 2
  [ ! -L "$1" ] || die "refusing symlink directory: $1" 2
  (CDPATH= cd -- "$1" && pwd -P)
}

cwd=""; rw_dirs=""; nl='
'
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) printf 'Usage: unpriv.sh [--cwd DIR] [--rw DIR]... [--] CMD [ARGS...]\n'; exit 0 ;;
    -C|--cwd) [ $# -ge 2 ] || die "missing argument for $1" 2; cwd="$2"; shift 2 ;;
    --rw)
      [ $# -ge 2 ] || die "missing argument for $1" 2
      case "$2" in *"$nl"*) die "invalid newline in --rw path" 2 ;; esac
      d=$(real_dir "$2")
      if is_protected "$d"; then die "refusing protected --rw path: $d" 2; fi
      rw_dirs="${rw_dirs}${d}${nl}"; shift 2 ;;
    --) shift; break ;;
    -*) die "unknown option: $1" 2 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || die "missing COMMAND" 2

if [ -n "$cwd" ]; then
  cwd=$(real_dir "$cwd")
  if is_secret "$cwd"; then die "refusing verifier path for --cwd: $cwd" 2; fi
fi

user=""
if uid=$(id -u nobody 2>/dev/null) && gid=$(id -g nobody 2>/dev/null) && [ "$uid" -gt 0 ] 2>/dev/null && [ "$gid" -gt 0 ] 2>/dev/null; then
  user="nobody"
else uid=65534; gid=65534; fi

lock_verifier() {
  for d in /tests /privileged; do
    if [ -d "$d" ] && [ ! -L "$d" ]; then chown 0:0 "$d"; chmod 700 "$d"; fi
  done
  if [ -d /logs ] && [ ! -L /logs ]; then chmod go-w /logs; fi
  if [ -d /logs/verifier ] && [ ! -L /logs/verifier ]; then
    v_uid=$(set -- $(ls -ldn /logs/verifier); printf '%s' "${3:-}")
    if [ "$v_uid" = "$uid" ]; then chown 0:0 /logs/verifier; fi
    chmod 700 /logs/verifier
  elif [ -d /logs ] && [ ! -L /logs ] && [ ! -e /logs/verifier ]; then
    mkdir -p /logs/verifier && chown 0:0 /logs/verifier && chmod 700 /logs/verifier
  fi
}

cur_uid=$(id -u)
if [ "$cur_uid" -eq 0 ]; then
  lock_verifier
  if [ -n "$rw_dirs" ]; then
    old_ifs=$IFS; IFS=$nl; set -f
    for d in $rw_dirs; do if [ -n "$d" ]; then find "$d" ! -type l -exec chown "$uid:$gid" {} +; fi; done
    set +f; IFS=$old_ifs
  fi
else
  if [ -d /tests ] && [ -r /tests ]; then die "not root and /tests is readable; cannot isolate"; fi
  if [ -d /logs/verifier ] && [ -w /logs/verifier ]; then die "not root and /logs/verifier is writable; cannot isolate"; fi
fi

tmp_home=$(mktemp -d /tmp/unpriv.XXXXXX)
cleanup() { chmod -R u+w "$tmp_home" 2>/dev/null || true; rm -rf "$tmp_home"; }
trap cleanup EXIT; trap 'cleanup; exit 130' INT; trap 'cleanup; exit 143' TERM
chmod 700 "$tmp_home"
if [ "$cur_uid" -eq 0 ]; then chown "$uid:$gid" "$tmp_home"; fi

unset LD_PRELOAD LD_AUDIT BASH_ENV ENV PYTHONSTARTUP PYTHONUSERBASE NODE_OPTIONS PERL5OPT RUBYOPT GCONV_PATH CDPATH
export HOME="$tmp_home" TMPDIR="$tmp_home" PYTHONDONTWRITEBYTECODE=1
umask 022

if [ -n "$cwd" ]; then
  CDPATH= cd -- "$cwd"
elif is_secret "$(pwd -P 2>/dev/null || printf '%s' "${PWD:-/tmp}")"; then
  CDPATH= cd -- /tmp
fi

run_cmd() {
  if [ "$cur_uid" -ne 0 ]; then "$@"; return $?; fi
  if command -v setpriv >/dev/null 2>&1; then
    nnp=""
    if setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs -- /bin/sh -c : >/dev/null 2>&1; then nnp="--no-new-privs"; fi
    setpriv --reuid="$uid" --regid="$gid" --clear-groups $nnp -- "$@"; return $?
  fi
  for t in su-exec gosu; do if command -v "$t" >/dev/null 2>&1; then "$t" "$uid:$gid" "$@"; return $?; fi; done
  if py=$(command -v python3 2>/dev/null); then
    "$py" -ISc 'import os,sys; os.setgroups([]); os.setgid(int(sys.argv[2])); os.setuid(int(sys.argv[1])); os.execvp(sys.argv[3], sys.argv[3:])' "$uid" "$gid" "$@"; return $?
  fi
  if command -v chroot >/dev/null 2>&1 && chroot --userspec="$uid:$gid" / /bin/sh -c : >/dev/null 2>&1; then
    chroot --userspec="$uid:$gid" / "$@"; return $?
  fi
  if [ -n "$user" ] && command -v su >/dev/null 2>&1; then
    q=""
    for a in "$@"; do a=$(printf '%sx' "$a" | sed "s/'/'\\\\''/g"); q="$q '${a%x}'"; done
    su -s /bin/sh "$user" -c "export HOME='$tmp_home' TMPDIR='$tmp_home'; exec$q"; return $?
  fi
  die "no privilege-dropping tool available (setpriv, su-exec, gosu, python3, chroot, su)" 127
}

rc=0; run_cmd "$@" || rc=$?; exit "$rc"
