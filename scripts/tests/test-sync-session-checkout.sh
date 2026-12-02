#!/usr/bin/env bash
# Regression test for scripts/sync-session-checkout.sh (the cloud-session SessionStart sync) against throwaway local
# repositories: a shallow clone whose submodule is behind its pin is brought to the pin and unshallowed; a submodule
# with local changes is left alone; nothing happens outside cloud sessions.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SYNC="${REPO_ROOT}/scripts/sync-session-checkout.sh"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT

# Local file:// submodule URLs need protocol.file.allow; keep the user's git config out of the test.
export GIT_CONFIG_GLOBAL="$T/gitconfig" GIT_CONFIG_NOSYSTEM=1
git config --global user.name test
git config --global user.email test@example.invalid
git config --global protocol.file.allow always
git config --global init.defaultBranch main
unset CLAUDE_CODE_REMOTE KGGML_SESSION_SYNC

q() { git "$@" >/dev/null 2>&1; }

# Upstream dependency with two commits; the project pins the first, then bumps the pin to the second.
q init "$T/dep"
q -C "$T/dep" commit --allow-empty -m one; dep_old="$(git -C "$T/dep" rev-parse HEAD)"
q -C "$T/dep" commit --allow-empty -m two; dep_new="$(git -C "$T/dep" rev-parse HEAD)"

q init "$T/origin"
mkdir -p "$T/origin/scripts"
cp "${SYNC}" "$T/origin/scripts/"
q -C "$T/origin" submodule add "file://$T/dep" third_party/dep
q -C "$T/origin/third_party/dep" checkout "${dep_old}"
q -C "$T/origin" add -A
q -C "$T/origin" commit -m "pin dep one"
q -C "$T/origin/third_party/dep" checkout "${dep_new}"
q -C "$T/origin" add third_party/dep
q -C "$T/origin" commit -m "bump dep to two"

fails=0
check() { if [[ "$2" == "$3" ]]; then echo "ok   $1"; else echo "FAIL $1: want '$3' got '$2'"; fails=$((fails+1)); fi; }

# A session clone as the container leaves it: shallow, submodule checked out at the older pin.
fresh_clone() {
  rm -rf "$T/work"
  q clone --depth 1 "file://$T/origin" "$T/work"
  q -C "$T/work" submodule update --init
  q -C "$T/work/third_party/dep" checkout "${dep_old}"
}

# 1. Outside cloud sessions: nothing changes.
fresh_clone
"$T/work/scripts/sync-session-checkout.sh" >"$T/out" 2>&1
check "no-op outside cloud sessions: submodule" "$(git -C "$T/work/third_party/dep" rev-parse HEAD)" "${dep_old}"
check "no-op outside cloud sessions: shallow" "$(git -C "$T/work" rev-parse --is-shallow-repository)" "true"
check "no-op outside cloud sessions: silent" "$(cat "$T/out")" ""

# 2. Cloud session: submodule moves to the pin, history is unshallowed.
CLAUDE_CODE_REMOTE=true "$T/work/scripts/sync-session-checkout.sh" >"$T/out" 2>&1
check "cloud session: submodule at pin" "$(git -C "$T/work/third_party/dep" rev-parse HEAD)" "${dep_new}"
check "cloud session: unshallowed" "$(git -C "$T/work" rev-parse --is-shallow-repository)" "false"
check "cloud session: clean status" "$(git -C "$T/work" status --porcelain)" ""

# 3. Re-run is a quiet no-op.
CLAUDE_CODE_REMOTE=true "$T/work/scripts/sync-session-checkout.sh" >"$T/out" 2>&1
check "idempotent re-run is silent" "$(cat "$T/out")" ""

# 4. KGGML_SESSION_SYNC=0 wins over a cloud session.
fresh_clone
CLAUDE_CODE_REMOTE=true KGGML_SESSION_SYNC=0 "$T/work/scripts/sync-session-checkout.sh" >"$T/out" 2>&1
check "KGGML_SESSION_SYNC=0 skips" "$(git -C "$T/work/third_party/dep" rev-parse HEAD)" "${dep_old}"

# 5. A submodule with local changes is left where it is (and the run still exits 0).
echo edit > "$T/work/third_party/dep/local.txt"
set +e; KGGML_SESSION_SYNC=1 "$T/work/scripts/sync-session-checkout.sh" >"$T/out" 2>&1; rc=$?; set -e
check "local changes: exit 0" "${rc}" "0"
check "local changes: submodule untouched" "$(git -C "$T/work/third_party/dep" rev-parse HEAD)" "${dep_old}"
check "local changes: reported" "$(grep -c 'has local changes' "$T/out")" "1"

if [[ ${fails} -eq 0 ]]; then echo "sync-session-checkout: all tests passed"; else echo "sync-session-checkout: ${fails} failure(s)"; exit 1; fi
