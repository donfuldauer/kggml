#!/usr/bin/env bash
# Brings a Claude Code cloud session's checkout up to date with the commit it starts on. Run by the
# .claude/settings.json SessionStart hook (new sessions only, matcher "startup").
#
# A cloud environment's setup script runs when the container is prepared, which can be hours before the session
# starts; the session then moves the repository to the current branch tip without touching the submodules. Their
# checkouts are left on the pins of the older commit (and the clone is shallow, which the full-history audit
# `scripts/ci/audit-history.sh` refuses). This script:
#   1. checks out every submodule at the commit pinned by HEAD (`git submodule update --init --recursive`),
#      skipping any submodule with uncommitted changes in its own working tree; and
#   2. fetches the full history of every branch when the clone is shallow (`git fetch --unshallow`).
#
# Never fails the session start: a step that cannot complete (no network, a submodule with local changes) is
# reported and skipped. Does nothing outside cloud sessions (CLAUDE_CODE_REMOTE != true), so CI and contributors'
# machines are never touched. KGGML_SESSION_SYNC=1 forces it, KGGML_SESSION_SYNC=0 skips it.
set -uo pipefail

case "${KGGML_SESSION_SYNC:-}" in
  0) exit 0 ;;
  1) ;;
  *) [[ "${CLAUDE_CODE_REMOTE:-}" == "true" ]] || exit 0 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}" || exit 0
git rev-parse --git-dir >/dev/null 2>&1 || exit 0

# 1. Submodules: check out each one at its pinned commit unless it has local edits.
if [[ -f .gitmodules ]]; then
  while read -r _ path; do
    [[ -n "${path}" ]] || continue
    pinned="$(git ls-tree HEAD -- "${path}" | awk '{print $3}')"
    [[ -n "${pinned}" ]] || continue
    if [[ -e "${path}/.git" ]]; then
      actual="$(git -C "${path}" rev-parse HEAD 2>/dev/null || true)"
      [[ "${actual}" == "${pinned}" ]] && continue
      if [[ -n "$(git -C "${path}" status --porcelain 2>/dev/null)" ]]; then
        echo "session sync: ${path} has local changes; left at ${actual:0:12} (pin ${pinned:0:12})"
        continue
      fi
    fi
    if git submodule update --init --recursive --quiet -- "${path}" 2>/dev/null; then
      echo "session sync: ${path} checked out at pin ${pinned:0:12}"
    else
      echo "session sync: could not check out ${path} at ${pinned:0:12}; run: git submodule update --init --recursive -- ${path}"
    fi
  done < <(git config -f .gitmodules --get-regexp '^submodule\..*\.path$')
fi

# 2. Full history: the history audit (ci-local step `history`) needs every commit of every branch.
if [[ "$(git rev-parse --is-shallow-repository 2>/dev/null)" == "true" ]]; then
  if git fetch --quiet --unshallow origin '+refs/heads/*:refs/remotes/origin/*' 2>/dev/null; then
    echo "session sync: fetched the full git history"
  else
    echo "session sync: could not unshallow the clone; run: git fetch --unshallow origin"
  fi
fi

exit 0
