#!/usr/bin/env bash
# Tests for scripts/ci/lint-python.sh (#204): a clean tree passes; a Ruff lint finding, an unformatted script and a
# mypy type error each fail and name the file and the fix; --fix repairs what Ruff can; reasoned inline `# noqa` and
# `# type: ignore[...]` silence findings; untracked and third_party/ scripts are ignored; tools that are not the pinned
# versions are rejected (exit 3). The fixture repository uses this repository's ruff.toml and mypy.ini.
#
# Needs the pinned Ruff and mypy (scripts/ci/lint-python.sh --find); exits 3 without them.
# Usage: scripts/tests/test-lint-python.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/lint-python.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

"${CHECK}" --find >/dev/null || exit 3

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
ko() {
  echo "  FAIL $1" >&2
  failed=$((failed + 1))
}

repo="${WORK}/repo"
mkdir -p "${repo}/scripts/ci" "${repo}/lib/third_party/vendor"
cp "${REPO_ROOT}/ruff.toml" "${REPO_ROOT}/mypy.ini" "${repo}/"
clean() {
  cat <<'PY'
"""Demo script."""

import sys


def greet(name: str) -> str:
    return f"hello {name}"


if __name__ == "__main__":
    print(greet(sys.argv[1] if len(sys.argv) > 1 else "world"))
PY
}
clean >"${repo}/scripts/ci/demo.py"
# Vendored code is never checked, whatever it contains.
printf 'import os,sys\nx : int = "not an int"\n' >"${repo}/lib/third_party/vendor/bad.py"
git -C "${repo}" init -q
git -C "${repo}" add -A

run() { KGGML_PYTHON_LINT_ROOT="${repo}" "${CHECK}" "$@"; }
# Runs the check and succeeds when it fails with output matching every pattern given.
fails_with() {
  local out
  if out="$(run 2>&1)"; then return 1; fi
  for pattern in "$@"; do grep -q -- "${pattern}" <<<"${out}" || {
    echo "${out}" >&2
    return 1
  }; done
}

if run >/dev/null 2>&1; then ok "a clean tree passes (third_party/ ignored)"; else ko "clean tree passes ($(run 2>&1))"; fi

listed="$(run --list)"
if [[ "${listed}" == "scripts/ci/demo.py" ]]; then
  ok "--list names the first-party scripts only"
else
  ko "--list names the first-party scripts only (got: ${listed})"
fi

printf 'import os\n' >"${repo}/scripts/ci/untracked.py"
if run >/dev/null 2>&1; then ok "an untracked script is ignored"; else ko "untracked script ignored"; fi
rm "${repo}/scripts/ci/untracked.py"

# Ruff lint: an unused import (F401); a reasoned noqa silences it.
{
  echo "import os"
  clean
} | sed '1{h;d;};/^import sys$/{G;}' >"${repo}/scripts/ci/demo.py"
if fails_with 'demo.py:.*F401' 'Ruff findings' 'noqa'; then
  ok "a Ruff lint finding fails and names the file, code and fix"
else
  ko "a Ruff lint finding fails and names the file, code and fix"
fi
clean | sed 's/^import sys$/import os  # noqa: F401  # imported for its side effect in the fixture\nimport sys/' \
  >"${repo}/scripts/ci/demo.py"
if run >/dev/null 2>&1; then ok "a reasoned noqa silences a Ruff finding"; else ko "noqa silences ($(run 2>&1))"; fi

# Ruff format: badly formatted code fails; --fix reformats it and the tree passes again.
clean | sed 's/^    return f"hello {name}"$/    return  f"hello {name}"  if name else   "nobody"/' >"${repo}/scripts/ci/demo.py"
if fails_with 'demo.py' 'not formatted' 'lint-python.sh --fix'; then
  ok "an unformatted script fails and names the file and the fix"
else
  ko "an unformatted script fails and names the file and the fix"
fi
run --fix >/dev/null 2>&1 || true
if run >/dev/null 2>&1; then ok "--fix reformats the script"; else ko "--fix reformats ($(run 2>&1))"; fi

# mypy: a type error fails; a reasoned type: ignore silences it.
clean | sed 's/^    return f"hello {name}"$/    return len(name)/' >"${repo}/scripts/ci/demo.py"
if fails_with 'demo.py:.*\[return-value\]' 'mypy errors' 'type: ignore'; then
  ok "a mypy type error fails and names the file, code and fix"
else
  ko "a mypy type error fails and names the file, code and fix"
fi
clean | sed 's/^    return f"hello {name}"$/    return len(name)  # type: ignore[return-value]  # the fixture returns a length/' \
  >"${repo}/scripts/ci/demo.py"
if run >/dev/null 2>&1; then ok "a reasoned type: ignore silences a mypy error"; else ko "type: ignore silences ($(run 2>&1))"; fi
clean >"${repo}/scripts/ci/demo.py"

# Tools that are not the pinned versions are rejected.
fake_ruff="${WORK}/fake-ruff"
printf '#!/bin/sh\necho "ruff 0.0.1"\n' >"${fake_ruff}"
fake_mypy="${WORK}/fake-mypy"
printf '#!/bin/sh\necho "mypy 0.1.0 (compiled: no)"\n' >"${fake_mypy}"
chmod +x "${fake_ruff}" "${fake_mypy}"
for var in KGGML_RUFF KGGML_MYPY; do
  fake="${fake_ruff}"
  [[ "${var}" == KGGML_MYPY ]] && fake="${fake_mypy}"
  set +e
  env "${var}=${fake}" KGGML_PYTHON_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1
  status=$?
  set -e
  if [[ ${status} -eq 3 ]]; then ok "${var} of another version is rejected (exit 3)"; else ko "${var} wrong version rejected (exit ${status})"; fi
done

# A relative override must still work after the script changes into the repository.
mkdir -p "${WORK}/caller/tools"
ln -s "$("${CHECK}" --find | head -n 1)" "${WORK}/caller/tools/ruff"
if (cd "${WORK}/caller" && KGGML_RUFF=./tools/ruff KGGML_PYTHON_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1); then
  ok "a relative KGGML_RUFF path is resolved before changing directory"
else
  ko "a relative KGGML_RUFF path is resolved before changing directory"
fi

echo "test-lint-python: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
