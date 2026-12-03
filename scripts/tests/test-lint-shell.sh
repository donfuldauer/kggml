#!/usr/bin/env bash
# Tests for scripts/ci/lint-shell.sh (#204): a clean first-party tree passes; a ShellCheck finding or an unformatted
# script fails and names the file and the fix; a reasoned `# shellcheck disable=` silences a finding; git hooks without
# an extension are checked; third_party/ and untracked scripts are ignored; --fix reformats without touching
# third_party/; tools that are not the pinned versions are rejected (exit 3).
#
# Needs the pinned ShellCheck + shfmt (scripts/ci/lint-shell.sh --find); exits 3 without them.
# Usage: scripts/tests/test-lint-shell.sh
# shellcheck disable=SC2016 # the fixtures are literal scripts: their $1 must not expand here
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/lint-shell.sh"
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
mkdir -p "${repo}/scripts" "${repo}/.githooks" "${repo}/kggml-demo/native/third_party/up"
cp "${REPO_ROOT}/.shellcheckrc" "${repo}/"
cat >"${repo}/scripts/good.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  -h | --help) echo "usage: good.sh" ;;
  *) echo "hello ${1:-world}" ;;
esac
SH
cat >"${repo}/.githooks/pre-commit" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
echo "hook"
SH
# Upstream scripts are never checked, however they are written.
printf '#!/bin/sh\necho $UNQUOTED\nif true; then\necho bad\nfi\n' >"${repo}/kggml-demo/native/third_party/up/build.sh"
git -C "${repo}" init -q
git -C "${repo}" add -A

run() { KGGML_SHELL_LINT_ROOT="${repo}" "${CHECK}" "$@"; }

if run >/dev/null 2>&1; then ok "clean first-party tree passes (third_party/ ignored)"; else ko "clean tree passes"; fi

listed="$(run --list)"
if [[ "${listed}" == $'.githooks/pre-commit\nscripts/good.sh' ]]; then
  ok "--list names the first-party scripts and the git hooks"
else
  ko "--list names the first-party scripts and the git hooks (got: ${listed})"
fi

printf '#!/usr/bin/env bash\necho $1\n' >"${repo}/scripts/untracked.sh"
if run >/dev/null 2>&1; then ok "an untracked script is ignored"; else ko "untracked script ignored"; fi
rm "${repo}/scripts/untracked.sh"

# ShellCheck finding (SC2086: unquoted expansion), formatted correctly.
printf '#!/usr/bin/env bash\necho $1\n' >"${repo}/scripts/unquoted.sh"
git -C "${repo}" add scripts/unquoted.sh
if out="$(run 2>&1)"; then
  ko "a ShellCheck finding fails the check"
elif grep -q 'unquoted.sh:2:.*SC2086' <<<"${out}" && grep -q 'shellcheck disable' <<<"${out}"; then
  ok "a ShellCheck finding fails the check and names the file, line and code"
else
  ko "ShellCheck finding output names the file, line and code (got: ${out})"
fi

printf '#!/usr/bin/env bash\n# shellcheck disable=SC2086 # word splitting wanted\necho $1\n' >"${repo}/scripts/unquoted.sh"
if run >/dev/null 2>&1; then ok "a reasoned shellcheck disable directive silences the finding"; else ko "disable directive silences"; fi
git -C "${repo}" rm -q -f scripts/unquoted.sh

# Finding in an extensionless git hook.
printf '#!/usr/bin/env bash\ncd /tmp\n' >"${repo}/.githooks/pre-commit"
if out="$(run 2>&1)"; then
  ko "a ShellCheck finding in a git hook fails"
elif grep -q 'pre-commit:2:.*SC2164' <<<"${out}"; then
  ok "a ShellCheck finding in an extensionless git hook fails"
else
  ko "git hook finding reported (got: ${out})"
fi
printf '#!/usr/bin/env bash\ncd /tmp || exit 1\n' >"${repo}/.githooks/pre-commit"

# Formatting: 4-space indent and a one-line if body are rewritten by shfmt.
printf '#!/usr/bin/env bash\nif true; then\n    echo indented\nfi\n' >"${repo}/scripts/style.sh"
git -C "${repo}" add scripts/style.sh
if out="$(run 2>&1)"; then
  ko "an unformatted script fails the check"
elif grep -q 'style.sh' <<<"${out}" && grep -q -- '--fix' <<<"${out}"; then
  ok "an unformatted script fails the check and names the file and the fix"
else
  ko "unformatted script output names the file and the fix (got: ${out})"
fi

upstream_before="$(cat "${repo}/kggml-demo/native/third_party/up/build.sh")"
run --fix >/dev/null
if run >/dev/null 2>&1; then ok "--fix makes the tree pass"; else ko "--fix makes the tree pass"; fi
if [[ "$(cat "${repo}/scripts/style.sh")" == $'#!/usr/bin/env bash\nif true; then\n  echo indented\nfi' ]]; then
  ok "--fix applies the repository style (2-space indent)"
else
  ko "--fix applies the repository style (got: $(cat "${repo}/scripts/style.sh"))"
fi
if [[ "$(cat "${repo}/kggml-demo/native/third_party/up/build.sh")" == "${upstream_before}" ]]; then
  ok "--fix never touches third_party/"
else
  ko "--fix never touches third_party/"
fi

# Tools that are not the pinned versions are rejected.
fake_sc="${WORK}/fake-shellcheck"
printf '#!/bin/sh\nprintf "ShellCheck - shell script analysis tool\\nversion: 0.8.0\\n"\n' >"${fake_sc}"
fake_fmt="${WORK}/fake-shfmt"
printf '#!/bin/sh\necho v3.0.0\n' >"${fake_fmt}"
chmod +x "${fake_sc}" "${fake_fmt}"
for var in KGGML_SHELLCHECK KGGML_SHFMT; do
  fake="${fake_sc}"
  [[ "${var}" == KGGML_SHFMT ]] && fake="${fake_fmt}"
  set +e
  env "${var}=${fake}" KGGML_SHELL_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1
  status=$?
  set -e
  if [[ ${status} -eq 3 ]]; then ok "${var} of another version is rejected (exit 3)"; else ko "${var} wrong version rejected (exit ${status})"; fi
done

# A relative override must still work after the script changes into the repository.
mkdir -p "${WORK}/caller/tools"
ln -s "$("${CHECK}" --find | head -n 1)" "${WORK}/caller/tools/shellcheck"
if (cd "${WORK}/caller" && KGGML_SHELLCHECK=./tools/shellcheck KGGML_SHELL_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1); then
  ok "a relative KGGML_SHELLCHECK path is resolved before changing directory"
else
  ko "a relative KGGML_SHELLCHECK path is resolved before changing directory"
fi

echo "test-lint-shell: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
