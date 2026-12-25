#!/usr/bin/env bash
# Tests for scripts/ci/lint-workflows.sh (#204): a clean workflow tree passes; an actionlint finding (workflow syntax,
# ShellCheck in a `run:` block), a zizmor finding in a workflow (template injection, unpinned action) or in
# .github/dependabot.yml fails and names the file and the fix; reasoned inline ignores and .github/actionlint.yaml
# silence findings; untracked workflows are ignored; tools that are not the pinned versions are rejected (exit 3).
#
# Needs the pinned actionlint, zizmor and ShellCheck (scripts/ci/lint-workflows.sh --find); exits 3 without them.
# Usage: scripts/tests/test-lint-workflows.sh
# shellcheck disable=SC2016 # the fixtures are literal workflows: their ${{ }} and $1 must not expand here
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/lint-workflows.sh"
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

CHECKOUT='actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1'

repo="${WORK}/repo"
mkdir -p "${repo}/.github/workflows"
# Prints a clean workflow whose single `run:` step is $1.
workflow() {
  cat <<YML
name: Demo
on:
  pull_request:
permissions: {}
jobs:
  demo:
    runs-on: ubuntu-latest
    timeout-minutes: 5
    steps:
      - uses: ${CHECKOUT}
        with:
          persist-credentials: false
      - name: Step
$1
YML
}
workflow '        run: echo "hello"' >"${repo}/.github/workflows/demo.yml"
cat >"${repo}/.github/dependabot.yml" <<'YML'
version: 2
updates:
  - package-ecosystem: github-actions
    directory: "/"
    schedule:
      interval: weekly
    cooldown:
      default-days: 7
YML
git -C "${repo}" init -q
git -C "${repo}" add -A

run() { KGGML_WORKFLOW_LINT_ROOT="${repo}" "${CHECK}" "$@"; }
# Runs the check and succeeds when it fails with output matching every pattern given.
fails_with() {
  local out
  if out="$(run 2>&1)"; then return 1; fi
  for pattern in "$@"; do grep -q -- "${pattern}" <<<"${out}" || {
    echo "${out}" >&2
    return 1
  }; done
}

if run >/dev/null 2>&1; then ok "a clean workflow tree passes"; else ko "clean tree passes ($(run 2>&1))"; fi

listed="$(run --list)"
if [[ "${listed}" == $'.github/dependabot.yml\n.github/workflows/demo.yml' ]]; then
  ok "--list names the workflows and the Dependabot configuration"
else
  ko "--list names the workflows and the Dependabot configuration (got: ${listed})"
fi

mkdir -p "${repo}/.github/actions/demo"
cat >"${repo}/.github/actions/demo/action.yml" <<'YML'
name: Demo
description: Demo
runs:
  using: composite
  steps:
    - uses: actions/setup-java@v6
YML
git -C "${repo}" add -A
if fails_with 'unpinned-uses'; then
  ok "zizmor audits composite actions"
else
  ko "zizmor audits composite actions"
fi
git -C "${repo}" rm -qrf .github/actions

workflow '        run: echo ${{ github.event.pull_request.title }}' >"${repo}/.github/workflows/untracked.yml"
if run >/dev/null 2>&1; then ok "an untracked workflow is ignored"; else ko "untracked workflow ignored"; fi
rm "${repo}/.github/workflows/untracked.yml"

# actionlint: an unknown key in a job.
workflow '        run: echo "hello"' | sed 's/^    timeout-minutes: 5$/    timeout-minutes: 5\n    bogus-key: 1/' \
  >"${repo}/.github/workflows/demo.yml"
if fails_with 'demo.yml:.*bogus-key' 'actionlint findings'; then
  ok "a workflow syntax error fails and names the file and key"
else
  ko "a workflow syntax error fails and names the file and key"
fi

# actionlint runs ShellCheck on `run:` blocks; a reasoned directive before the command silences the finding.
workflow '        run: |
          for f in $(ls); do echo "$f"; done' >"${repo}/.github/workflows/demo.yml"
if fails_with 'demo.yml:.*SC2045' 'shellcheck disable'; then
  ok "a ShellCheck finding in a run: block fails and names the code"
else
  ko "a ShellCheck finding in a run: block fails and names the code"
fi
workflow '        run: |
          # shellcheck disable=SC2045 # the fixture lists a known directory
          for f in $(ls); do echo "$f"; done' >"${repo}/.github/workflows/demo.yml"
if run >/dev/null 2>&1; then ok "a reasoned shellcheck directive in a run: block silences it"; else ko "run: directive silences"; fi

# .github/actionlint.yaml ignores are honoured.
workflow '        run: echo "hello"' | sed 's/^    timeout-minutes: 5$/    timeout-minutes: 5\n    bogus-key: 1/' \
  >"${repo}/.github/workflows/demo.yml"
printf 'paths:\n  .github/workflows/demo.yml:\n    ignore:\n      - %s\n' "'unexpected key \"bogus-key\"'" \
  >"${repo}/.github/actionlint.yaml"
git -C "${repo}" add -A
if run >/dev/null 2>&1; then ok ".github/actionlint.yaml ignores are honoured"; else ko "actionlint.yaml ignores ($(run 2>&1))"; fi
git -C "${repo}" rm -q -f .github/actionlint.yaml

# zizmor: template injection of attacker-controlled PR text into a shell script.
workflow '        run: echo "${{ github.event.pull_request.title }}"' >"${repo}/.github/workflows/demo.yml"
if fails_with 'template-injection' 'demo.yml' 'zizmor: ignore'; then
  ok "a template injection fails (zizmor) and names the audit and file"
else
  ko "a template injection fails (zizmor) and names the audit and file"
fi

# zizmor: an action pinned by tag instead of commit SHA; a reasoned inline ignore silences it.
workflow '        run: echo "hello"' | sed "s|${CHECKOUT}|actions/checkout@v7|" >"${repo}/.github/workflows/demo.yml"
if fails_with 'unpinned-uses'; then ok "an action pinned by tag fails (zizmor unpinned-uses)"; else ko "unpinned action fails"; fi
workflow '        run: echo "hello"' | sed "s|${CHECKOUT}|actions/checkout@v7 # zizmor: ignore[unpinned-uses] test fixture|" \
  >"${repo}/.github/workflows/demo.yml"
if run >/dev/null 2>&1; then ok "a reasoned zizmor ignore comment silences the finding"; else ko "zizmor ignore ($(run 2>&1))"; fi
workflow '        run: echo "hello"' >"${repo}/.github/workflows/demo.yml"

# zizmor also audits .github/dependabot.yml.
# grep -v and a rename, not `sed -i`: BSD (macOS) and GNU sed take different -i arguments.
grep -v -e 'cooldown:' -e 'default-days:' "${repo}/.github/dependabot.yml" >"${WORK}/dependabot.yml"
mv "${WORK}/dependabot.yml" "${repo}/.github/dependabot.yml"
if fails_with 'dependabot-cooldown' 'dependabot.yml'; then
  ok "a Dependabot update without a cooldown fails (zizmor)"
else
  ko "a Dependabot update without a cooldown fails (zizmor)"
fi
git -C "${repo}" checkout -q -- .github/dependabot.yml 2>/dev/null || true

# Tools that are not the pinned versions are rejected.
fake_al="${WORK}/fake-actionlint"
printf '#!/bin/sh\necho 1.6.0\n' >"${fake_al}"
fake_zz="${WORK}/fake-zizmor"
printf '#!/bin/sh\necho "zizmor 0.1.0"\n' >"${fake_zz}"
chmod +x "${fake_al}" "${fake_zz}"
for var in KGGML_ACTIONLINT KGGML_ZIZMOR; do
  fake="${fake_al}"
  [[ "${var}" == KGGML_ZIZMOR ]] && fake="${fake_zz}"
  set +e
  env "${var}=${fake}" KGGML_WORKFLOW_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1
  status=$?
  set -e
  if [[ ${status} -eq 3 ]]; then ok "${var} of another version is rejected (exit 3)"; else ko "${var} wrong version rejected (exit ${status})"; fi
done

# A relative override must still work after the script changes into the repository.
mkdir -p "${WORK}/caller/tools"
ln -s "$("${CHECK}" --find | head -n 1)" "${WORK}/caller/tools/actionlint"
if (cd "${WORK}/caller" && KGGML_ACTIONLINT=./tools/actionlint KGGML_WORKFLOW_LINT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1); then
  ok "a relative KGGML_ACTIONLINT path is resolved before changing directory"
else
  ko "a relative KGGML_ACTIONLINT path is resolved before changing directory"
fi

echo "test-lint-workflows: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
