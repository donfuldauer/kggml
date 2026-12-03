#!/usr/bin/env bash
# Tests for scripts/ci/sbom.py (#204) without Gradle: a throwaway repository with one module that pins a submodule
# and a canned cyclonedx-direct/bom.json. The native pin is added as a pkg:github component the module depends on;
# a wrong module version, a missing Gradle SBOM and a component without a purl fail.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ci/python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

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
git init -q "${repo}"
pin=3333333333333333333333333333333333333333
printf '[submodule "ggml"]\n\tpath = kggml-runtime/native/third_party/ggml\n\turl = https://github.com/ggml-org/ggml.git\n' \
  >"${repo}/.gitmodules"
git -C "${repo}" add .gitmodules
git -C "${repo}" update-index --add --cacheinfo "160000,${pin},kggml-runtime/native/third_party/ggml"
git -C "${repo}" -c user.name=t -c user.email=t@example.invalid commit -q -m pins

bom() { # <module> <version> [extra component json]
  mkdir -p "${repo}/$1/build/reports/cyclonedx-direct"
  cat >"${repo}/$1/build/reports/cyclonedx-direct/bom.json" <<JSON
{"bomFormat": "CycloneDX", "specVersion": "1.6",
 "metadata": {"component": {"bom-ref": "root", "name": "$1", "version": "$2",
                            "purl": "pkg:maven/com.donfuldauer/$1@$2?project_path=%3A$1"}},
 "components": [{"name": "kotlin-stdlib", "version": "2.5.0", "purl": "pkg:maven/org.jetbrains.kotlin/kotlin-stdlib@2.5.0"}${3:-}],
 "dependencies": [{"ref": "root", "dependsOn": []}]}
JSON
}
run() { kggml_python "${REPO_ROOT}/scripts/ci/sbom.py" --repo "${repo}" --out "${WORK}/out" --version 1.2.3 "$@" >"${WORK}/log" 2>&1; }

bom kggml-runtime 1.2.3
if run --module kggml-runtime; then
  out="${WORK}/out/kggml-runtime-1.2.3.cdx.json"
  if kggml_python - "${out}" "${pin}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
purl = f"pkg:github/ggml-org/ggml@{sys.argv[2]}"
assert any(c["purl"] == purl and c["version"] == sys.argv[2] for c in d["components"]), "native component missing"
assert purl in next(x for x in d["dependencies"] if x["ref"] == "root")["dependsOn"], "dependency edge missing"
PY
  then
    ok "native pin added as a pkg:github component the module depends on"
  else
    ko "native component / dependency edge"
  fi
else
  ko "valid SBOM should pass"
  cat "${WORK}/log" >&2
fi

bom kggml-runtime 9.9.9
if run --module kggml-runtime; then ko "a wrong module version must fail"; else ok "a wrong module version fails"; fi

bom kggml-runtime 1.2.3 ', {"name": "mystery", "version": "1"}'
if run --module kggml-runtime && ! grep -q "has no purl" "${WORK}/log"; then
  ko "a component without a purl must fail"
else
  ok "a component without a purl fails"
fi

if run --module kggml-whisper; then ko "a missing Gradle SBOM must fail"; else ok "a missing Gradle SBOM fails"; fi

echo "test-sbom: ${passed} passed, ${failed} failed"
[[ "${failed}" -eq 0 ]]
