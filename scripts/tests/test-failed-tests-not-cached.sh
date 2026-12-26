#!/usr/bin/env bash
# Tests that a failed library test stays failed (issue #571): Gradle must never restore a failed test run from the build
# cache as a pass (kotlin.tests.individualTaskReports in gradle.properties). An init script adds one test to
# :kggml-core-api from a temporary directory and gives the build its own build cache and that module its own build
# directory, so neither the checkout nor the user's Gradle home keeps anything of it. Then, running the JVM tests through
# `allTests` as `check` does, with the module's test results deleted before each second run (a fresh machine that has
# only the build cache):
#   the added test fails     both runs fail, and the second runs the tests again
#   the added test passes    the second run takes the result from the build cache (caching still works)
# Also checks that both sample builds set the property. Needs a JDK and the Android SDK (ANDROID_HOME). Run by
# ci-local.sh step `check` and the ci.yml Ubuntu job.
#
# Usage: scripts/tests/test-failed-tests-not-cached.sh [extra Gradle args...]
#   -Pkotlin.tests.individualTaskReports=false shows the test catching the defect: "it runs and fails again" fails.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "${REPO_ROOT}"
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
  [[ ! -f "${WORK}/out" ]] || tail -n 40 "${WORK}/out" >&2
}

cat >"${WORK}/init.gradle" <<'GRADLE'
def work = new File(System.getenv("KGGML_TEST_WORK"))
settingsEvaluated { settings -> settings.buildCache.local.directory = new File(work, "build-cache") }
allprojects { project ->
    if (project.path == ":kggml-core-api" && project.gradle.parent == null) {
        project.layout.buildDirectory.set(new File(work, "build"))
        project.pluginManager.withPlugin("org.jetbrains.kotlin.multiplatform") {
            project.kotlin.sourceSets.matching { it.name == "jvmTest" }.configureEach { kotlin.srcDir(new File(work, "src")) }
        }
        project.tasks.withType(Test).configureEach { filter.includeTestsMatching("*AddedByIssue571Test") }
    }
}
GRADLE

# write_test <expression>: the added test asserts it.
write_test() {
  mkdir -p "${WORK}/src"
  cat >"${WORK}/src/AddedByIssue571Test.kt" <<KOTLIN
import kotlin.test.Test
import kotlin.test.assertTrue

class AddedByIssue571Test {
    @Test
    fun added() = assertTrue($1)
}
KOTLIN
}

# all_tests [Gradle args...]: the exit code of the JVM tests run through allTests, output in ${WORK}/out.
all_tests() {
  local rc=0
  rm -rf "${WORK}/build/test-results" "${WORK}/build/reports"
  KGGML_TEST_WORK="${WORK}" "${REPO_ROOT}/scripts/ci/gradle-strict.sh" :kggml-core-api:allTests \
    -x :kggml-core-api:testAndroidHostTest --init-script "${WORK}/init.gradle" --project-cache-dir "${WORK}/project-cache" \
    --build-cache --no-configuration-cache --console=plain "$@" >"${WORK}/out" 2>&1 || rc=$?
  return "${rc}"
}
# The added test itself failed, rather than the build failing for another reason.
test_failed() { grep -qE '^AddedByIssue571Test.* FAILED' "${WORK}/out"; }

echo "==> a failed test is never restored from the build cache"
write_test false
if ! all_tests "$@" && test_failed; then ok "a failing test fails the build"; else ko "a failing test fails the build"; fi
if ! all_tests "$@" && test_failed; then ok "it runs and fails again"; else ko "it runs and fails again"; fi

echo "==> a passed test still is"
write_test true
if all_tests "$@" && grep -qE '^> Task :kggml-core-api:jvmTest$' "${WORK}/out"; then ok "it runs and passes"; else ko "it runs and passes"; fi
if all_tests "$@" && grep -qE '^> Task :kggml-core-api:jvmTest FROM-CACHE$' "${WORK}/out"; then
  ok "its result comes from the build cache"
else
  ko "its result comes from the build cache"
fi

echo "==> the sample builds"
rm -f "${WORK}/out"
for sample in kggml-showcase whisper-only-minimal; do
  if grep -qx 'kotlin.tests.individualTaskReports=true' "samples/${sample}/gradle.properties"; then
    ok "${sample} sets kotlin.tests.individualTaskReports"
  else
    ko "samples/${sample}/gradle.properties must set kotlin.tests.individualTaskReports=true"
  fi
done

echo
echo "test-failed-tests-not-cached.sh: ${passed} passed, ${failed} failed"
((failed == 0))
