#!/usr/bin/env bash
# Regression test for scripts/ci/gradle-strict.sh (issue #152) with a fake Gradle launcher that prints canned output.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STRICT="${REPO_ROOT}/scripts/ci/gradle-strict.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# Fake ./gradlew: records its arguments, prints $T/output, exits with $FAKE_EXIT.
cat >"$T/gradlew" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" > "${FAKE_DIR}/args"
cat "${FAKE_DIR}/output"
exit "${FAKE_EXIT:-0}"
SH
chmod +x "$T/gradlew"
export FAKE_DIR="$T" KGGML_GRADLEW="$T/gradlew"

HOTRELOAD='Using type '"'"'org.jetbrains.compose.reload.gradle.HotReloadUsageType'"'"' as a value type for attribute '"'"'org.gradle.usage'"'"' has been deprecated. This will fail with an error in Gradle 10.'
VIS='The Configuration.setVisible(boolean) method has been deprecated. This is scheduled to be removed in Gradle 11.'
ANT='The Task.getAnt() method has been deprecated. This is scheduled to be removed in Gradle 10.'
EAGER='Using method TaskContainer.create(String) has been deprecated. This will fail with an error in Gradle 10.'
AGP='WARNING: The option setting '"'"'android.foo=true'"'"' is deprecated.'

fails=0
# expect <name> <want-exit> <output-lines...>  (env: FAKE_EXIT, KGGML_GRADLE_DEPRECATIONS, extra args via ARGS)
expect() {
  local name="$1" want="$2"
  shift 2
  printf '%s\n' "> Task :help" "$@" "BUILD SUCCESSFUL" >"$T/output"
  set +e
  # shellcheck disable=SC2086 # ARGS is a word list on purpose (several Gradle arguments)
  "${STRICT}" ${ARGS:-help} >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}

expect clean 0 "Configuration cache entry stored."
expect allowlisted-third-party 0 "$HOTRELOAD" "$VIS" "$ANT" "$VIS"
grep -q "4 allowlisted" "$T/out" || {
  echo "FAIL allowlisted count not reported"
  fails=$((fails + 1))
}
if ! grep -qx -- "--warning-mode" "$T/args" || ! grep -qx "all" "$T/args"; then
  echo "FAIL --warning-mode all not passed"
  fails=$((fails + 1))
fi
expect eager-tasks-create 1 "$HOTRELOAD" "$EAGER"
grep -q "TaskContainer.create" "$T/out" || {
  echo "FAIL unlisted deprecation not reported"
  fails=$((fails + 1))
}
expect plugin-option 1 "$AGP"
expect kotlin-compiler-warning-ignored 0 "w: file:///x/src/commonMain/kotlin/A.kt:3:5 'foo' is deprecated."
# Gradle 9 reports an eager tasks.create in a build script only as a Kotlin script compiler warning.
expect build-script-eager-create 1 "w: file:///x/docs-snippets/build.gradle.kts:125:7: 'fun create(name: String): Task' is deprecated. Deprecated in Java."
expect build-logic-deprecation 1 "w: file:///x/build-logic/convention/src/main/kotlin/P.kt:9:1: 'getter for buildDir: File' is deprecated."
expect build-script-other-warning 0 "w: file:///x/build.gradle.kts:3:5: Unused variable 'a'."
expect crlf-output 0 "${VIS}"$'\r'
# Native toolchain output relayed by the engines' CMake tasks is not a Gradle deprecation (the nightly snapshot
# publish failed on these json.hpp warnings from stable-diffusion.cpp, compiled by Apple clang for iOS).
JSONHPP='/Users/runner/work/kggml/kggml/kggml-diffusion/native/third_party/stable-diffusion.cpp/thirdparty/json.hpp'
expect clang-deprecated-warning 0 \
  "${JSONHPP}:24314:35: warning: identifier '_json' preceded by whitespace in a literal operator declaration is deprecated [-Wdeprecated-literal-operator]" \
  " 24314 | JSON_HEDLEY_NON_NULL(1) inline nlohmann::json operator \"\" _json(const char* s, std::size_t n) // is deprecated" \
  "/src/a.cpp:7: warning: 'auto_ptr' is deprecated" \
  "C:/a/kggml/x.cpp:12:5: note: 'f' has been deprecated here" \
  'D:\a\kggml\x.cpp(42,9): warning C4996: '"'"'strdup'"'"': The POSIX name for this item is deprecated.' \
  'D:\a\kggml\y.cpp(43): warning C4996: '"'"'fopen'"'"' is deprecated' \
  "ld: warning: -bitcode_bundle is deprecated" \
  "lld-link: warning: /DEBUG:FASTLINK is deprecated"
# ...while a real Gradle deprecation next to them still fails.
expect native-noise-plus-gradle 1 "${JSONHPP}:24322:49: warning: identifier '_json_pointer' is deprecated" "$EAGER"
report="$(sed -n '/not in the allowlist/,$p' "$T/out")"
if ! grep -q "TaskContainer.create" <<<"$report" || grep -q "json.hpp" <<<"$report"; then
  echo "FAIL native-noise-plus-gradle reports the wrong lines"
  fails=$((fails + 1))
fi
FAKE_EXIT=1 expect gradle-failure-kept 1 "$VIS"
FAKE_EXIT=3 expect gradle-exit-code-kept 3 "$EAGER"
KGGML_GRADLE_DEPRECATIONS=warn expect warn-mode 0 "$EAGER"
ARGS="help --warning-mode=summary" expect caller-mode 0
if grep -qx "all" "$T/args"; then
  echo "FAIL caller --warning-mode was overridden"
  fails=$((fails + 1))
fi
printf '# comment\n\n^Using method TaskContainer\\.create\n' >"$T/allow"
KGGML_GRADLE_ALLOWLIST="$T/allow" expect custom-allowlist 1 "$EAGER" "$VIS"
KGGML_GRADLE_ALLOWLIST="$T/allow" expect custom-allowlist-ok 0 "$EAGER"
# Every shipped allowlist entry is a valid ERE.
while IFS= read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  set +e
  grep -Eq -- "$p" <<<"x"
  rc=$?
  set -e
  [[ $rc -le 1 ]] || {
    echo "FAIL invalid allowlist regex: $p"
    fails=$((fails + 1))
  }
done <"${REPO_ROOT}/scripts/ci/gradle-deprecations-allowlist.txt"

if [[ $fails -eq 0 ]]; then
  echo "gradle-strict: all tests passed"
else
  echo "gradle-strict: $fails failure(s)"
  exit 1
fi
