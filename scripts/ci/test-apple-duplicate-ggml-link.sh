#!/usr/bin/env bash
# Guards the "one ggml per app" model on Apple targets (issue #285, README "One ggml per app"): links a tiny iOS
# simulator executable against :kggml-runtime's prelinked libkggml_runtime.a with ld64, the linker the Kotlin/Native
# final link uses, and checks that
#   1. it links on its own (the archive resolves everything with the system frameworks the .def records), and
#   2. adding a second, deliberately different static ggml archive whose objects the app needs fails the link with
#      duplicate-symbol errors, instead of silently mixing members of two ggml versions.
#
# Requirements: macOS with Xcode, and build/native-apple/ios-arm64-simulator/libkggml_runtime.a
# (kggml-runtime/native/scripts/build-apple-static.sh). Used by ci.yml's macOS job.
#
# Usage: scripts/ci/test-apple-duplicate-ggml-link.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME="${REPO_ROOT}/build/native-apple/ios-arm64-simulator/libkggml_runtime.a"
TARGET="arm64-apple-ios16.4-simulator"
if [[ "$(uname -s)" != Darwin ]]; then
  echo "test-apple-duplicate-ggml-link.sh needs macOS with Xcode" >&2
  exit 1
fi
if [[ ! -f "${RUNTIME}" ]]; then
  echo "${RUNTIME} does not exist: run kggml-runtime/native/scripts/build-apple-static.sh" >&2
  exit 1
fi
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
cc=(xcrun --sdk iphonesimulator clang -target "${TARGET}")
system=(-lc++ -lobjc -framework Metal -framework MetalKit -framework Foundation -framework Accelerate)

# The "app": calls Kggml's C ABI and ggml, and (only in step 2) the other library's own function.
cat >"${WORK}/app.c" <<'C'
#include <stddef.h>
int kggml_runtime_init(void);
const char * ggml_version(void);
#ifdef WITH_OTHER
int other_sdk_entry(void);
#endif
int main(void) {
    int status = kggml_runtime_init();
    const char * version = ggml_version();
#ifdef WITH_OTHER
    status += other_sdk_entry();
#endif
    return status + (version == NULL);
}
C
# A different "ggml": its object defines ggml_init and ggml_version next to the function the app needs from it.
cat >"${WORK}/other.c" <<'C'
#include <stddef.h>
void * ggml_init(void * params) { return params; }
const char * ggml_version(void) { return "other"; }
int other_sdk_entry(void) { return ggml_init(NULL) == NULL ? 0 : 1; }
C

"${cc[@]}" -c "${WORK}/app.c" -o "${WORK}/app.o"
"${cc[@]}" -c "${WORK}/app.c" -DWITH_OTHER -o "${WORK}/app-other.o"
"${cc[@]}" -c "${WORK}/other.c" -o "${WORK}/other.o"
xcrun libtool -static -o "${WORK}/libother_ggml.a" "${WORK}/other.o"

echo "==> 1. app + libkggml_runtime.a links"
"${cc[@]}" "${WORK}/app.o" "${RUNTIME}" "${system[@]}" -o "${WORK}/app"
echo "    ok"

echo "==> 2. app + libkggml_runtime.a + a second static ggml fails with duplicate symbols"
rc=0
"${cc[@]}" "${WORK}/app-other.o" "${WORK}/libother_ggml.a" "${RUNTIME}" "${system[@]}" -o "${WORK}/app-other" \
  >"${WORK}/link.log" 2>&1 || rc=$?
if [[ ${rc} -eq 0 ]]; then
  echo "FAIL: linking a second static ggml next to libkggml_runtime.a succeeded" >&2
  exit 1
fi
if ! grep -Eq "duplicate symbol.*_ggml_(init|version)" "${WORK}/link.log"; then
  cat "${WORK}/link.log" >&2
  echo "FAIL: the link failed, but not with a duplicate ggml symbol" >&2
  exit 1
fi
grep -E "duplicate symbol" "${WORK}/link.log" | head -n 3
echo "    ok"
echo "test-apple-duplicate-ggml-link: passed"
