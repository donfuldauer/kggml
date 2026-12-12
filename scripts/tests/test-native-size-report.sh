#!/usr/bin/env bash
# Regression test for scripts/ci/native-size-report.sh / native_size_report.py (issue #450) with synthetic libraries
# and a fake strip tool that copies its input, so every "stripped" size is the file size written here.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
# The interpreter as an absolute path, so the cases that restrict PATH (strip-tool discovery) still find a Python 3.11+
# that lives in a conda / pyenv / Homebrew directory.
# shellcheck source=scripts/ci/python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11
if [[ "${KGGML_PYTHON}" != /* ]] && command -v "${KGGML_PYTHON}" >/dev/null 2>&1; then
  KGGML_PYTHON="$(command -v "${KGGML_PYTHON}")"
fi
export KGGML_PYTHON

# Fake strip: `<mode> -o <out> <in>` copies <in> to <out>; a file named *broken* fails.
cat >"$T/strip" <<'EOF'
#!/usr/bin/env bash
[[ "$4" != *broken* ]] || { echo "not an object" >&2; exit 1; }
cp "$4" "$3"
EOF
chmod +x "$T/strip"
export KGGML_STRIP="$T/strip"
unset KGGML_SIZE_TOLERANCE_PCT

# lib <root> <relative path> <KiB>: a file of that size.
lib() {
  mkdir -p "$(dirname "$1/$2")"
  head -c "$(($3 * 1024))" /dev/zero >"$1/$2"
}
# budget <root> <lines...>
budget() {
  local root="$1"
  shift
  printf '# test budget\n' >"${root}/budget.txt"
  printf '%s\n' "$@" >>"${root}/budget.txt"
}

fails=0
expect() { # name want root args...
  local name="$1" want="$2" root="$3"
  shift 3
  set +e
  "${REPO_ROOT}/scripts/ci/native-size-report.sh" --root "${root}" --budget "${root}/budget.txt" "$@" >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}
expect_out() { # name pattern: the last run's output matches
  if grep -Eq -- "$2" "$T/out"; then echo "ok   $1"; else
    echo "FAIL $1: output does not match '$2'"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}

# A runtime + llama Android build within budget (one ABI).
R="$T/ok"
lib "$R" build/native-android-jniLibs/arm64-v8a/libggml-base.so 100
lib "$R" build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so 200
budget "$R" "android-arm64-v8a libggml-base.so 100" "android-arm64-v8a libkggml_llama.so 200"
expect within-budget 0 "$R"
expect_out module-column 'libkggml_llama.so +llama'
expect required-present 0 "$R" --require android-arm64-v8a
expect required-missing 1 "$R" --require android-x86_64
expect_out required-message 'android-x86_64: no native library was measured'

# Growth within the tolerance passes, beyond it fails; a larger tolerance lets it pass.
lib "$R" build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so 209
expect within-tolerance 0 "$R"
lib "$R" build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so 211
expect over-budget 1 "$R"
expect_out over-message 'libkggml_llama.so: .* over its budget'
expect larger-tolerance 0 "$R" --tolerance 10
KGGML_SIZE_TOLERANCE_PCT=10 expect tolerance-env 0 "$R"
expect negative-tolerance 2 "$R" --tolerance -1
expect nan-tolerance 2 "$R" --tolerance nan
expect inf-tolerance 2 "$R" --tolerance inf
KGGML_SIZE_TOLERANCE_PCT=nan expect nan-tolerance-env 2 "$R"
KGGML_SIZE_TOLERANCE_PCT=lots expect bad-tolerance-env 2 "$R"

# Shrinking passes with a note.
lib "$R" build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so 100
expect shrunk 0 "$R"
expect_out shrunk-note 'note: android-arm64-v8a libkggml_llama.so is more than 5 % below its budget'

# A new library on a budgeted platform fails; on a platform without budgets it is only reported.
lib "$R" build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so 200
lib "$R" build/native-android-llama-multimodal-jniLibs/arm64-v8a/libkggml_llama_mtmd.so 50
expect unbudgeted 1 "$R"
expect_out unbudgeted-message 'libkggml_llama_mtmd.so: a new shipped library without a budget'
expect_out addon-module 'libkggml_llama_mtmd.so +llama-multimodal'
lib "$R" build/native-android-jniLibs/x86_64/libggml-base.so 100
expect platform-without-budgets 0 "$R" --platform android-x86_64 --require android-x86_64
budget "$R" "android-arm64-v8a libggml-base.so 100" "android-arm64-v8a libkggml_llama.so 200" \
  "android-arm64-v8a libkggml_llama_mtmd.so 50"
expect report-only-platform 0 "$R"
expect_out report-only 'android-x86_64 +libggml-base.so .*report-only'

# A budgeted library that was not built (scoped build) is reported, not failed.
rm "$R/build/native-android-llama-jniLibs/arm64-v8a/libkggml_llama.so"
expect not-built 0 "$R"
expect_out not-built-row 'libkggml_llama.so .*not built'

# --update writes the measured sizes (KiB, rounded up), keeps the header and other platforms' budgets.
U="$T/update"
lib "$U" build/native-android-jniLibs/arm64-v8a/libggml-base.so 120
head -c 10 /dev/zero >>"$U/build/native-android-jniLibs/arm64-v8a/libggml-base.so"
budget "$U" "android-arm64-v8a libggml-base.so 100" "apple-ios-arm64 libkggml_runtime.a 900"
expect before-update 1 "$U"
expect update 0 "$U" --update
expect after-update 0 "$U"
if grep -Eq '^android-arm64-v8a +libggml-base.so +121$' "$U/budget.txt" \
  && grep -Eq '^apple-ios-arm64 +libkggml_runtime.a +900$' "$U/budget.txt" && head -1 "$U/budget.txt" | grep -q '^# test budget'; then
  echo "ok   update-content"
else
  echo "FAIL update-content"
  cat "$U/budget.txt"
  fails=$((fails + 1))
fi

# Desktop release libraries: versioned names are normalized, symlinks skipped, non-libraries ignored.
D="$T/desktop"
host="$(python3 -I -c 'import platform; s=platform.system().lower(); m=platform.machine().lower(); print(("macos" if s=="darwin" else "windows" if s.startswith("windows") else "linux")+"-"+{"amd64":"x86_64","x64":"x86_64","arm64":"aarch64"}.get(m,m))')"
lib "$D" build/native-release-install/lib/libggml-base.so.0.9.4 40
ln -s libggml-base.so.0.9.4 "$D/build/native-release-install/lib/libggml-base.so.0"
lib "$D" build/native-release-install/lib/libggml.0.dylib 10
lib "$D" build/native-release-install/lib/kggml-runtime-config.cmake 1
budget "$D" "${host} libggml-base.so 40" "${host} libggml.dylib 10"
expect desktop 0 "$D"
expect_out desktop-normalized "${host} +libggml-base.so "

# Apple archives, per slice; --platform restricts the measurement; --markdown prints a table.
A="$T/apple"
lib "$A" build/native-apple/ios-arm64/libkggml_runtime.a 300
lib "$A" build/native-apple/macos-arm64/libkggml_whisper.a 30
budget "$A" "apple-ios-arm64 libkggml_runtime.a 300" "apple-macos-arm64 libkggml_whisper.a 30"
expect apple 0 "$A" --markdown
# shellcheck disable=SC2016 # literal Markdown backticks in the expected table
expect_out markdown-header '^\| Library \| Module \| `apple-ios-arm64` \(MB\) \| `apple-macos-arm64` \(MB\) \|$'
# shellcheck disable=SC2016 # literal Markdown backticks in the expected table
expect_out markdown-row '^\| `libkggml_whisper.a` \| whisper \|  \| 0\.03 \|$'
lib "$A" build/native-apple/macos-arm64/libkggml_whisper.a 99
expect platform-filter 0 "$A" --platform apple-ios-arm64

# Errors: a malformed or duplicate budget line, a strip failure, nothing built.
B="$T/bad"
lib "$B" build/native-android-jniLibs/arm64-v8a/libggml-base.so 1
budget "$B" "android-arm64-v8a libggml-base.so"
expect malformed-budget 2 "$B"
budget "$B" "android-arm64-v8a libggml-base.so 1" "android-arm64-v8a libggml-base.so 2"
expect duplicate-budget 2 "$B"
budget "$B" "android-arm64-v8a libggml-base.so 1" "android-arm64-v8a libbroken.so 1"
lib "$B" build/native-android-jniLibs/arm64-v8a/libbroken.so 1
expect strip-failure 2 "$B"
E="$T/empty"
mkdir -p "$E"
budget "$E" "android-arm64-v8a libggml-base.so 1"
expect nothing-built 0 "$E"
expect_out nothing-message 'no native libraries built'

# Without KGGML_STRIP the NDK's llvm-strip is found through ANDROID_NDK_ROOT or ANDROID_HOME/ndk/<version>.
N="$T/ndk"
mkdir -p "$N/sdk/ndk/27.2/toolchains/llvm/prebuilt/host/bin"
cp "$T/strip" "$N/sdk/ndk/27.2/toolchains/llvm/prebuilt/host/bin/llvm-strip"
lib "$N" build/native-android-jniLibs/arm64-v8a/libggml-base.so 1
budget "$N" "android-arm64-v8a libggml-base.so 1"
KGGML_STRIP="" ANDROID_NDK_HOME="" ANDROID_NDK_ROOT="" ANDROID_SDK_ROOT="" ANDROID_HOME="$N/sdk" PATH="/usr/bin:/bin" \
  expect ndk-from-android-home 0 "$N"
KGGML_STRIP="" ANDROID_NDK_HOME="" ANDROID_NDK_ROOT="$N/sdk/ndk/27.2" ANDROID_SDK_ROOT="" ANDROID_HOME="" PATH="/usr/bin:/bin" \
  expect ndk-from-ndk-root 0 "$N"

# The checked-in budget file parses and names only known platforms.
if python3 -I - "${REPO_ROOT}/scripts/ci/native-size-budget.txt" <<'PY'
import re, sys
platform = re.compile(r"^(android-(arm64-v8a|x86_64)|(linux|macos|windows)-(x86_64|aarch64)|apple-(ios-arm64|ios-arm64-simulator|macos-arm64))$")
seen = set()
for number, raw in enumerate(open(sys.argv[1], encoding="utf-8"), 1):
    line = raw.split("#", 1)[0].split()
    if not line:
        continue
    if len(line) != 3 or not line[2].isdigit() or not platform.match(line[0]) or (line[0], line[1]) in seen:
        print(f"FAIL checked-in-budget: line {number}: {raw.strip()}")
        sys.exit(1)
    seen.add((line[0], line[1]))
PY
then echo "ok   checked-in-budget"; else fails=$((fails + 1)); fi

if [[ $fails -eq 0 ]]; then
  echo "native-size-report: all tests passed"
else
  echo "native-size-report: $fails failure(s)"
  exit 1
fi
