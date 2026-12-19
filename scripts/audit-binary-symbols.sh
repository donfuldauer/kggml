#!/usr/bin/env bash
# Binary symbol leakage audit for :samples:whisper-only-minimal (AGENTS.md §2.1).
#
# Asserts that a shipped artifact contains
#   1. zero llama.cpp / libmtmd / stable-diffusion.cpp symbols, native libraries or Kotlin classes, and
#   2. single-symbol ggml linkage. Android / ELF: every ggml_* / gguf_* symbol is defined by exactly one binary (the
#      :kggml-runtime ggml libraries), and every Kggml engine binary links those libraries dynamically. The Android
#      ggml CPU backend variants (libggml-cpu-<variant>.so, issue #159) are alternatives the runtime loads exactly one
#      of, so they count as one binary: they may define the same symbols as each other, but not as anything else.
#      iOS: the app's linked Kotlin framework holds the static Kggml libraries of the klibs (issue #285), so it must
#      define ggml_init exactly once (one ggml copy) and no global ggml_* / gguf_* symbol twice, plus the whisper
#      engine (whisper_full_with_state, kggml_whisper_transcribe).
#
# Usage:
#   scripts/audit-binary-symbols.sh apk <app.apk> [abi ...]
#       Android APK: extracts lib/<abi>/*.so (default: every ABI in the APK; apkanalyzer lists the files when
#       it is on PATH, unzip otherwise) and the dex files. ELF checks use readelf + nm (llvm-* fallbacks).
#   scripts/audit-binary-symbols.sh ios <path> [path ...]
#       iOS: each path is one linked Kotlin framework (.framework; static archive or dylib, by the framework's
#       isStatic) or its bare binary, audited on its own (one per target, e.g. iosArm64 and iosSimulatorArm64). Uses
#       nm (llvm-nm on Linux), which lists every member of a static archive.
#   scripts/audit-binary-symbols.sh elf <dir> [dir ...]
#       Every ELF *.so / *.so.<version> file (not symlinks) in the given directories is audited as one set
#       (host builds, tests).
#   scripts/audit-binary-symbols.sh jars <dir>
#       JVM desktop: every *.jar in <dir> (the app jar plus its runtime classpath) must carry no llama / diffusion /
#       GPU add-on classes and no such native library; at least one jar must carry com.donfuldauer.kggml.whisper
#       classes. Uses unzip -Z1 (or jar tf). On Linux, the host platform's bundled ELF libraries (kggml/native/
#       linux-<arch>/, when they include the whisper engine) are audited as one set, like an APK's ABI (issue #389).
#
# Exit status: 0 when the audit passes, 1 on any violation (the offending symbols are printed), 2 on usage
# errors. Shared by .github/workflows/ci.yml and ./scripts/ci-local.sh; tested by
# scripts/tests/test-audit-binary-symbols.sh.
set -euo pipefail
# Portable to the macOS system bash 3.2 (no mapfile / associative arrays; empty "${a[@]}" is guarded).

# Symbols / names that must never appear in a whisper-only artifact. ggml_* / gguf_* symbols are exempt (the
# ggml CPU backend exports e.g. ggml_cpu_has_llamafile); their uniqueness is checked separately. ggml's own
# llamafile sgemm kernels (GGML_LLAMAFILE) are not llama.cpp and are allowed as well.
FORBIDDEN_SYMBOL_RE='llama|mtmd|stable_?diffusion|diffusion_?engine|kggml_diffusion|kggml_upscaler|(^|_)(new|free)_sd_ctx|(^|_)sd_(ctx|image|img_gen|vid_gen|get_system_info)|(^|_)(txt2img|img2img|upscaler_ctx)|kggml_transcribe|^_?transcribe_|10transcribe[0-9]'
# The ESRGAN upscaler (kggml-upscaler, #292), the transcribe.cpp speech-to-text engine (kggml-transcribe, #402: its
# C ABI, transcribe.cpp's transcribe_* API and its transcribe:: namespace, never whisper's kggml_whisper_transcribe*)
# and the GPU backend add-ons (kggml-runtime-vulkan, kggml-runtime-opencl) are opt-in and never part of the minimal
# sample either.
FORBIDDEN_LIB_RE='(llama|mtmd|stable-diffusion|stable_diffusion|diffusion|upscaler|transcribe|ggml-vulkan|ggml-opencl)'
FORBIDDEN_CLASS_RE='com/donfuldauer/kggml/(llama|diffusion|upscaler|transcribe|runtime/vulkan|runtime/opencl)/|com\.donfuldauer\.kggml\.(llama|diffusion|upscaler|transcribe|runtime\.vulkan|runtime\.opencl)\.'
GGML_SYMBOL_RE='^_?(ggml|gguf)_'
ALLOWED_SYMBOL_RE='llamafile'

failures=0
fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}
die() {
  echo "FAIL: $*" >&2
  exit 1
}
usage() {
  sed -n '2,34p' "$0" >&2
  exit 2
}

pick_tool() {
  local t
  for t in "$@"; do
    if command -v "${t}" >/dev/null 2>&1; then
      echo "${t}"
      return 0
    fi
  done
  return 1
}

# llvm-nm reads ELF and Mach-O; GNU nm (Linux) reads only ELF, Apple's nm (macOS) both. $NM overrides.
NM="${NM:-$(pick_tool llvm-nm nm)}" || die "nm not found"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# Defined symbol names of a binary (static + dynamic tables, any binding, so a hidden static copy is caught).
# Dies when nm cannot read the file at all (e.g. GNU nm on Mach-O), so an unreadable binary never passes.
defined_symbols() {
  local f="$1" static dynamic static_rc=0 dynamic_rc=0
  static="$("${NM}" --defined-only "${f}" 2>/dev/null)" || static_rc=$?
  dynamic="$("${NM}" -D --defined-only "${f}" 2>/dev/null)" || dynamic_rc=$?
  if [[ ${static_rc} -ne 0 && ${dynamic_rc} -ne 0 ]]; then
    die "${NM} cannot read $(basename "${f}") (${f}); a Mach-O audit needs llvm-nm or the macOS nm"
  fi
  printf '%s\n%s\n' "${static}" "${dynamic}" | awk 'NF >= 3 {print $NF}' | sort -u
}

# Prints forbidden (llama / mtmd / stable-diffusion) symbol names found in the symbol list on stdin.
forbidden_in() { grep -Ev "${GGML_SYMBOL_RE}" | grep -Eiv "${ALLOWED_SYMBOL_RE}" | grep -Ei "${FORBIDDEN_SYMBOL_RE}" || true; }

# Checks one set of binaries that are loaded together (one Android ABI / one set of ELF directories).
#   $1 label, $2 file listing the binaries (one path per line), $3 linkage mode (elf: readelf -d).
audit_set() {
  local label="$1" list="$2" mode="$3"
  local f base defs bad
  local -a bins=()
  local line
  while IFS= read -r line; do
    if [[ -n "${line}" ]]; then bins+=("${line}"); fi
  done <"${list}"
  [[ ${#bins[@]} -gt 0 ]] || {
    fail "${label}: no native binaries found"
    return
  }

  local ggml_owners="" have_ggml=0 have_whisper=0 tmp_exports="${WORK}/ggml-defs.tsv"
  : >"${tmp_exports}"
  for f in "${bins[@]}"; do
    base="$(basename "${f}")"
    if grep -Eqi "${FORBIDDEN_LIB_RE}" <<<"${base}"; then fail "${label}: forbidden native library ${base}"; fi
    defs="$(defined_symbols "${f}")"
    bad="$(forbidden_in <<<"${defs}")"
    if [[ -n "${bad}" ]]; then
      head -n 20 <<<"${bad}" >&2
      fail "${label}: ${base} defines $(wc -l <<<"${bad}") llama / mtmd / stable-diffusion symbol(s)"
    fi
    grep -Eq '^_?whisper_full_with_state$' <<<"${defs}" && have_whisper=1
    # Every ggml_* / gguf_* definition, tagged with its owner, for the single-definition check. CPU backend variants
    # share one owner tag (only one of them is ever loaded).
    local owner="${base}"
    if [[ "${base}" =~ ^libggml-cpu-.+\.so$ ]]; then owner="libggml-cpu-<variants>"; fi
    grep -E "${GGML_SYMBOL_RE}" <<<"${defs}" | sed "s|\$|	${owner}|" >>"${tmp_exports}" || true
    if grep -Eq '^_?ggml_init$' <<<"${defs}"; then
      ggml_owners+="${base} "
      have_ggml=1
    fi
  done

  # Single-symbol ggml linkage: each ggml/gguf symbol name is defined by exactly one binary.
  local dups
  dups="$(sort -u "${tmp_exports}" | awk -F'\t' '{n[$1]++; o[$1]=o[$1] " " $2} END {for (s in n) if (n[s] > 1) print s ":" o[s]}' | sort)"
  if [[ -n "${dups}" ]]; then
    head -n 20 <<<"${dups}" >&2
    fail "${label}: $(wc -l <<<"${dups}") ggml symbol(s) defined in more than one binary (duplicate ggml copy)"
  fi
  [[ ${have_ggml} -eq 1 ]] || fail "${label}: no binary defines ggml_init (ggml runtime missing)"
  [[ ${have_whisper} -eq 1 ]] || fail "${label}: no binary defines whisper_full_with_state (whisper engine missing)"

  # Engine binaries (anything that is not a ggml library itself) must load ggml dynamically.
  for f in "${bins[@]}"; do
    base="$(basename "${f}")"
    case "${base}" in
      libkggml_whisper.so | libkggml_whisper.so.*)
        local deps
        deps="$(linked_libraries "${f}" "${mode}")"
        grep -Eq '(^|/)(lib)?ggml(\.|$)' <<<"${deps}" \
          || fail "${label}: ${base} does not link the :kggml-runtime ggml library dynamically"
        ;;
    esac
  done
  echo "${label}: $(echo "${ggml_owners}" | xargs) own ggml; ${#bins[@]} binaries checked"
}

# The shared libraries an ELF binary links (DT_NEEDED). $2 is the audit_set mode (elf only).
linked_libraries() {
  local f="$1" tool
  [[ "$2" == elf ]] || die "linked_libraries: unsupported mode $2"
  tool="$(pick_tool readelf llvm-readelf)" || die "readelf not found"
  "${tool}" -d "${f}" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p'
}

is_elf() { [[ "$(head -c 4 "$1" | od -An -c | tr -d ' ')" == '177ELF' ]]; }

audit_apk() {
  local apk="$1"
  shift
  [[ -f "${apk}" ]] || die "APK not found: ${apk}"
  local work="${WORK}"

  local entries
  if command -v apkanalyzer >/dev/null 2>&1 && apkanalyzer files list "${apk}" >"${work}/files.txt" 2>/dev/null; then
    entries="$(sed 's|^/||' "${work}/files.txt")"
  else
    entries="$(unzip -Z1 "${apk}")"
  fi
  local -a abis=()
  if [[ $# -gt 0 ]]; then abis=("$@"); fi
  if [[ ${#abis[@]} -eq 0 ]]; then
    local abi_line
    while IFS= read -r abi_line; do
      if [[ -n "${abi_line}" ]]; then abis+=("${abi_line}"); fi
    done < <(sed -n 's|^lib/\([^/]*\)/[^/]*\.so$|\1|p' <<<"${entries}" | sort -u)
  fi
  [[ ${#abis[@]} -gt 0 ]] || die "${apk}: contains no native libraries (build with -Pkggml.bundleNative=true)"

  local lib
  while read -r lib; do
    [[ -n "${lib}" ]] || continue
    if grep -Eqi "${FORBIDDEN_LIB_RE}" <<<"$(basename "${lib}")"; then fail "apk: forbidden native library ${lib}"; fi
  done < <(grep -E '^lib/.*\.so$' <<<"${entries}" || true)

  unzip -q -o "${apk}" 'lib/*' 'classes*.dex' -d "${work}" 2>/dev/null || unzip -q -o "${apk}" 'lib/*' -d "${work}"
  local abi
  for abi in "${abis[@]}"; do
    [[ -d "${work}/lib/${abi}" ]] || {
      fail "apk: no lib/${abi}/ in ${apk}"
      continue
    }
    find "${work}/lib/${abi}" -maxdepth 1 -name '*.so' | sort >"${work}/${abi}.list"
    audit_set "apk/${abi}" "${work}/${abi}.list" elf
  done

  # Kotlin/Java code: no llama / diffusion engine classes in the dex files (and the whisper engine is present,
  # so the scan is not vacuous).
  local dex bad have_whisper_classes=0
  for dex in "${work}"/classes*.dex; do
    [[ -f "${dex}" ]] || continue
    LC_ALL=C grep -aq 'Lcom/donfuldauer/kggml/whisper/' "${dex}" && have_whisper_classes=1
    bad="$(LC_ALL=C grep -aoE "${FORBIDDEN_CLASS_RE}[A-Za-z0-9_$/]*" "${dex}" | sort -u || true)"
    if [[ -n "${bad}" ]]; then
      head -n 20 <<<"${bad}" >&2
      fail "apk: $(basename "${dex}") contains Kggml llama / diffusion classes"
    fi
  done
  [[ ${have_whisper_classes} -eq 1 ]] || fail "apk: no dex file contains com.donfuldauer.kggml.whisper classes"
}

# Audits one linked iOS binary: the Kotlin framework of an app (static archive or dylib) or a bare Mach-O file.
audit_ios_binary() {
  local path="${1%/}" bin label listing rc=0
  case "${path}" in
    *.framework) bin="${path}/$(basename "${path}" .framework)" ;;
    *) bin="${path}" ;;
  esac
  [[ -f "${bin}" ]] || die "not found: ${bin}"
  label="ios/$(basename "${bin}")"
  # "<type> <name>" per definition, every archive member included (a duplicate copy shows up as a second line).
  listing="$("${NM}" --defined-only "${bin}" 2>/dev/null)" || rc=$?
  [[ ${rc} -eq 0 ]] || die "${NM} cannot read ${bin}; a Mach-O audit needs llvm-nm or the macOS nm"
  local defs="${WORK}/ios-defs.txt"
  awk 'NF >= 3 {print $(NF - 1), $NF}' <<<"${listing}" >"${defs}"
  [[ -s "${defs}" ]] || die "${label}: no defined symbols (not a linked binary?)"

  local bad
  bad="$(awk '{print $2}' "${defs}" | sort -u | forbidden_in)"
  if [[ -n "${bad}" ]]; then
    head -n 20 <<<"${bad}" >&2
    fail "${label}: defines $(wc -l <<<"${bad}") llama / mtmd / stable-diffusion symbol(s)"
  fi

  # One ggml: ggml_init defined exactly once (any binding, so a hidden second copy counts), and no global ggml_* /
  # gguf_* symbol defined twice (weak definitions, W / V, may repeat).
  local inits dups
  inits="$(awk '$2 ~ /^_?ggml_init$/' "${defs}" | wc -l | tr -d ' ')"
  if [[ "${inits}" -eq 0 ]]; then
    fail "${label}: does not define ggml_init (ggml runtime missing)"
  elif [[ "${inits}" -gt 1 ]]; then
    fail "${label}: defines ggml_init ${inits} times (duplicate ggml copy)"
  fi
  dups="$(awk '$1 ~ /^[A-Z]$/ && $1 != "W" && $1 != "V" {print $2}' "${defs}" | grep -E "${GGML_SYMBOL_RE}" \
    | sort | uniq -d || true)"
  if [[ -n "${dups}" ]]; then
    head -n 20 <<<"${dups}" >&2
    fail "${label}: $(wc -l <<<"${dups}") global ggml symbol(s) defined more than once (duplicate ggml copy)"
  fi

  local sym
  for sym in whisper_full_with_state kggml_whisper_transcribe; do
    # awk alone (no `| grep -q`: grep exiting at the first match would SIGPIPE awk and fail the pipeline).
    awk -v re="^_?${sym}\$" '$2 ~ re {found = 1} END {exit !found}' "${defs}" \
      || fail "${label}: does not define ${sym} (whisper engine missing)"
  done
  echo "${label}: one ggml, whisper present, $(wc -l <"${defs}" | tr -d ' ') definitions checked"
}

audit_ios() {
  [[ $# -gt 0 ]] || usage
  local p
  for p in "$@"; do
    [[ -e "${p}" ]] || die "not found: ${p}"
    audit_ios_binary "${p}"
  done
}

audit_jars() {
  [[ $# -eq 1 && -d "$1" ]] || usage
  local jar entries bad have_whisper_classes=0 count=0
  for jar in "$1"/*.jar; do
    [[ -f "${jar}" ]] || continue
    count=$((count + 1))
    entries="$(unzip -Z1 "${jar}" 2>/dev/null || jar tf "${jar}")"
    grep -q '^com/donfuldauer/kggml/whisper/' <<<"${entries}" && have_whisper_classes=1
    bad="$(grep -E "^(${FORBIDDEN_CLASS_RE})" <<<"${entries}" || true)"
    if [[ -n "${bad}" ]]; then
      head -n 20 <<<"${bad}" >&2
      fail "jars: $(basename "${jar}") contains Kggml llama / diffusion / GPU add-on classes"
    fi
    while IFS= read -r lib; do
      [[ -n "${lib}" ]] || continue
      if grep -Eqi "${FORBIDDEN_LIB_RE}" <<<"$(basename "${lib}")"; then
        fail "jars: $(basename "${jar}") carries forbidden native library ${lib}"
      fi
    done < <(grep -E '\.(so|dylib|dll)$' <<<"${entries}" || true)
  done
  [[ ${count} -gt 0 ]] || die "jars: no *.jar in $1"
  [[ ${have_whisper_classes} -eq 1 ]] || fail "jars: no jar contains com.donfuldauer.kggml.whisper classes"
  audit_jar_natives "$1"
}

# The host Linux platform's ELF libraries the jars bundle (/kggml/native/linux-<arch>/: the runtime's and, since
# issue #389, the whisper engine's) are extracted next to each other and loaded together, so they are audited as one
# set like an APK's ABI: no llama / mtmd / stable-diffusion symbol, one ggml, whisper linking it dynamically. Only when
# the set holds the whisper engine (jars built without -Pkggml.bundleNative carry none), and only the host's
# architecture, which every nm reads.
audit_jar_natives() {
  local dir="$1" arch platform natives list jar f entries
  [[ "$(uname -s)" == Linux ]] || return 0
  arch="$(uname -m)"
  [[ "${arch}" != arm64 ]] || arch=aarch64
  platform="linux-${arch}"
  natives="${WORK}/jar-natives"
  mkdir -p "${natives}"
  for jar in "${dir}"/*.jar; do
    [[ -f "${jar}" ]] || continue
    # A jar without this platform's natives is fine; one that lists them must extract cleanly (a corrupt entry
    # would otherwise leave an empty file that is skipped as non-ELF and pass the audit).
    entries="$(unzip -Z1 "${jar}" 2>/dev/null)" || die "jars: cannot list ${jar}"
    grep -q "^kggml/native/${platform}/." <<<"${entries}" || continue
    unzip -qo "${jar}" "kggml/native/${platform}/*" -d "${natives}" >/dev/null \
      || fail "jars: cannot extract kggml/native/${platform}/ from ${jar##*/}"
  done
  list="${WORK}/jar-natives.list"
  : >"${list}"
  for f in "${natives}/kggml/native/${platform}"/*; do
    if [[ -f "${f}" ]] && is_elf "${f}"; then echo "${f}" >>"${list}"; fi
  done
  if grep -Eq '/libkggml_whisper\.so(\.[0-9]+)*$' "${list}"; then
    audit_set "jars:${platform}" "${list}" elf
  fi
}

audit_elf_dirs() {
  [[ $# -gt 0 ]] || usage
  local list="${WORK}/elf.list"
  local d f
  for d in "$@"; do
    [[ -d "${d}" ]] || die "not a directory: ${d}"
    for f in "${d}"/*.so "${d}"/*.so.*; do
      [[ -f "${f}" && ! -L "${f}" ]] || continue
      if is_elf "${f}"; then echo "${f}"; fi
    done
  done | sort >"${list}"
  audit_set "elf" "${list}" elf
}

mode="${1:-}"
[[ -n "${mode}" ]] || usage
shift
case "${mode}" in
  apk)
    [[ $# -ge 1 ]] || usage
    audit_apk "$@"
    ;;
  ios) audit_ios "$@" ;;
  elf) audit_elf_dirs "$@" ;;
  jars) audit_jars "$@" ;;
  -h | --help) usage ;;
  *)
    echo "unknown mode '${mode}'" >&2
    usage
    ;;
esac

if [[ ${failures} -gt 0 ]]; then
  echo "binary symbol audit: FAILED (${failures} violation(s))" >&2
  exit 1
fi
echo "binary symbol audit: OK (no llama / stable-diffusion symbols; single ggml definition)"
