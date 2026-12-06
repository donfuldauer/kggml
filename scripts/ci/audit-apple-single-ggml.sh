#!/usr/bin/env bash
# Asserts that each linked Apple binary holds exactly ONE copy of ggml (issue #285): a Kotlin framework (static archive
# or dynamic Mach-O) or test executable that links Kggml's Apple klibs, e.g. the showcase's framework with every engine.
# ggml comes only from :kggml-runtime's prelinked libkggml_runtime.a; each engine's archive leaves it unresolved, so
# a second definition means an engine (or something else) embedded its own ggml.
#
# Checked symbols, each defined globally exactly once: _ggml_init, _ggml_backend_cpu_reg, _gguf_init_from_file
# (local copies, such as the CPU static variants' private ggml-cpu, are allowed).
#
# Usage: scripts/ci/audit-apple-single-ggml.sh <binary>...   (KGGML_NM overrides the nm command, for the tests)
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <binary>..." >&2
  exit 2
fi
nm_cmd="${KGGML_NM:-nm}"
status=0
for binary in "$@"; do
  if [[ ! -f "${binary}" ]]; then
    echo "FAIL: ${binary} does not exist" >&2
    status=1
    continue
  fi
  # Every GLOBAL definition (upper-case nm type, not U) of every member (archive) or of the image. Local copies do not
  # count: the iOS CPU static variants each carry a private ggml-cpu (ggml_backend_cpu_reg & co. made local, #161).
  symbols="$("${nm_cmd}" "${binary}" 2>/dev/null | awk 'NF >= 3 && $2 ~ /^[A-TV-Z]$/ {print $3}')"
  for sym in _ggml_init _ggml_backend_cpu_reg _gguf_init_from_file; do
    count="$(grep -cx -- "${sym}" <<<"${symbols}" || true)"
    if [[ "${count}" != 1 ]]; then
      echo "FAIL: ${binary}: ${sym} is defined ${count} times (expected exactly one ggml)" >&2
      status=1
    fi
  done
  if [[ "${status}" == 0 ]]; then
    echo "ok: ${binary}: one ggml"
  fi
done
exit "${status}"
