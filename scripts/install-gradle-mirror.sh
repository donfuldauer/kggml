#!/usr/bin/env bash
# Installs scripts/gradle/maven-central-mirror.init.gradle.kts into the Gradle user home so every Gradle build
# in a Claude Code cloud session reads Maven Central through a mirror (Central answers the shared cloud egress IPs
# with HTTP 429): the self-hosted one in KGGML_GRADLE_MIRROR_URL while it answers, else Google's public mirror.
# Run by the .claude/settings.json SessionStart hook. Idempotent and quiet.
#
# Does nothing outside cloud sessions (CLAUDE_CODE_REMOTE != true), so CI and contributors' machines keep
# resolving from Maven Central directly. KGGML_GRADLE_MIRROR=1 forces the install, KGGML_GRADLE_MIRROR=0 skips it.
set -euo pipefail

case "${KGGML_GRADLE_MIRROR:-}" in
  0) exit 0 ;;
  1) ;;
  *) [[ "${CLAUDE_CODE_REMOTE:-}" == "true" ]] || exit 0 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
src="${REPO_ROOT}/scripts/gradle/maven-central-mirror.init.gradle.kts"
dest_dir="${GRADLE_USER_HOME:-${HOME}/.gradle}/init.d"
dest="${dest_dir}/maven-central-mirror.init.gradle.kts"

if ! cmp -s "${src}" "${dest}" 2>/dev/null; then
  mkdir -p "${dest_dir}"
  cp "${src}" "${dest}"
  echo "gradle: Maven Central mirror init script installed (${dest})"
fi
