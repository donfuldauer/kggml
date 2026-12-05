#!/usr/bin/env bash
# Regression test for scripts/issue-milestone.sh against a fake `gh` (no network, no GitHub).
#
# Each case writes milestones ("<number>\t<title>" per open milestone), releases (published tag names), issue (issue
# #7's current milestone, "<number>\t<title>" or empty) and pr (PR #8's) into the fake's state directory. The fake
# answers the REST calls the script makes and records every PATCH ("#<n> milestone=<m>", or "milestone <n>
# state=closed" for `close`, whose milestones rows carry a third field, the open issue count) in patches.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/issue-milestone.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"
cat >"$T/bin/gh" <<'GH'
#!/usr/bin/env bash
set -euo pipefail
d="${STATE_DIR}"
method=GET
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -X) method="$2"; shift 2 ;;
    --jq) jq="$2"; shift 2 ;;
    -F | -f) field="$2"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
path="${args[1]}"
case "${method} ${path}" in
  "GET repos/o/r/milestones?state=open&per_page=100&page=1") cat "$d/milestones" ;;
  "GET repos/o/r/milestones?"*) ;;
  "GET repos/o/r/releases?per_page=100") cat "$d/releases" ;;
  "GET repos/o/r/issues/"[78])
    f="$d/item.${path##*/}"
    case "${jq}" in
      *number*\\t*) [[ -s "$f" ]] && cat "$f" || true ;;
      *number*) cut -f1 "$f" ;;
      *) cut -f2 "$f" ;;
    esac
    ;;
  "PATCH repos/o/r/issues/"[78])
    echo "#${path##*/} ${field}" >>"$d/patches"
    number="${field#milestone=}"
    grep "^${number}"$'\t' "$d/milestones" >"$d/item.${path##*/}"
    ;;
  "PATCH repos/o/r/milestones/"*)
    echo "milestone ${path##*/} ${field}" >>"$d/patches"
    echo "${field#state=}"
    ;;
  *) echo "fake gh: unexpected ${method} ${path}" >&2; exit 9 ;;
esac
GH
chmod +x "$T/bin/gh"

fails=0
# run_case <name> <milestones> <releases> <issue> <pr> <expected stdout> <expected patches> <command...>
run_case() {
  local name="$1" milestones="$2" releases="$3" issue="$4" pr="$5" expected="$6" patches="$7"
  shift 7
  local d="$T/$name"
  mkdir -p "$d"
  printf '%b' "${milestones}" >"$d/milestones"
  printf '%b' "${releases}" >"$d/releases"
  printf '%b' "${issue}" >"$d/item.7"
  printf '%b' "${pr}" >"$d/item.8"
  : >"$d/patches"
  local out
  if out="$(STATE_DIR="$d" GH_REPO=o/r PATH="$T/bin:$PATH" "$SCRIPT" "$@" 2>"$d/err")" \
    && [[ "${out}" == "${expected}" ]] && [[ "$(tr '\n' ' ' <"$d/patches" | sed 's/ $//')" == "${patches}" ]]; then
    echo "ok   ${name}"
  else
    echo "FAIL ${name}: stdout '${out}' (want '${expected}'), patches '$(tr '\n' ' ' <"$d/patches")' (want '${patches}')"
    cat "$d/err"
    fails=$((fails + 1))
  fi
}

latest="$(sed -n 's/^LATEST_RELEASE=//p' "$REPO_ROOT/gradle.properties")"
IFS=. read -r major minor _ <<<"${latest}"
next="v${major}.$((minor + 1)).0"
later="v${major}.$((minor + 2)).0"
current="v${latest}"

run_case next-picks-lowest-unreleased "3\t${later}\n2\t${next}\n1\t${current}\n4\tRoadmap\n" "${current}\n" "" "" \
  "${next}" "" next
run_case next-none-when-only-released "1\t${current}\n" "${current}\n" "" "" "" "" next
run_case next-skips-published-release "2\t${next}\n3\t${later}\n" "${current}\n${next}\n" "" "" "${later}" "" next
run_case assign-sets-milestone "1\t${current}\n2\t${next}\n" "${current}\n" "" "" "${next}" "#7 milestone=2" assign 7
run_case assign-replaces-other-milestone "2\t${next}\n3\t${later}\n" "" "3\t${later}" "" "${next}" "#7 milestone=2" assign 7
run_case assign-keeps-existing "2\t${next}\n" "" "2\t${next}" "" "${next}" "" assign 7
run_case assign-also-sets-the-pr "2\t${next}\n" "" "2\t${next}" "" "${next}" "#8 milestone=2" assign 7 8
run_case assign-noop-without-milestone "4\tRoadmap\n" "" "" "" "" "" assign 7 8
run_case copy-gives-pr-the-issue-milestone "2\t${next}\n3\t${later}\n" "" "3\t${later}" "" "${later}" "#8 milestone=3" copy 7 8
run_case copy-keeps-pr-milestone "3\t${later}\n" "" "3\t${later}" "3\t${later}" "${later}" "" copy 7 8
run_case copy-noop-without-issue-milestone "2\t${next}\n" "" "" "" "" "" copy 7 8
run_case close-closes-the-release-milestone "2\t${next}\t0\n3\t${later}\t1\n" "" "" "" "${next}" \
  "milestone 2 state=closed" close "${next}"
run_case close-with-open-issues-still-closes "3\t${later}\t2\n" "" "" "" "${later}" "milestone 3 state=closed" \
  close "${later}"
run_case close-noop-without-milestone "3\t${later}\t0\n4\tRoadmap\t0\n" "" "" "" "" "" close "${next}"
run_case close-noop-without-open-milestones "" "" "" "" "" "" close "${next}"

# A tag that is not v<MAJOR.MINOR.PATCH> is a usage error and changes nothing.
if STATE_DIR="$T/none" GH_REPO=o/r PATH="$T/bin:$PATH" "$SCRIPT" close main >/dev/null 2>&1; then
  echo "FAIL close-rejects-non-release-tag: exit 0"
  fails=$((fails + 1))
else
  echo "ok   close-rejects-non-release-tag"
fi

if [[ $fails -eq 0 ]]; then
  echo "issue-milestone: all tests passed"
else
  echo "issue-milestone: $fails failure(s)"
  exit 1
fi
