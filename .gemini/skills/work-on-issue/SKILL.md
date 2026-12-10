---
name: work-on-issue
description: Autonomous end-to-end GitHub issue-to-PR workflow for Kggml. Handles "work on next issue" or "work on issue #X" using standard gh, git, ./gradlew, and ctest CLI commands across Claude Code, Gemini/Antigravity, and OpenAI Codex.
---

# Skill: `work-on-issue`

Execute a Kggml GitHub issue from selection through implementation, verification, PR review, merge-commit merge, release milestone, and downstream DAG unblocking using strictly standard CLI tools (`gh`, `git`, `./gradlew`, `ctest`).

## Trigger Forms

- `"work on next issue"` — select the open issue whose status is **Todo** that comes first by release milestone, then priority label, then lowest number (Step 1), with zero open blocking issues (GitHub issue dependencies, "Blocked by" relations) and no `human-action` label. Issues in **Backlog** (or any other status) are ignored, and so are issues labelled `human-action` (work only the owner can do: settings, accounts, decisions, external forms).
- `"work on issue #X"` — verify issue `#X` is open, in **Todo**, has no `human-action` label, and every issue blocking it (GitHub issue dependencies) is closed.

The status is the issue's GitHub status field (Backlog, Todo, In progress, In review, Done, Not planned, Duplicate), not a label. Read and set it with `scripts/issue-status.sh` (`get <N>`, `set <N> "<status>"`, `list "<status>"`).

## Standing Authorization (all harnesses)

Invoking this skill is the user's explicit, standing authorization to run the **entire** workflow end to end, including pushing the feature branch, opening the PR, **merging it into `main` with a merge commit**, and moving the issue through its statuses. Do **not** stop to ask for confirmation before merging. The agent performs the merge itself as soon as every gate in Step 4 passes.

Stop and report to the user instead of merging **only** when:
- a required CI check is failing and cannot be fixed within the issue's scope (runners that fail, hang or time out are not failures to escalate: follow AGENTS.md "When a runner fails or hangs");
- the PR has a merge conflict that cannot be resolved cleanly;
- a human reviewer has requested changes that are still unresolved.

A missing CodeRabbit review (rate limit, review/plan limit, outage, skipped review, or no review of the head within 15 minutes of green CI) is **never** a reason to stop or wait for a review: follow AGENTS.md "When CodeRabbit is rate-limited or unavailable": once every thread is resolved and every other gate passes, comment `@coderabbitai approve` and merge after the approval arrives (not needed when another approving review already satisfies the ruleset for the head). Never merge with `--admin`; if the approval does not arrive within 15 minutes, escalate to the user as an approval gate.

Never stop, wait, or leave a PR open for manual or physical-device testing (AGENTS.md Section 3, "Deferred Manual & Physical Verification"). Those checks are deferred to the owner's acceptance pass before a release: document the procedure, add a line to `docs/MANUAL_VERIFICATION.md`, and merge on the automated gates.

---

## Step 1: Issue Selection & Atomic Claiming

1. **Select the target issue:**
   ```bash
   # For "work on next issue": open issues in Todo (Backlog is ignored), then each candidate's labels and milestone
   ./scripts/issue-status.sh list Todo
   gh api repos/donfuldauer/kggml/issues/<N> --jq '{number, title, labels: [.labels[].name], milestone: .milestone.title, assignees: [.assignees[].login]}'
   # For "work on issue #X": it must be in Todo
   ./scripts/issue-status.sh get <N>
   ```
   Drop every candidate labelled `human-action`: only the owner can do it. If `#X` is not in Todo or is labelled `human-action`, stop and report that instead of working on it. Order the remaining candidates by these keys, in turn, and take the first one with zero open blocking issues (Step 1.2):
   1. **Release milestone:** issues in a release milestone (`v<MAJOR.MINOR.PATCH>`) first, the lowest version first (every eligible `v0.2.0` issue before any `v0.3.0` issue). Issues with no milestone, or with a milestone that is not a release, come last: take one only when no issue in a release milestone is eligible.
   2. **Priority label,** within the same milestone: `priority:high`, then `priority:medium`, then `priority:low`; an issue with no `priority:*` label counts as `priority:medium`.
   3. **Issue number,** lowest first.

   The historical `phase-*` labels do not affect the order. An issue skipped for an open blocker does not stop the search: take the next issue in the order.

2. **Verify dependencies:**
   Blockers are GitHub issue dependencies ("Blocked by" relations), not text in the issue body. List the issues blocking `#<N>` that are still open:
   ```bash
   gh api "repos/donfuldauer/kggml/issues/<N>/dependencies/blocked_by?per_page=100" \
     --jq '[.[] | select(.state == "open") | .number]'
   ```
   It must print `[]`. If any blocker is still `OPEN`, skip the issue (for `"work on next issue"`, try the next one) or stop and report the blocker, without changing its status.

3. **Claim the issue:** first re-read its status and labels; if it is no longer Todo, another session claimed it meanwhile, and if it now has `human-action`, the owner reserved it. In either case pick the next issue (or, for `#X`, stop and report). Moving the issue to In progress is what keeps other sessions off it, so do it before anything else. If `set` fails, stop and report instead of working on the issue unclaimed.
   ```bash
   ./scripts/issue-status.sh get <N>   # must still print Todo
   gh api repos/donfuldauer/kggml/issues/<N> --jq '[.labels[].name] | index("human-action")'   # must print null
   ./scripts/issue-status.sh set <N> "In progress"
   gh api -X POST repos/donfuldauer/kggml/issues/<N>/assignees -f "assignees[]=$(gh api user --jq .login)" >/dev/null
   gh api repos/donfuldauer/kggml/issues/<N>/comments \
     -f body="Claimed issue #<N>. Starting triage and implementation on branch \`feat/issue-<N>-<slug>\`." >/dev/null
   ```

---

## Step 2: Branching & Sub-Task Delegation

1. **Sync `main` and create the feature branch (`feat/issue-<N>-<slug>`):**
   ```bash
   git fetch origin
   git checkout main
   git pull --ff-only origin main
   git checkout -b feat/issue-<N>-<slug>
   ```
2. **Triage (`issue-triager`):**
   - Delegate to `.agents/agents/issue-triager.md` (or adopt the `issue-triager` role) to inspect the codebase, verify acceptance criteria, identify edge cases, and write an execution blueprint.
3. **Implement (`implementer`):**
   - Delegate to `.agents/agents/implementer.md` to implement all scoped deliverables adhering strictly to `AGENTS.md`.
4. **Test (`tester`):**
   - Delegate to `.agents/agents/tester.md` to author and run unit tests (`commonTest`), CTest/GoogleTest native suites, platform integration tests, binary audits, and Compose UI tests as required by the issue.

---

## Step 3: Local Verification & PR Creation

1. **Run verification gates locally (mandatory before opening the PR and before every later push to it, including auto-fix pushes; a small auto-fix may run `./scripts/ci-local.sh --only <steps>` for the steps it touches):**
   ```bash
   # Runs the same checks as the Linux PR CI jobs (parity, license/docs audits, gitleaks, upstream pins,
   # host builds + CTest, linkage audits, jvmTest, Android cross-compile + audits, sample audit,
   # README snippets, release dry-run). Must end with no FAIL lines.
   ./scripts/ci-local.sh
   # Plus any module-specific commands from AGENTS.md Section 3 that apply, e.g.:
   # ./gradlew check
   # ./gradlew iosSimulatorArm64Test   # macOS hosts only; otherwise covered by the ci.yml macOS job
   ```
   Include the summary block of the last full `ci-local.sh` run in the PR's Verification section. `SKIPPED` steps were not checked locally; CI covers them.
   If the change is one users of the SDK can notice, add its changelog fragment `changelog.d/issue-<N>-<slug>.md` (`changelog.d/README.md`): bullets under `### New APIs` / `### Fixes` / `### Security` / `### Performance` / `### Platforms & distribution` / `### Internal`, each ending with `(#<N>)`, plus an `### Upgrading` bullet for anything users must change (a removed or changed API, a changed default or behaviour). If it adds or removes a known limitation, edit `docs/KNOWN_LIMITATIONS.md`. A change users cannot notice gets a `Changelog: none` trailer in its commit message (or the `no-changelog` PR label) instead; `ci-local.sh` step `changelog` and the `changelog` CI job enforce this.
   If any acceptance criterion needs a person or a physical device, write its procedure (module or sample `README.md`) and add a `- [ ] [#<N>] <check> — <procedure link>` line to `docs/MANUAL_VERIFICATION.md` in this PR; in the PR body mark that item **Deferred to release acceptance**, not as a pending blocker. Do not push to see whether CI passes: fix failures locally first.
2. **Commit, push, and open PR:**
   ```bash
   git status
   git add -A
   ./scripts/install-git-hooks.sh   # idempotent; enables the contributor Co-authored-by hook
   git commit -m "<type>(<scope>): <concise summary> (#<N>)"
   git log -1 --format=%B | grep -iF "Co-authored-by: $(git config kggml.coauthor)"   # must match for agent-authored commits
   git push -u origin feat/issue-<N>-<slug>

   gh pr create \
     --base main \
     --head feat/issue-<N>-<slug> \
     --title "<concise PR title> (#<N>)" \
     --body "Closes #<N>\n\n## Summary\n...\n\n## Verification\n..."
   ./scripts/issue-milestone.sh copy <N> <PR_NUMBER>   # the PR gets the issue's milestone (none: nothing changes)
   ```
3. **Enable auto-fix on the PR immediately (mandatory, do not ask first):**
   As soon as the PR exists, subscribe to its activity so CI failures, review comments, and review requests are delivered back to the agent and fixed autonomously on `feat/issue-<N>-<slug>`.
   - **Claude Code:** call the `subscribe_pr_activity` tool with `owner`, `repo`, and `pullNumber=<PR_NUMBER>` right after `gh pr create` (or the GitHub MCP `create_pull_request`) returns. This is part of opening the PR, not an optional follow-up.
   - **Other harnesses:** use the harness's equivalent PR watch / auto-fix mechanism.
   - **Wait for CI in the turn; never end a turn with a check pending** (AGENTS.md "Waiting for CI"). Subscriptions wake you only for failures, comments, reviews and the merge, and **not** when a check turns green. Right after every push, start `scripts/ci/wait-pr-checks.sh <PR_NUMBER>` (Claude Code: Bash `run_in_background: true`, which re-invokes you when it exits) and act on its exit code:
     - `0` green: Step 4.
     - `1` failed: fix it, or apply the infrastructure rules.
     - `2` deadline: infrastructure failure.
     - `3` no `gh`: poll the GitHub MCP `get_check_runs` every 1–2 min, paced by a background `sleep 90`.
     Do not use 30-minute safety-net check-ins. If a turn has to end with checks pending, schedule one check-in at most 10 minutes out and confirm it exists (`CronList`).
   - Auto-fix pushes only to the PR's own feature branch; it never skips or disables tests to get green, and never force-pushes. Re-run `./scripts/ci-local.sh` (or `--only` the steps the fix touches; `--plan` lists them) before each auto-fix push and batch related fixes into a single push. Auto-fix only makes the PR mergeable; the merge itself happens in Step 4. Unsubscribe (`unsubscribe_pr_activity`) once the PR is merged or closed.
   - **CodeRabbit review threads & re-review:** when addressing CodeRabbit (`coderabbitai`) review feedback, reply on every addressed thread (with the fix commit SHA or concise reason for declining) and **resolve the thread** via GraphQL `resolveReviewThread` regardless of whether you applied or declined the feedback. Each time CodeRabbit feedback resulted in a `CHANGES_REQUESTED` review, also **request another review** (`gh pr comment <PR> --body "@coderabbitai review"`) after pushing any fixes and resolving all addressed threads—repeating if a subsequent round again requests changes—so CodeRabbit can approve the PR (see `AGENTS.md` "Responding to CodeRabbit review feedback"). Do not resolve human reviewer threads.
   - **CodeRabbit rate-limited or unavailable:** if CodeRabbit reports a rate/review/usage limit, skips or fails the review, or has not reviewed the head within 15 minutes of green CI, do not wait for it, poll for it, or re-request more than once per head (never after a rate-limit notice). Address any existing `coderabbitai` threads and continue to Step 4, which gets CodeRabbit's approval with `@coderabbitai approve` before merging (AGENTS.md "When CodeRabbit is rate-limited or unavailable").
4. **Move the issue to In review:**
   ```bash
   ./scripts/issue-status.sh set <N> "In review"
   gh issue comment <N> --body "Opened PR #<PR_NUMBER> with implementation and verification results."
   ```

---

## Step 4: PR Merge & Downstream DAG Unblocking

Perform this step autonomously (see **Standing Authorization**): once the gates below pass, merge without asking the user. If CI is still running, wait for it with `scripts/ci/wait-pr-checks.sh <PR_NUMBER>` (or the MCP poll fallback) as in Step 3.3, up to the deadlines in AGENTS.md "When a runner fails or hangs". A missing event is never a reason to stop waiting; do not end the workflow with an open, green PR. Manual/physical checks recorded in `docs/MANUAL_VERIFICATION.md` are not merge gates.

1. **Verify CI checks pass and the PR is mergeable (no conflicts, no outstanding requested changes).** This includes the `ci.yml` Ubuntu, macOS and Windows checks:
   ```bash
   gh pr checks <PR_NUMBER>
   ```
   If a check is queued past its deadline, lost its runner, was cancelled or timed out, or fails only on macOS/iOS or Windows after two fix pushes, follow AGENTS.md "When a runner fails or hangs": merge on `./scripts/ci-local.sh --full` with the deferred re-run (and, for a platform-only code failure, a follow-up issue) recorded. Never leave the PR waiting on a runner.
2. **Merge with a merge commit** (squash merges are disabled on the repository). If the only thing blocking the merge is the ruleset's required approving review because CodeRabbit is rate-limited or unavailable, comment `@coderabbitai approve` (once per head commit, only after every `coderabbitai` thread is resolved), wait up to 15 minutes for its approval of the head commit (AGENTS.md poll, which prints the approved SHA), then merge exactly that commit with `--match-head-commit` and record `CodeRabbit review unavailable (<reason>): approved with @coderabbitai approve once every thread was resolved` in the PR's Verification section (AGENTS.md "When CodeRabbit is rate-limited or unavailable"). Never merge with `--admin`: if the approval does not arrive, leave the PR open and escalate to the user as an approval gate. Do not delete the remote branch or pass `--delete-branch`: the repository deletes head branches automatically on merge.
   ```bash
   # The commit every gate was checked on (CI, threads, review). Merge exactly it, never with --admin.
   sha=$(gh api repos/donfuldauer/kggml/pulls/<PR_NUMBER> --jq .head.sha)
   # Only when CodeRabbit is rate-limited/unavailable and its missing approval is the sole blocker, instead:
   #   gh pr comment <PR_NUMBER> --body "@coderabbitai approve"
   #   sha=$(<AGENTS.md approval poll>) || stop   # no approval within 15 min: no merge; escalate to the user
   gh pr merge <PR_NUMBER> --merge --match-head-commit "${sha}"   # fails if the head moved: re-check the gates
   git checkout main
   git pull --ff-only origin main
   git branch -D feat/issue-<N>-<slug> 2>/dev/null || true
   ```
3. **Verify issue auto-closed & post completion summary:**
   ```bash
   gh issue view <N> --json state --jq .state
   ./scripts/issue-status.sh get <N>   # closing the issue moves it to Done; if not, set it: set <N> Done
   ```
4. **File the issue and its PR under the next release milestone:** the release that will ship `#N` is the open `v<MAJOR.MINOR.PATCH>` milestone with the lowest version above `LATEST_RELEASE` (`gradle.properties`) whose tag has no published release (e.g. `v0.2.0` while `0.1.0` is the latest release). Assign it to `#N` and to the merged PR unless they are already there:
   ```bash
   ./scripts/issue-milestone.sh assign <N> <PR_NUMBER>   # prints the milestone; prints nothing when no such milestone exists
   ```
   When it prints nothing, leave the milestone alone and mention it in the completion summary: the owner creates release milestones. Never create, close or delete milestones.
5. **Downstream issues:** nothing to relabel. Issues blocked by `#<N>` (GitHub issue dependencies) become eligible on their own once all their blockers are closed, because Step 1 checks the blockers of every Todo issue (except those labelled `human-action`, which stay with the owner). If one of them is in Backlog only because it waited for `#<N>`, mention that in the completion summary instead of moving it; the owner decides what goes into Todo.
