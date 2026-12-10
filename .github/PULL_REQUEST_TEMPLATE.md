## Summary

<!-- Describe what changed and why. -->

Closes #<ISSUE_NUMBER>

## Changes

-

## Verification

- [ ] `./scripts/ci-local.sh` passes (paste its summary block below)
- [ ] `./scripts/verify-agent-parity.sh` passes (if agent/instructions touched)
- [ ] Pure Kotlin unit tests (`commonTest`) pass
- [ ] Native C++ tests (`ctest`) pass (if native code touched)
- [ ] Platform integration / UI / binary symbol audit checks pass (as applicable)
- [ ] `NOTICE` updated if upstream C/C++ dependencies or test fixtures changed
- [ ] Docs updated: KDoc on new public API, README examples changed in `docs-snippets/` too (`./scripts/ci/verify-docs.sh`)
- [ ] Changelog fragment `changelog.d/<name>.md` added (`### Upgrading` for anything users must change; `docs/KNOWN_LIMITATIONS.md` if a limitation changed), or not user-visible: `no-changelog` label / `Changelog: none` trailer
- [ ] Manual / physical-device checks (if any) documented and listed in `docs/MANUAL_VERIFICATION.md` — deferred to release acceptance, not a merge gate

```text
<ci-local.sh summary>
```
