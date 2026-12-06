# Changelog fragments

Each merged change that users of the SDK can notice leaves one fragment here, `changelog.d/<name>.md`, until the next
release folds the fragments into [`CHANGELOG.md`](../CHANGELOG.md) and its GitHub release notes
([`docs/RELEASING.md`](../docs/RELEASING.md#release-notes)). One file per pull request means pull requests never
conflict over the changelog. Name it after the branch or issue, e.g. `issue-244-backend-fallback-reason.md`.

A fragment holds one or more of these headings, each with Markdown bullets under it (nothing else, no other heading):

| Heading | For |
| --- | --- |
| `### New APIs` | A new public class, function, property, parameter or configuration option. |
| `### Fixes` | A bug fix users would notice: a crash, a wrong result, a hang, a leak. |
| `### Security` | A fixed vulnerability, with its GitHub advisory (`GHSA-…`) or CVE id once it is published, what was affected and since which version. The release notes give it its own "Security" section. |
| `### Performance` | Faster, smaller or less memory, with the number when one was measured. |
| `### Platforms & distribution` | A new target, architecture, GPU add-on, artifact, packaging change, or upstream library bump worth explaining. |
| `### Upgrading` | Anything a user has to change when upgrading: a removed or changed API, a changed default or behaviour. |
| `### Internal` | Tooling, CI, tests and refactors worth a line in the release notes' "Quality & tooling". |
| `### Summary` | A paragraph opening the release (usually written when preparing the release, not per pull request). |

```markdown
### New APIs

- **Why an engine is not on the GPU** (#244): every `InferenceEngine` reports `backendFallbackReason` and `activeDeviceName`.

### Upgrading

- `BackendConfig.useFlashAttention` is `Boolean?` instead of `Boolean` (#158): code that reads it must handle `null`.
```

Write each bullet for someone using the SDK, not for a reviewer: what changed, what it means for their app, and the
issue number. Start it with a bold lead-in when it is a highlight.

`scripts/ci/release_notes.py check` (every pull request, `repo-hygiene.yml` job `changelog`; `./scripts/ci-local.sh`)
requires a fragment when a change touches a published module's main sources, native code, API dumps or build file,
and an `### Upgrading` entry when it removes or changes a line of an API dump (`kggml-*/api/`,
`kggml-*/native/abi/*.symbols`). A change users cannot notice skips it with the pull request label `no-changelog` or a
`Changelog: none` commit trailer. Pinned upstream library bumps are listed in the release notes automatically (from
`NOTICE`), so they need a fragment only to explain what the bump brings. Limitations are not fragments: edit
[`docs/KNOWN_LIMITATIONS.md`](../docs/KNOWN_LIMITATIONS.md).
