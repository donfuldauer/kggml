# Security Policy

## Supported versions

Security fixes are made on `main` and released in the next version. Only the latest released version of the Kggml
artifacts receives fixes.

## Reporting a vulnerability

Please **do not** report security problems in public issues, discussions or pull requests.

Report them privately through GitHub's private vulnerability reporting: open the repository's **Security** tab and
choose **Report a vulnerability**, or go straight to the
[new advisory form](https://github.com/donfuldauer/kggml/security/advisories/new). If the form is not available, open
a public issue that only asks the maintainer for a private contact, with no details of the problem.
Include:

- the affected module(s) (`kggml-whisper`, `kggml-llama`, ...) and platform(s) (Android, iOS, JVM Desktop);
- the Kggml version or commit, and the upstream library involved if you know it;
- steps or a minimal input that reproduces the problem (for example a crafted model header or audio buffer);
- the impact you expect, and a suggested fix if you have one.

You can expect an acknowledgement within 7 days and an assessment within 30 days. Once a fix is released, the
advisory is published and credits the reporter unless you prefer to stay anonymous. Every fixed vulnerability is
listed, with its advisory or CVE id, under **Security** in that release's section of [CHANGELOG.md](CHANGELOG.md) and
in its GitHub release notes. Because only the latest release receives fixes, the **Upgrading** section of each
release in [CHANGELOG.md](CHANGELOG.md) says what to change when you move to it.

## Scope

In scope:

- memory-safety bugs at the JNI and Kotlin/Native boundaries (out-of-bounds access, use after free, leaks of native
  buffers) reachable through the public API;
- crashes or code execution caused by untrusted inputs that Kggml parses itself: model headers read by
  `kggml-model-manager`, KV-cache sessions passed to `LlamaEngine.restoreSession`, audio and image buffers;
- problems in the download code (`ModelDownloader`): skipped SHA-256 checks, path traversal, unsafe resumes,
  plain-HTTP requests or HTTPS-to-HTTP redirects that are not refused, credentials sent to another origin;
- secrets or credentials committed to the repository.

Bugs in the upstream projects (ggml, whisper.cpp, llama.cpp, stable-diffusion.cpp) are usually best reported to
them as well. Tell us too, so the pinned commit in [NOTICE](NOTICE) can be updated.

Model files are code-like inputs: only load models and sessions from sources you trust, and set
`expectedSha256` when you download them. `ModelDownloader` uses HTTPS only: a plain `http://` URL is refused unless
the request sets `allowInsecureHttp = true`, a redirect from HTTPS to plain HTTP always fails, and request headers
(for example an `Authorization` token) are not forwarded when a redirect leaves the original origin.
`HuggingFaceResolver` sends a Hugging Face access token only to its configured endpoint (never to the CDN a download
is redirected to, nor to a listing page on another origin), and never logs it: it is redacted from
`HuggingFaceResolver.toString()`, `DownloadRequest.toString()` and exception messages.

## How the project protects itself

- `gitleaks` scans every pull request for secrets, and `.gitignore` excludes signing keys, credentials and
  environment files.
- Every pull request also audits the full git history of every branch for secrets, credential files, private keys,
  unattributed binaries and developer-machine paths ([docs/HISTORY_AUDIT.md](docs/HISTORY_AUDIT.md)).
- Every C/C++ entry point catches exceptions and returns error codes, so no C++ exception crosses into Kotlin.
- Upstream libraries are pinned to exact commits, recorded in [NOTICE](NOTICE) and checked by CI.
