### Security

- **HTTPS-only model downloads** (#256): `DownloadRequest` refuses plain `http://` (and any non-HTTPS) URLs unless you set the new `allowInsecureHttp = true` (also on `ModelCache.downloadRequest`), so model bytes and request headers such as `Authorization` no longer travel in clear text by accident. On every platform transport, a redirect from HTTPS to plain HTTP now fails with `DownloadProtocolException`, and headers other than `Range` are no longer sent to a redirect target on another origin (scheme, host or port).

### Upgrading

- `DownloadRequest` (and `ModelCache.downloadRequest`) throws `IllegalArgumentException` for an `http://` URL by default (#256): pass `allowInsecureHttp = true` for a local test server or a trusted network, and keep `expectedSha256` set so the file is still verified. Relative URLs and other schemes (`file:`, `ftp:`) are rejected in all cases.
- Custom request headers (for example `Authorization`) are dropped when a download is redirected to another origin (#256). If a CDN behind a redirect needs credentials, sign the redirect URL instead, or plug in your own `HttpTransport`.
