### Fixes

- **Gated model downloads that redirect within one host work on iOS and macOS** (#531): `NSURLSession` drops the `Authorization` header from every redirect, so such a download went on without its token, unlike on Android and the JVM. The Apple transport of `ModelDownloader` now sends the request's headers again on a redirect to the same origin (iOS 15 / macOS 12 and later). As before, only `Range` follows a redirect to another origin, and headers dropped there now explicitly stay dropped on every later redirect.
