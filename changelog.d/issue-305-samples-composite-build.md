### Internal

- **The samples build against the checkout on `main` and against Maven Central at release tags** (#305): on `main`
  and development branches the standalone samples include the Kggml checkout as a Gradle composite build (no Maven
  local publish), and a library change that breaks a sample fails its own pull request (`compileAllTargets`). At a
  release tag, `git checkout v<version>` then `./gradlew run` in a sample builds against that release from Maven
  Central; `samples-at-tag.yml` checks it after every release. `-Pkggml.sdk=checkout|central` (or `KGGML_SDK`)
  overrides the choice (`samples/README.md`).
