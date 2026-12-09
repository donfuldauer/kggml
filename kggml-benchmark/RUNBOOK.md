# Device benchmark runbook

This is the unattended procedure for collecting device benchmark reports from physical phones connected to a Mac, and
for turning them into device profiles. An agent session (or a person) follows it top to bottom; the device owner takes no
action except to keep the phones connected, unlocked and trusted.

Each phone runs the same artifacts and test mechanism that Sauce Labs uses on its real devices, so a green local run
predicts a green Sauce Labs run:

- Android runs the host app APK plus the test APK, driven by `am instrument` with `.sauce/espresso.yml`'s `testOptions`
  (`scripts/bench/run-android-apks.sh`).
- iOS runs the XCUITest `BenchmarkUITests/test<Suite>` of `kggml-benchmark/iosApp`
  (`scripts/bench/run-ios-device-benchmark.sh`), the same `.ipa` pair `.sauce/xcuitest.yml` uploads.

## Rules

- **Scope:** do not change SDK modules (`kggml-core-api`, `kggml-runtime*`, engines) while collecting. Fix
  `kggml-benchmark`, `kggml-benchmark-app`, `kggml-benchmark/iosApp`, `scripts/bench/` or `.sauce/` only when they block
  the run, and keep the local and Sauce Labs paths identical.
- **Crashes:** if a backend aborts the process, record it, rerun that suite with the backend skipped, and keep both runs.
  Check the issue tracker for a known issue (e.g. #311, #312) before reporting a new one.
- **Never wait open-endedly.** Every run below has a time limit. A run past its limit is a failure: stop it, keep the
  partial report (one is emitted after every model), record it and move on.

## 1. Preflight

```bash
git submodule update --init
sw_vers; xcodebuild -version; java -version 2>&1 | head -1; python3 --version
adb devices -l                     # each Android phone as "device" (not "unauthorized")
xcrun devicectl list devices       # each iPhone connected, Developer Mode on
security find-identity -v -p codesigning | grep "Apple Development"   # an Apple ID added to Xcode
```

- **Missing tools:** `./scripts/ci/setup/macos.sh` installs CMake and Ninja, and `brew install openjdk@17` installs a
  JDK.
- **Android SDK / NDK:** the Android build needs `ANDROID_HOME` and an NDK (`ANDROID_NDK_HOME`, else the newest under
  `$ANDROID_HOME/ndk`); a stale `ANDROID_NDK_HOME` from a shell profile must be corrected.
- **Several Android devices:** run once per phone with `ANDROID_SERIAL=<serial>`.
- **Several iPhones:** run once per phone with `KGGML_IOS_DEVICE=<identifier>`.

## 2. Build

```bash
./gradlew -Pkggml.bundleNative=true :kggml-benchmark-app:assembleDebug :kggml-benchmark-app:assembleDebugAndroidTest
scripts/bench/package-ios-xcuitest.sh   # the unsigned .ipa pair: checks that the app and its UI test link
```

The Android build cross-compiles the native libraries (arm64-v8a and x86_64, plus the Vulkan and OpenCL add-ons). The
first iOS build also compiles the Apple static libraries into `build/native-apple`.

## 3. Android phones

```bash
scripts/bench/run-android-apks.sh --suite smoke    --timeout-minutes 20  --out build/bench/<phone>-smoke
sleep 300   # cool down between suites
scripts/bench/run-android-apks.sh --suite standard --timeout-minutes 85  --out build/bench/<phone>-standard
sleep 300
scripts/bench/run-android-apks.sh --suite full     --timeout-minutes 150 --out build/bench/<phone>-full
```

Each run writes `device.log` (logcat), `instrument.txt`, `reports/*.json` and `summary.md`. Exit 0 means
`OK (1 test)` and a report.

- **If the process dies** (`Process crashed`, or no report):
  1. The last `KGGML_BENCH_PROGRESS … : measuring` line in `device.log` names the configuration.
  2. Its native stack is in `device.log` (`DEBUG` / `libc` lines).
  3. Rerun with `--skip-backends <BACKEND>` into a new `--out` directory.
- **`standard` must finish within 85 minutes:** that is Sauce Labs' real-device limit less a margin. Record it if it
  does not.
- **`full` is local only:** on Sauce Labs it would have to be split by `--models`.

## 4. iPhones

```bash
scripts/bench/run-ios-device-benchmark.sh --suite smoke    --out build/bench/<phone>-smoke
sleep 300
scripts/bench/run-ios-device-benchmark.sh --suite standard --out build/bench/<phone>-standard
sleep 300
scripts/bench/run-ios-device-benchmark.sh --suite full     --out build/bench/<phone>-full
```

The script runs `xcodebuild test -only-testing:KggmlBenchmarkUITests/BenchmarkUITests/test<Suite>` on the phone, signed with
the team of the keychain's Apple Development certificate (`KGGML_IOS_TEAM` overrides it). If the default bundle
identifier is rejected, it retries once with a team-specific one. The UI test waits up to 85 minutes, and the script
keeps only the reports the run wrote.

- **Blockers only the owner can clear.** Record them and finish everything else:
  - The phone is locked; set Auto-Lock to Never for unattended runs.
  - Developer Mode is off.
  - The developer is not trusted yet ("untrusted developer"). This happens once, with a free Apple ID.
- **If the app crashes mid-run:** `test.log` ends with the last `measuring` line. Rerun with `--skip-backends GPU_METAL`
  (or the backend named) into a new `--out` directory.

## 5. Results and profiles

```bash
for run in build/bench/*/; do
  name="$(basename "${run}")"
  mkdir -p "kggml-benchmark/results/${name}"
  cp "${run}"reports/*.json "${run}summary.md" "kggml-benchmark/results/${name}/"
done
python3 scripts/bench/collect_results.py --summary kggml-benchmark/results/SUMMARY.md kggml-benchmark/results
scripts/bench/aggregate_profiles.py kggml-benchmark/results    # device-profiles.json + DeviceProfileTable.kt
scripts/tests/test-aggregate-profiles.sh
find kggml-benchmark/results -size +900k   # must print nothing (the history audit rejects blobs over 1 MiB)
```

- **Run notes:** add a section to `kggml-benchmark/results/RUN_NOTES.md` with:
  - the environment (preflight output, device models and SoCs);
  - a run table: suite, duration, complete or partial, skipped backends;
  - every crash, `mismatch`, `drift` and `too_slow` (for llama with its teacher-forced agreement, the steps it
    disagreed at, its KL divergence and perplexity change, `collect_results.py`'s "Mismatches and errors"; the verdict rules: `kggml-benchmark/README.md`);
  - the blockers.
- **Personal data:** keep it out (no Apple team ids, no local paths).
- **Commit:** commit the results with the regenerated profiles. Never commit `build/`, logs, `.xcresult` bundles, APKs,
  IPAs or models.

## 6. Sauce Labs

With `SAUCE_USERNAME` / `SAUCE_ACCESS_KEY` set, the same artifacts run on Sauce Labs real devices:

```bash
npx --yes saucectl@0.217.0 run -c .sauce/espresso.yml --select-suite real-devices-standard --ccy <concurrency>
npx --yes saucectl@0.217.0 run -c .sauce/xcuitest.yml --select-suite iphones-standard --ccy <concurrency>
python3 scripts/bench/collect_results.py --out build/benchmark-reports build/benchmark-sauce build/benchmark-sauce-ios
```

Trial accounts only get Sauce Labs' `*_free` device pool. There, use the `real-devices-smoke` / `iphone-smoke` suites,
which match any free device.
