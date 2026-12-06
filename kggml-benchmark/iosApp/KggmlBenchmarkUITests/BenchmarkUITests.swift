import XCTest

/// XCUITest driver of the benchmark host app: the same test runs on a local iPhone (`xcodebuild test`,
/// scripts/bench/run-ios-device-benchmark.sh) and on Sauce Labs real devices (`.sauce/xcuitest.yml`).
///
/// It launches the app with the auto-run arguments, waits until the app's `benchmarkStatus` label reads `done` or
/// `failed`, then prints the report (`KGGML_BENCH_JSON <report>`, read by scripts/bench/collect_results.py) and attaches
/// it to the test result. `KGGML_SKIP_BACKENDS` / `KGGML_MODELS` in the runner's environment (locally
/// `TEST_RUNNER_KGGML_SKIP_BACKENDS=…` for `xcodebuild test`) are passed on to the app.
final class BenchmarkUITests: XCTestCase {
    /// Sauce Labs stops real-device runs after 90 minutes; the standard and full suites must finish before that.
    private static let longSuiteMinutes = 85.0

    func testSmoke() throws {
        try runSuite("smoke", minutes: 30)
    }

    func testStandard() throws {
        try runSuite("standard", minutes: Self.longSuiteMinutes)
    }

    func testFull() throws {
        try runSuite("full", minutes: Self.longSuiteMinutes)
    }

    private func runSuite(_ suite: String, minutes: Double) throws {
        continueAfterFailure = false
        let environment = ProcessInfo.processInfo.environment
        let app = XCUIApplication()
        app.launchArguments = ["-kggmlAutoRun", "YES", "-kggmlSuite", suite]
        if let skip = environment["KGGML_SKIP_BACKENDS"], !skip.isEmpty {
            app.launchArguments += ["-kggmlSkipBackends", skip]
        }
        if let models = environment["KGGML_MODELS"], !models.isEmpty {
            app.launchArguments += ["-kggmlModels", models]
        }
        app.launch()

        let status = app.staticTexts["benchmarkStatus"]
        XCTAssertTrue(status.waitForExistence(timeout: 60), "the benchmark screen did not appear")
        let finished = NSPredicate(format: "label BEGINSWITH 'done' OR label BEGINSWITH 'failed'")
        let expectation = XCTNSPredicateExpectation(predicate: finished, object: status)
        let result = XCTWaiter().wait(for: [expectation], timeout: minutes * 60)

        let report = app.textViews["benchmarkReport"].value as? String ?? ""
        if !report.isEmpty {
            print("KGGML_BENCH_JSON \(report)")
            let attachment = XCTAttachment(string: report)
            attachment.name = "kggml-benchmark-\(suite).json"
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        XCTAssertEqual(result, .completed, "suite \(suite) did not finish within \(minutes) minutes: \(status.label)")
        XCTAssertTrue(status.label.hasPrefix("done"), status.label)
    }
}
