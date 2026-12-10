import KggmlBenchmark
import UIKit

/// Host app of `:kggml-benchmark` on physical iPhones: pick a suite, run it, share the JSON report.
@main
final class AppDelegate: UIResponder, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
    ) -> Bool {
        true
    }

    func application(
        _ application: UIApplication,
        configurationForConnecting connectingSceneSession: UISceneSession,
        options: UIScene.ConnectionOptions
    ) -> UISceneConfiguration {
        let configuration = UISceneConfiguration(
            name: "Default Configuration",
            sessionRole: connectingSceneSession.role
        )
        configuration.delegateClass = SceneDelegate.self
        return configuration
    }
}

final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(
        _ scene: UIScene,
        willConnectTo session: UISceneSession,
        options connectionOptions: UIScene.ConnectionOptions
    ) {
        guard let windowScene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: windowScene)
        window.rootViewController = UINavigationController(rootViewController: BenchmarkViewController())
        window.makeKeyAndVisible()
        self.window = window
    }
}

/// Suite picker, Run button, live progress log and a Share button for the finished report.
///
/// Unattended runs (`scripts/bench/run-ios-device-benchmark.sh`) pass launch arguments, which iOS puts in
/// `UserDefaults`: `-kggmlAutoRun YES` starts at once, `-kggmlSuite <name>`, `-kggmlModels <ids>`,
/// `-kggmlSkipBackends <names>`, and `-kggmlExitWhenDone YES` exits after the report is written (so
/// `devicectl device process launch --console` returns).
final class BenchmarkViewController: UIViewController {
    private let suites = ["smoke", "standard", "full"]
    private let suitePicker = UISegmentedControl(items: ["smoke", "standard", "full"])
    private let runButton = UIButton(type: .system)
    private let logView = UITextView()
    /// `running…`, `done: <path>` or `failed: <error>`: what the XCUITest driver (BenchmarkUITests) waits for.
    private let statusLabel = UILabel()
    /// The finished report's JSON, read by the XCUITest driver. Nearly transparent but present, so it stays in the
    /// accessibility tree.
    private let reportView = UITextView()
    private var reportPath: String?

    override func viewDidLoad() {
        super.viewDidLoad()
        title = "Kggml Benchmark"
        view.backgroundColor = .systemBackground
        navigationItem.rightBarButtonItem = UIBarButtonItem(
            barButtonSystemItem: .action, target: self, action: #selector(shareReport)
        )
        navigationItem.rightBarButtonItem?.isEnabled = false

        suitePicker.selectedSegmentIndex = 0
        runButton.setTitle("Run benchmark", for: .normal)
        runButton.titleLabel?.font = .preferredFont(forTextStyle: .headline)
        runButton.addTarget(self, action: #selector(run), for: .touchUpInside)
        logView.isEditable = false
        logView.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        logView.text = "Keep the app in the foreground while it runs (the screen stays on).\n"

        statusLabel.text = "idle"
        statusLabel.accessibilityIdentifier = "benchmarkStatus"
        statusLabel.font = .preferredFont(forTextStyle: .subheadline)
        statusLabel.numberOfLines = 2
        reportView.isEditable = false
        reportView.accessibilityIdentifier = "benchmarkReport"
        reportView.alpha = 0.02
        reportView.heightAnchor.constraint(equalToConstant: 8).isActive = true

        let stack = UIStackView(arrangedSubviews: [suitePicker, runButton, statusLabel, logView, reportView])
        stack.axis = .vertical
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 12),
            stack.leadingAnchor.constraint(equalTo: view.layoutMarginsGuide.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: view.layoutMarginsGuide.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -12),
        ])

        let defaults = UserDefaults.standard
        if let suite = defaults.string(forKey: "kggmlSuite") {
            guard let index = suites.firstIndex(of: suite) else {
                // A misspelt suite must not silently run another one (an unattended run would report smoke results).
                statusLabel.text = "failed: unknown suite '\(suite)' (one of \(suites.joined(separator: ", ")))"
                append("FAILED: unknown suite '\(suite)'")
                runButton.isEnabled = false
                return  // the UI test sees the "failed" status and reports it
            }
            suitePicker.selectedSegmentIndex = index
        }
        if defaults.bool(forKey: "kggmlAutoRun") {
            DispatchQueue.main.async { self.run() }
        }
    }

    @objc private func run() {
        runButton.isEnabled = false
        suitePicker.isEnabled = false
        navigationItem.rightBarButtonItem?.isEnabled = false
        UIApplication.shared.isIdleTimerDisabled = true
        let suite = suites[suitePicker.selectedSegmentIndex]
        statusLabel.text = "running \(suite)…"
        append("Running suite \(suite)…")
        IosBenchmarkHost.shared.start(
            suite: suite,
            models: UserDefaults.standard.string(forKey: "kggmlModels") ?? "",
            skipBackends: UserDefaults.standard.string(forKey: "kggmlSkipBackends") ?? "",
            onLine: { [weak self] line in
                // The report itself is long base64; show only the progress lines.
                if line.hasPrefix("KGGML_BENCH_PROGRESS") { self?.append(line) }
            },
            onFinished: { [weak self] path, error in
                guard let self else { return }
                UIApplication.shared.isIdleTimerDisabled = false
                self.runButton.isEnabled = true
                self.suitePicker.isEnabled = true
                // A failed run may still have written its report: show it so the UI test can print it.
                if let path {
                    self.reportPath = path
                    self.reportView.text = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
                    self.navigationItem.rightBarButtonItem?.isEnabled = true
                    self.append("Report: \(path)\nShare it with the button at the top right, or find it in Files.")
                }
                if let error {
                    self.statusLabel.text = "failed: \(error)"
                    self.append("FAILED: \(error)")
                } else {
                    self.statusLabel.text = "done: \(path ?? "")"
                }
                if UserDefaults.standard.bool(forKey: "kggmlExitWhenDone") {
                    NSLog("KGGML_BENCH_DONE %@", error == nil ? (path ?? "") : "failed")
                    exit(error == nil ? 0 : 1)
                }
            }
        )
    }

    @objc private func shareReport() {
        guard let reportPath else { return }
        let activity = UIActivityViewController(
            activityItems: [URL(fileURLWithPath: reportPath)], applicationActivities: nil
        )
        activity.popoverPresentationController?.barButtonItem = navigationItem.rightBarButtonItem
        present(activity, animated: true)
    }

    private func append(_ line: String) {
        logView.text += line.replacingOccurrences(of: "KGGML_BENCH_PROGRESS ", with: "") + "\n"
        logView.scrollRangeToVisible(NSRange(location: logView.text.utf16.count - 1, length: 1))
    }
}
