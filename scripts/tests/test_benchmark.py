#!/usr/bin/env python3
"""Unit tests for scripts/ci/benchmark.py (run by scripts/tests/test-benchmark.sh).

Usage: python3 -I scripts/tests/test_benchmark.py
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import benchmark as bench  # noqa: E402  # found through the path set above

FP_A = "aaaaaaaaaaaa"
FP_B = "bbbbbbbbbbbb"
# A developer home directory, built at run time so the history audit (audit-history.sh) never sees the literal.
ALICE = "/" + "/".join(("home", "alice"))


def record(
    day: int,
    decode: float = 100.0,
    load: float = 1000.0,
    rss: float = 500.0,
    cv: float = 0.01,
    fp: str = FP_A,
    trigger: str = "schedule",
    version: str = "0.3.0-SNAPSHOT",
    commit: str | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    """A synthetic nightly report with one llama scenario."""

    def metric(value: float, metric_cv: float = cv) -> dict[str, Any]:
        return {"median": value, "min": value, "max": value, "cv": metric_cv, "samples": [value]}

    return {
        "schemaVersion": 1,
        "kggmlVersion": version,
        "commit": commit or f"{day:040x}",
        "timestamp": f"2026-12-{day:02d}T08:43:00Z",
        "trigger": trigger,
        "host": {"os": "linux", "arch": "x86_64", "fingerprint": fp},
        "runtime": {},
        "scenarios": [
            {
                "id": "llama-qwen05-q4km",
                "model": "llama-qwen05-q4km",
                "status": status,
                "backend": {"requested": "CPU_ONLY", "active": "CPU_ONLY", "threads": 4, "flashAttention": True},
                "metrics": {
                    "decodeTokensPerSecond": metric(decode),
                    "loadMs": metric(load),
                    "peakRssMb": metric(rss, 0.0),
                },
                "details": {},
            }
        ],
    }


class Workspace(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_history(self, records: list[dict[str, Any]]) -> Path:
        history = self.dir / "results" / FP_A
        history.mkdir(parents=True, exist_ok=True)
        for r in records:
            (history / f"{r['timestamp'][:10]}-{r['commit'][:12]}.json").write_text(json.dumps(r), encoding="utf-8")
        return self.dir / "results"

    def write(self, name: str, data: dict[str, Any]) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def cli(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = bench.main(list(args))
        return rc, out.getvalue()


class ManifestTest(unittest.TestCase):
    def test_repository_manifest_is_valid(self) -> None:
        manifest = bench.load_manifest()
        self.assertEqual(bench.validate_manifest(manifest), [])
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", None)],
            ["whisper-tiny-en-q8", "llama-qwen05-q4km", "diffusion-sdxs-512"],
        )
        self.assertEqual(len(bench.select_models(manifest, "extended", None)), 6)
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", ["noop", "llama-qwen15-q40"])], ["llama-qwen15-q40"]
        )
        with self.assertRaises(bench.BenchmarkError):
            bench.select_models(manifest, "ci", ["nope"])

    def test_rejects_unpinned_unhashed_and_unlicensed_entries(self) -> None:
        manifest = bench.load_manifest()
        cases = {
            "url must be": (
                "url",
                manifest["models"][0]["url"].replace("5359861c739e955e79d9a303bcbc70fb988958b1", "main"),
            ),
            "sha256 must be": ("sha256", "abc"),
            "license 'GPL-3.0'": ("license", "GPL-3.0"),
            "sizeBytes": ("sizeBytes", 0),
            "engine must be": ("engine", "bert"),
            "set must be": ("set", "nightly"),
        }
        for expected, (field, value) in cases.items():
            with self.subTest(field=field):
                broken = copy.deepcopy(manifest)
                broken["models"][0][field] = value
                errors = bench.validate_manifest(broken)
                self.assertTrue(any(expected in e for e in errors), errors)
        broken = copy.deepcopy(manifest)
        broken["models"][1]["id"] = broken["models"][0]["id"]
        self.assertTrue(any("duplicate" in e for e in bench.validate_manifest(broken)))

    def test_every_allowed_license(self) -> None:
        self.assertEqual(bench.LICENSE_ALLOWLIST, {"MIT", "Apache-2.0", "CreativeML-OpenRAIL-M", "OpenRAIL++-M"})

    def test_backends(self) -> None:
        self.assertEqual(
            [bench.BACKENDS[b] for b in bench.parse_backends("cpu,metal,vulkan")],
            ["CPU_ONLY", "GPU_METAL", "GPU_VULKAN"],
        )
        with self.assertRaises(bench.BenchmarkError):
            bench.parse_backends("cpu,cuda")


class TimeOutputTest(unittest.TestCase):
    LINUX = """\
\tCommand being timed: "java -Xms512m -Xmx2g ..."
\tUser time (seconds): 12.34
\tMaximum resident set size (kbytes): 1048576
\tExit status: 0
"""
    MACOS = """\
        3.12 real         9.01 user         0.52 sys
          1073741824  maximum resident set size
                   0  average shared memory size
      2147483648  peak memory footprint
"""

    def test_linux_kib(self) -> None:
        self.assertEqual(bench.parse_peak_rss_mb(self.LINUX, "Linux"), 1024.0)
        # The harness's own stderr comes first; the last line of /usr/bin/time wins.
        self.assertEqual(
            bench.parse_peak_rss_mb("Maximum resident set size (kbytes): 1\n" + self.LINUX, "Linux"), 1024.0
        )

    def test_macos_bytes(self) -> None:
        self.assertEqual(bench.parse_peak_rss_mb(self.MACOS, "Darwin"), 1024.0)

    def test_missing(self) -> None:
        self.assertIsNone(bench.parse_peak_rss_mb("no time output", "Linux"))
        self.assertIsNone(bench.parse_peak_rss_mb(self.LINUX, "Darwin"))
        self.assertIsNone(bench.parse_peak_rss_mb(self.LINUX, "Windows"))


class StatisticsTest(unittest.TestCase):
    def test_stats(self) -> None:
        s = bench.metric_stats([4.0, 2.0, 6.0, 8.0, 5.0])
        self.assertEqual((s["median"], s["min"], s["max"]), (5.0, 2.0, 8.0))
        # population standard deviation 2.0, mean 5.0
        self.assertAlmostEqual(s["cv"], 0.4)
        self.assertEqual(s["samples"], [4.0, 2.0, 6.0, 8.0, 5.0])
        even = bench.metric_stats([1, 2, 3, 4])
        self.assertEqual(even["median"], 2.5)
        self.assertEqual(bench.metric_stats([3.0])["cv"], 0.0)
        self.assertIsNone(bench.metric_stats([])["median"])
        self.assertEqual(bench.metric_stats([0.0, 0.0])["cv"], 0.0)

    def test_child_metrics_are_recomputed(self) -> None:
        metrics = bench.normalize_metrics({"loadMs": {"median": 99, "cv": 9, "samples": [10, 30, 20]}})
        self.assertEqual(metrics["loadMs"]["median"], 20.0)

    def test_peak_rss_is_relative_to_noop(self) -> None:
        child: dict[str, Any] = {
            "scenario": {"status": "ok", "backend": {"requested": "CPU_ONLY"}, "metrics": {}, "details": {}}
        }
        entry = bench.scenario_entry("whisper-tiny-en-q8", "whisper-tiny-en-q8", "CPU_ONLY", child, 900.0, 250.5)
        self.assertEqual(entry["metrics"]["peakRssMb"]["samples"], [649.5])
        self.assertEqual(entry["details"]["peakRssRawMb"], 900.0)
        noop = bench.scenario_entry("noop", None, "CPU_ONLY", child, 250.5, None)
        self.assertEqual(noop["metrics"]["peakRssMb"]["median"], 250.5)
        failed = bench.scenario_entry("llama-qwen05-q4km", "llama-qwen05-q4km", "CPU_ONLY", None, 300.0, 250.5, "x")
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("peakRssMb", failed["metrics"])
        # Android: the child reports VmHWM itself.
        android = copy.deepcopy(child)
        android["scenario"]["details"]["peakRssRawMb"] = 400.0
        self.assertEqual(
            bench.scenario_entry("a", "a", "CPU_ONLY", android, None, 100.0)["metrics"]["peakRssMb"]["median"], 300.0
        )

    def test_fingerprint(self) -> None:
        host = {"os": "linux", "arch": "x86_64", "cpuModel": "X", "logicalCores": 4, "memoryMb": 16384}
        fp = bench.fingerprint(host)
        self.assertRegex(fp, r"^[0-9a-f]{12}$")
        self.assertEqual(fp, bench.fingerprint({**host, "runner": "other", "fingerprint": "x"}))
        self.assertNotEqual(fp, bench.fingerprint({**host, "logicalCores": 8}))
        self.assertEqual(bench.round_memory_mb(15995.6), 16384)

    def test_instrumentation_runner(self) -> None:
        out = (
            "instrumentation:com.other.test/androidx.test.runner.AndroidJUnitRunner (target=com.other)\n"
            "instrumentation:com.donfuldauer.kggml.benchmarks.test/androidx.test.runner.AndroidJUnitRunner "
            "(target=com.donfuldauer.kggml.benchmarks.test)\n"
        )
        self.assertEqual(
            bench.parse_instrumentation(out, bench.ANDROID_PACKAGE), "androidx.test.runner.AndroidJUnitRunner"
        )
        self.assertIsNone(bench.parse_instrumentation(out, "com.missing"))


class CompareTest(Workspace):
    def nightly(self, n: int, **kwargs: Any) -> list[dict[str, Any]]:
        return [record(day, **kwargs) for day in range(1, n + 1)]

    def verdicts(self, rows: list[dict[str, Any]]) -> dict[str, str]:
        return {r["metric"]: r["verdict"] for r in rows}

    def test_no_baseline_passes(self) -> None:
        history = self.write_history(self.nightly(2))
        current = record(10, decode=10.0)
        rows, failed, _ = bench.compare_records(current, history)
        self.assertFalse(failed)
        self.assertEqual(self.verdicts(rows)["decodeTokensPerSecond"], "no baseline")
        rc, _ = self.cli("compare", "--baseline", str(history), "--current", str(self.write("c.json", current)))
        self.assertEqual(rc, 0)

    def test_single_regression_passes(self) -> None:
        history = self.write_history(self.nightly(7))
        current = record(10, decode=70.0, load=1250.0, rss=540.0)
        rows, failed, _ = bench.compare_records(current, history)
        self.assertFalse(failed)
        verdicts = self.verdicts(rows)
        self.assertEqual(verdicts["decodeTokensPerSecond"], "regressed")
        self.assertEqual(verdicts["loadMs"], "ok")  # 25 % < 30 %
        self.assertEqual(verdicts["peakRssMb"], "ok")  # 8 % < 10 %
        rc, out = self.cli("compare", "--baseline", str(history), "--current", str(self.write("c.json", current)))
        self.assertEqual(rc, 0, out)

    def test_two_consecutive_regressions_fail(self) -> None:
        history = self.write_history([*self.nightly(7), record(8, decode=70.0)])
        current = record(9, decode=72.0)
        rows, failed, _ = bench.compare_records(current, history)
        self.assertTrue(failed)
        self.assertEqual(self.verdicts(rows)["decodeTokensPerSecond"], "REGRESSION")
        path = self.write("c.json", current)
        rc, out = self.cli("compare", "--baseline", str(history), "--current", str(path), "--format", "markdown")
        self.assertEqual(rc, 1)
        self.assertIn("| llama-qwen05-q4km | CPU_ONLY | decodeTokensPerSecond |", out)
        rc, _ = self.cli("compare", "--baseline", str(history), "--current", str(path), "--report-only")
        self.assertEqual(rc, 0)

    def test_the_current_record_inside_the_history_is_not_its_own_baseline(self) -> None:
        current = record(9, decode=72.0)
        history = self.write_history([*self.nightly(7), record(8, decode=70.0), current])
        self.assertTrue(bench.compare_records(current, history)[1])

    def test_regression_then_recovery_passes(self) -> None:
        history = self.write_history([*self.nightly(7), record(8, decode=70.0)])
        rows, failed, _ = bench.compare_records(record(9, decode=99.0), history)
        self.assertFalse(failed)
        self.assertEqual(self.verdicts(rows)["decodeTokensPerSecond"], "ok")

    def test_noisy_metric_is_not_judged(self) -> None:
        history = self.write_history([*self.nightly(7), record(8, decode=70.0)])
        rows, failed, _ = bench.compare_records(record(9, decode=70.0, cv=0.2), history)
        self.assertFalse(failed)
        self.assertEqual(self.verdicts(rows)["decodeTokensPerSecond"], "noisy")

    def test_other_fingerprints_versions_and_triggers_are_ignored(self) -> None:
        history = self.write_history(
            [
                *self.nightly(7, fp=FP_B),
                *[record(d, version="0.2.0") for d in range(1, 8)],
                *[record(d, trigger="pull_request") for d in range(1, 8)],
            ]
        )
        rows, failed, _ = bench.compare_records(record(9, decode=10.0), history)
        self.assertFalse(failed)
        self.assertEqual(set(self.verdicts(rows).values()), {"no baseline"})

    def test_failed_scenario_is_not_compared(self) -> None:
        history = self.write_history(self.nightly(7))
        rows, failed, _ = bench.compare_records(record(9, status="invalid"), history)
        self.assertFalse(failed)
        self.assertEqual([r["verdict"] for r in rows], ["not compared (invalid)"])

    def test_ab_file_baseline(self) -> None:
        main = self.write("main.json", record(1, trigger="local"))
        branch = self.write("branch.json", record(2, decode=80.0, trigger="local"))
        rc, out = self.cli("compare", "--baseline", str(main), "--current", str(branch))
        self.assertEqual(rc, 1, out)
        self.assertIn("-20.0 %", out)
        same = self.write("same.json", record(2, decode=97.0, trigger="local"))
        self.assertEqual(self.cli("compare", "--baseline", str(main), "--current", str(same))[0], 0)


class SinceLastReleaseTest(Workspace):
    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def setUp(self) -> None:
        super().setUp()
        self.repo = self.dir / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "test")
        self.git("config", "core.hooksPath", "/dev/null")
        (self.repo / "gradle.properties").write_text("LATEST_RELEASE=0.1.0\n", encoding="utf-8")
        self.commits = []
        for i in range(4):
            self.git("commit", "-q", "--allow-empty", "-m", f"c{i}")
            self.commits.append(self.git("rev-parse", "HEAD"))
            if i == 1:
                self.git("tag", "v0.1.0")
        # A commit on a side branch is newer but not an ancestor of the tag.
        self.git("switch", "-q", "-c", "side", self.commits[0])
        self.git("commit", "-q", "--allow-empty", "-m", "side")
        self.side = self.git("rev-parse", "HEAD")

    def test_newest_ancestor_of_the_tag(self) -> None:
        records = [
            record(1, decode=90.0, commit=self.commits[0], version="0.1.0-SNAPSHOT"),
            record(2, decode=95.0, commit=self.commits[1], version="0.1.0"),
            record(3, decode=99.0, commit=self.side, version="0.1.0-SNAPSHOT"),
            record(4, decode=50.0, commit=self.commits[3]),
            record(5, decode=10.0, commit=self.commits[1], fp=FP_B),
        ]
        current = record(6, decode=100.0, commit=self.commits[3])
        chosen = bench.release_record(records, current, self.repo, "v0.1.0")
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen["commit"], self.commits[1])
        self.assertIsNone(bench.release_record(records, current, self.repo, "v9.9.9"))

    def test_summary_column(self) -> None:
        history = self.write_history(
            [record(2, decode=80.0, commit=self.commits[1], version="0.1.0"), record(4, commit=self.commits[3])]
        )
        current = self.write("current.json", record(6, decode=100.0, commit=self.commits[3]))
        rc, out = self.cli("summary", "--history", str(history), "--current", str(current), "--repo", str(self.repo))
        self.assertEqual(rc, 0)
        self.assertIn("vs last release", out)
        self.assertIn("Last release v0.1.0: record of", out)
        row = next(line for line in out.splitlines() if "decodeTokensPerSecond" in line)
        self.assertIn("+25.0 %", row)
        rc, out = self.cli(
            "summary", "--history", str(self.dir / "missing"), "--current", str(current), "--repo", str(self.repo)
        )
        self.assertEqual(rc, 0)
        self.assertIn("no record of this fingerprint", out)


class NoAbsolutePathsTest(Workspace):
    def test_scrub(self) -> None:
        text = (
            "cannot open " + ALICE + "/.cache/kggml/bench-models/ab/model.gguf and C:\\Users\\bob\\x.bin "
            "(https://huggingface.co/a/b/resolve/c/f.gguf, 12 tok/s, ~/x)"
        )
        scrubbed = bench.scrub(text, [(ALICE + "/.cache/kggml/bench-models", "<cache>")])
        self.assertEqual(bench.find_absolute_paths(scrubbed), [])
        self.assertIn("<cache>/ab/model.gguf", scrubbed)
        self.assertIn("<path>", scrubbed)
        self.assertIn("https://huggingface.co/a/b/resolve/c/f.gguf", scrubbed)
        self.assertEqual(bench.find_absolute_paths({"a": ["ok", {"b": "/tmp/x/y"}]}), ["/tmp/x/y"])

    def test_report_has_no_absolute_paths(self) -> None:
        child = {
            "scenario": {
                "status": "failed",
                "backend": {"requested": "CPU_ONLY"},
                "metrics": {},
                "details": {"model": str(REPO_ROOT / "x" / "m.gguf")},
                "error": f"java.io.IOException: {Path.home() / 'models' / 'm.gguf'}",
            }
        }
        entry = bench.scrub_tree(
            bench.scenario_entry("llama-qwen05-q4km", "llama-qwen05-q4km", "CPU_ONLY", child, None, None),
            bench.path_replacements(self.dir),
        )
        host = bench.local_host("local")
        report = bench.scrub_tree(bench.build_report(host, bench.submodule_commits(), [entry], "local", "0" * 40), [])
        self.assertEqual(bench.find_absolute_paths(report), [])
        out = self.dir / "out"
        with contextlib.redirect_stderr(io.StringIO()):
            bench.write_outputs(out, report, ["cpu"])
        for path in out.glob("*.json"):
            text = path.read_text(encoding="utf-8")
            self.assertEqual(bench.find_absolute_paths(json.loads(text)), [], path.name)
            self.assertNotIn(str(REPO_ROOT), text)
            self.assertNotIn(str(Path.home()), text)
        self.assertTrue((out / "llama-qwen05-q4km-cpu.json").is_file())
        self.assertRegex(host["fingerprint"], r"^[0-9a-f]{12}$")


class RecordTest(Workspace):
    def test_layout(self) -> None:
        report = self.write("r.json", record(5, commit="ab" * 20))
        rc, out = self.cli("record", "--history", str(self.dir / "results"), "--report", str(report))
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), f"{FP_A}/2026-12-05-{'ab' * 6}.json")
        self.assertTrue((self.dir / "results" / FP_A / f"2026-12-05-{'ab' * 6}.json").is_file())
        leaky = record(5, commit="ab" * 20)
        leaky["scenarios"][0]["error"] = "cannot open " + ALICE + "/m.gguf"
        rc, _ = self.cli("record", "--history", str(self.dir / "results"), "--report", str(self.write("l.json", leaky)))
        self.assertEqual(rc, 1)


class FetchTest(Workspace):
    def test_verified_download_into_the_cache(self) -> None:
        payload = b"kggml benchmark model\n"
        source = self.dir / "src.bin"
        source.write_bytes(payload)
        entry: dict[str, Any] = {
            "id": "tiny",
            "url": source.as_uri(),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "sizeBytes": len(payload),
        }
        cache = self.dir / "cache"
        with contextlib.redirect_stderr(io.StringIO()):
            path = bench.fetch_model(entry, cache)
        self.assertEqual(path, cache / entry["sha256"] / "src.bin")
        self.assertEqual(path.read_bytes(), payload)
        self.assertEqual([p.name for p in path.parent.iterdir()], ["src.bin"])
        bad = {**entry, "sha256": "0" * 64}
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(bench.BenchmarkError):
            bench.fetch_model(bad, cache, attempts=1)
        # The failed download leaves no partial file behind.
        self.assertEqual(list((cache / ("0" * 64)).iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
