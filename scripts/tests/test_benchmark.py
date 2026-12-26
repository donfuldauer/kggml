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
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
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
    active: str = "CPU_ONLY",
    requested: str = "CPU_ONLY",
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
                "backend": {"requested": requested, "active": active, "threads": 4, "flashAttention": True},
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
            [
                "whisper-tiny-en-q8",
                "moonshine-streaming-tiny-q8",
                "llama-qwen05-q4km",
                "diffusion-sdxs-512",
                "speech-kokoro-82m-f32",
                "speech-kokoro-82m-mmproj-f16",
            ],
        )
        self.assertEqual(len(bench.select_models(manifest, "extended", None)), len(manifest["models"]))
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", ["noop", "llama-qwen15-q40"])], ["llama-qwen15-q40"]
        )
        with self.assertRaises(bench.BenchmarkError):
            bench.select_models(manifest, "ci", ["nope"])

    def test_whisper_models_run_one_scenario_per_workload(self) -> None:
        manifest = bench.load_manifest()
        models = bench.select_models(manifest, "ci", None)
        self.assertEqual(
            [(sid, workload) for sid, _, workload in bench.plan_scenarios(models, None)],
            [
                ("whisper-tiny-en-q8", "transcribe"),
                ("whisper-tiny-en-q8-stream", "stream"),
                ("whisper-tiny-en-q8-stream-fit-audio", "stream-fit-audio"),
                ("moonshine-streaming-tiny-q8", "transcribe"),
                ("moonshine-streaming-tiny-q8-stream", "stream"),
                ("llama-qwen05-q4km", None),
                ("llama-qwen05-q4km-embeddings", "embeddings"),
                ("llama-qwen05-q4km-parallel", "parallel"),
                ("llama-qwen05-q4km-shared", "shared"),
                ("diffusion-sdxs-512", None),
                ("speech-kokoro-82m-f32", None),
            ],
        )
        wanted = ["noop", "whisper-tiny-en-q8-stream-fit-audio", "whisper-tiny-en-q8-stream"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual([m["id"] for m in selected], ["whisper-tiny-en-q8"])
        self.assertEqual(
            [sid for sid, _, _ in bench.plan_scenarios(selected, wanted)],
            ["whisper-tiny-en-q8-stream", "whisper-tiny-en-q8-stream-fit-audio"],
        )
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", ["whisper-base-en-q8-stream"])],
            ["whisper-base-en-q8"],
        )
        with self.assertRaises(bench.BenchmarkError):
            bench.select_models(manifest, "ci", ["llama-qwen05-q4km-stream"])
        # #402: a transcribe model streams, but has no encoder window to fit.
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", ["moonshine-streaming-tiny-q8-stream"])],
            ["moonshine-streaming-tiny-q8"],
        )
        with self.assertRaises(bench.BenchmarkError):
            bench.select_models(manifest, "ci", ["moonshine-streaming-tiny-q8-stream-fit-audio"])

    def test_embeddings_scenario_only_on_llama_entries_that_ask_for_it(self) -> None:
        manifest = bench.load_manifest()
        wanted = ["llama-qwen05-q4km-embeddings"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual(
            [(sid, m["id"], w) for sid, m, w in bench.plan_scenarios(selected, wanted)],
            [("llama-qwen05-q4km-embeddings", "llama-qwen05-q4km", "embeddings")],
        )
        self.assertEqual(bench.metric_direction("batchedTextsPerSecond"), "higher")
        self.assertIsNone(bench.metric_direction("batchedSpeedup"))
        for model_id, value in (("whisper-tiny-en-q8", True), ("llama-qwen05-q40", "yes")):
            with self.subTest(model=model_id):
                broken = copy.deepcopy(manifest)
                next(m for m in broken["models"] if m["id"] == model_id)["embeddings"] = value
                self.assertTrue(any("embeddings must be true" in e for e in bench.validate_manifest(broken)))

    def test_parallel_scenario_only_on_llama_entries_that_ask_for_it(self) -> None:
        manifest = bench.load_manifest()
        wanted = ["llama-qwen05-q4km-parallel"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual(
            [(sid, m["id"], w) for sid, m, w in bench.plan_scenarios(selected, wanted)],
            [("llama-qwen05-q4km-parallel", "llama-qwen05-q4km", "parallel")],
        )
        self.assertEqual(bench.metric_direction("batchedTokensPerSecond"), "higher")
        for model_id, value in (("whisper-tiny-en-q8", True), ("llama-qwen05-q40", "yes")):
            with self.subTest(model=model_id):
                broken = copy.deepcopy(manifest)
                next(m for m in broken["models"] if m["id"] == model_id)["parallel"] = value
                self.assertTrue(any("parallel must be true" in e for e in bench.validate_manifest(broken)))

    def test_shared_scenario_only_on_llama_entries_that_ask_for_it(self) -> None:
        manifest = bench.load_manifest()
        wanted = ["llama-qwen05-q4km-shared"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual(
            [(sid, m["id"], w) for sid, m, w in bench.plan_scenarios(selected, wanted)],
            [("llama-qwen05-q4km-shared", "llama-qwen05-q4km", "shared")],
        )
        self.assertEqual(bench.metric_direction("concurrentTokensPerSecond"), "higher")
        self.assertIsNone(bench.metric_direction("engineRssMb"))
        for model_id, value in (("whisper-tiny-en-q8", True), ("llama-qwen05-q40", "yes")):
            with self.subTest(model=model_id):
                broken = copy.deepcopy(manifest)
                next(m for m in broken["models"] if m["id"] == model_id)["shared"] = value
                self.assertTrue(any("shared must be true" in e for e in bench.validate_manifest(broken)))

    def test_step_cache_scenario_only_on_diffusion_entries_that_ask_for_it(self) -> None:
        manifest = bench.load_manifest()
        wanted = ["diffusion-sd15-q8-step-cache"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual(
            [(sid, m["id"], w) for sid, m, w in bench.plan_scenarios(selected, wanted)],
            [("diffusion-sd15-q8-step-cache", "diffusion-sd15-q8", "step-cache")],
        )
        for model_id, value in (("llama-qwen05-q40", True), ("diffusion-sdxs-512", "yes")):
            with self.subTest(model=model_id):
                broken = copy.deepcopy(manifest)
                next(m for m in broken["models"] if m["id"] == model_id)["stepCache"] = value
                self.assertTrue(any("stepCache must be true" in e for e in bench.validate_manifest(broken)))

    def test_child_args_pass_the_workload(self) -> None:
        args = bench.child_args(
            "w-stream", "whisper", "CPU_ONLY", Path("out.json"), Path("m.bin"), Path("a.wav"), 5, "stream"
        )
        self.assertEqual(args[args.index("--workload") + 1], "stream")
        self.assertNotIn(
            "--workload", bench.child_args("l", "llama", "CPU_ONLY", Path("out.json"), Path("m.gguf"), None, 5)
        )

    def test_speculative_scenario_runs_in_the_extended_set_with_its_draft(self) -> None:
        manifest = bench.load_manifest()
        target = next(m for m in manifest["models"] if m["id"] == "llama-qwen15-q40")
        self.assertEqual(target["draft"], "llama-qwen05-q4km")
        self.assertEqual(
            bench.model_scenarios(target),
            [("llama-qwen15-q40", None), ("llama-qwen15-q40-speculative", "speculative")],
        )
        ci_ids = [sid for sid, _, _ in bench.plan_scenarios(bench.select_models(manifest, "ci", None), None)]
        self.assertFalse([sid for sid in ci_ids if sid.endswith("-speculative")], "never in the ci set")
        extended = bench.select_models(manifest, "extended", None)
        self.assertEqual(
            len(extended), len(manifest["models"]), "the draft is an existing entry: nothing new to download"
        )
        self.assertIn(
            ("llama-qwen15-q40-speculative", "speculative"),
            [(sid, w) for sid, _, w in bench.plan_scenarios(extended, None)],
        )
        # Named alone, the speculative scenario brings its draft for fetching / copying, but never runs it.
        wanted = ["noop", "llama-qwen15-q40-speculative"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual([m["id"] for m in selected], ["llama-qwen15-q40", "llama-qwen05-q4km"])
        plan = bench.plan_scenarios(selected, wanted)
        self.assertEqual(
            [(sid, m["id"], w) for sid, m, w in plan],
            [("llama-qwen15-q40-speculative", "llama-qwen15-q40", "speculative")],
        )
        self.assertEqual(bench.draft_id(plan[0][1], plan[0][2]), "llama-qwen05-q4km")
        self.assertIsNone(bench.draft_id(target, None))
        # The plain scenario needs no draft; both together select each model once.
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", ["llama-qwen15-q40"])], ["llama-qwen15-q40"]
        )
        both = ["llama-qwen05-q4km", "llama-qwen15-q40-speculative"]
        self.assertEqual(
            [m["id"] for m in bench.select_models(manifest, "ci", both)], ["llama-qwen05-q4km", "llama-qwen15-q40"]
        )

    def test_child_args_pass_the_draft(self) -> None:
        args = bench.child_args(
            "t-speculative", "llama", "CPU_ONLY", Path("o.json"), Path("t.gguf"), None, 5, "speculative", Path("d.gguf")
        )
        self.assertEqual(args[args.index("--workload") + 1], "speculative")
        self.assertEqual(args[args.index("--draft") + 1], "d.gguf")
        self.assertNotIn("--draft", bench.child_args("l", "llama", "CPU_ONLY", Path("o.json"), Path("m.gguf"), None, 5))

    def test_a_speech_scenario_brings_its_projector(self) -> None:
        manifest = bench.load_manifest()
        wanted = ["noop", "speech-kokoro-82m-f32"]
        selected = bench.select_models(manifest, "ci", wanted)
        self.assertEqual([m["id"] for m in selected], ["speech-kokoro-82m-f32", "speech-kokoro-82m-mmproj-f16"])
        plan = bench.plan_scenarios(selected, wanted)
        self.assertEqual([(sid, w) for sid, _, w in plan], [("speech-kokoro-82m-f32", None)])
        self.assertEqual(bench.projector_id(plan[0][1]), "speech-kokoro-82m-mmproj-f16")
        self.assertIsNone(bench.projector_id({"id": "l", "engine": "llama"}))
        with self.assertRaises(bench.BenchmarkError):
            bench.select_models(manifest, "ci", ["speech-kokoro-82m-mmproj-f16"])  # a file, not a scenario
        args = bench.child_args(
            "s", "speech", "CPU_ONLY", Path("o.json"), Path("m.gguf"), None, 5, projector=Path("p.gguf")
        )
        self.assertEqual(args[args.index("--projector") + 1], "p.gguf")

    def test_rejects_invalid_projectors(self) -> None:
        manifest = bench.load_manifest()
        index = {m["id"]: i for i, m in enumerate(manifest["models"])}
        speech, projector = index["speech-kokoro-82m-f32"], index["speech-kokoro-82m-mmproj-f16"]
        cases: list[tuple[str, int, str, Any]] = [
            ("must be the id of a speech-projector", speech, "projector", None),
            ("must be the id of a speech-projector", speech, "projector", "llama-qwen05-q4km"),
            ("must be in 'ci'", projector, "set", "extended"),
            ("only for speech", index["llama-qwen05-q4km"], "projector", "speech-kokoro-82m-mmproj-f16"),
        ]
        for expected, i, key, value in cases:
            with self.subTest(expected=expected, value=value):
                broken = copy.deepcopy(manifest)
                broken["models"][i][key] = value
                errors = bench.validate_manifest(broken)
                self.assertTrue(any(expected in e for e in errors), errors)

    def test_rejects_invalid_drafts(self) -> None:
        manifest = bench.load_manifest()
        index = {m["id"]: i for i, m in enumerate(manifest["models"])}
        target = index["llama-qwen15-q40"]
        cases: list[tuple[str, int, Any, dict[str, Any]]] = [
            ("another entry", target, "llama-nope", {}),
            ("another entry", target, "llama-qwen15-q40", {}),
            ("another entry", target, 7, {}),
            ("must be a llama entry", target, "whisper-tiny-en-q8", {}),
            ("only for llama", index["whisper-tiny-en-q8"], "llama-qwen05-q4km", {}),
            ("ci set or in 'ci'", index["llama-qwen05-q4km"], "llama-qwen05-q40", {}),
            ("must not have a draft itself", target, "llama-qwen05-q40", {"llama-qwen05-q40": "llama-qwen05-q4km"}),
        ]
        for expected, i, draft, extra in cases:
            with self.subTest(expected=expected, draft=draft):
                broken = copy.deepcopy(manifest)
                broken["models"][i]["draft"] = draft
                for model_id, its_draft in extra.items():
                    broken["models"][index[model_id]]["draft"] = its_draft
                errors = bench.validate_manifest(broken)
                self.assertTrue(any(expected in e for e in errors), errors)
        # An extended target may use an extended draft.
        ok = copy.deepcopy(manifest)
        ok["models"][target]["draft"] = "llama-qwen05-q40"
        self.assertEqual(bench.validate_manifest(ok), [])

    def test_run_passes_the_draft_to_the_jvm_child(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            dist = work / "dist"
            dist.mkdir()
            (dist / "benchmarks-jvm.jar").write_bytes(b"")
            paths = {"llama-qwen15-q40": work / "target.gguf", "llama-qwen05-q4km": work / "draft.gguf"}
            calls: list[list[str]] = []

            def child(_java: str, _natives: Any, args: list[str], *_rest: Any) -> tuple[int, float | None, str]:
                calls.append(args)
                scenario = args[args.index("--scenario") + 1]
                report = {
                    "scenario": {
                        "status": "ok",
                        "backend": {"requested": "CPU_ONLY", "active": "CPU_ONLY"},
                        "metrics": {"greedySpeedup": {"samples": [1.5]}} if scenario != "noop" else {},
                        "details": {"reportOnly": True} if scenario != "noop" else {},
                    }
                }
                Path(args[args.index("--out") + 1]).write_text(json.dumps(report), encoding="utf-8")
                return 0, 100.0, ""

            patches: list[Any] = [
                unittest.mock.patch.object(bench, "DIST_LIB", dist),
                unittest.mock.patch.object(bench, "native_dirs", return_value={}),
                unittest.mock.patch.object(bench, "time_command", return_value=[]),
                unittest.mock.patch.object(bench, "java_binary", return_value="java"),
                unittest.mock.patch.object(bench, "verified_inputs", return_value=paths),
                unittest.mock.patch.object(bench, "run_jvm_child", side_effect=child),
                unittest.mock.patch.object(bench, "local_host", return_value={"fingerprint": FP_A}),
                unittest.mock.patch.object(bench, "submodule_commits", return_value={}),
                unittest.mock.patch.object(bench, "run_text", return_value="0" * 40),
            ]
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                for patch in patches:
                    stack.enter_context(patch)
                stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
                rc = bench.main(
                    ["run", "--skip-build", "--scenarios", "llama-qwen15-q40-speculative", "--out", str(work / "out")]
                )
            self.assertEqual(rc, 0)
            self.assertEqual([c[c.index("--scenario") + 1] for c in calls], ["noop", "llama-qwen15-q40-speculative"])
            args = calls[1]
            self.assertEqual(args[args.index("--model") + 1], str(paths["llama-qwen15-q40"]))
            self.assertEqual(args[args.index("--workload") + 1], "speculative")
            self.assertEqual(args[args.index("--draft") + 1], str(paths["llama-qwen05-q4km"]))
            report = json.loads((work / "out" / "report.json").read_text(encoding="utf-8"))
            entry = report["scenarios"][1]
            self.assertEqual(entry["model"], "llama-qwen15-q40")
            self.assertEqual(entry["details"]["draftModel"], "llama-qwen05-q4km")
            self.assertEqual(entry["metrics"]["greedySpeedup"]["median"], 1.5)

    def test_ids_must_be_strings_that_match_entirely(self) -> None:
        manifest = bench.load_manifest()
        for bad in (123, None, "Upper", "trailing\n", "a_b", "-lead", ""):
            with self.subTest(id=bad):
                broken = copy.deepcopy(manifest)
                broken["models"][0]["id"] = bad
                self.assertTrue(any("id must be a string" in e for e in bench.validate_manifest(broken)), bad)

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
        self.assertEqual(
            bench.LICENSE_ALLOWLIST,
            {"MIT", "Apache-2.0", "CreativeML-OpenRAIL-M", "OpenRAIL++-M", "CC-BY-4.0", "OpenMDW-1.1"},
        )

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

    def test_non_zero_exit_fails_the_scenario(self) -> None:
        ok_child: dict[str, Any] = {
            "scenario": {"status": "ok", "backend": {"requested": "CPU_ONLY"}, "metrics": {}, "details": {}}
        }
        interrupted = bench.jvm_scenario_entry("a", "a", "CPU_ONLY", copy.deepcopy(ok_child), 137, "killed", 900.0, 1.0)
        self.assertEqual(interrupted["status"], "failed")
        self.assertIn("exited with 137", interrupted["error"])
        self.assertNotIn("peakRssMb", interrupted["metrics"])
        clean = bench.jvm_scenario_entry("a", "a", "CPU_ONLY", copy.deepcopy(ok_child), 0, "", 900.0, 1.0)
        self.assertEqual(clean["status"], "ok")
        self.assertNotIn("error", clean)
        # A zero exit with a structured failure keeps the report's own status and error.
        failed_child = copy.deepcopy(ok_child)
        failed_child["scenario"].update(status="failed", error="model load failed")
        reported = bench.jvm_scenario_entry("a", "a", "CPU_ONLY", failed_child, 0, "", 900.0, 1.0)
        self.assertEqual((reported["status"], reported["error"]), ("failed", "model load failed"))
        missing = bench.jvm_scenario_entry("a", "a", "CPU_ONLY", None, 1, "boom", None, 1.0)
        self.assertEqual(missing["status"], "failed")
        self.assertIn("wrote no report: boom", missing["error"])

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
        # Distinct commit prefixes, so every group has its own <date>-<sha12>.json and reaches the loader.
        groups = {
            "fingerprint": [record(d, fp=FP_B, commit=f"b{d:039x}") for d in range(1, 8)],
            "version": [record(d, version="0.2.0", commit=f"c{d:039x}") for d in range(1, 8)],
            "trigger": [record(d, trigger="pull_request", commit=f"d{d:039x}") for d in range(1, 8)],
        }
        history = self.write_history([r for g in groups.values() for r in g])
        loaded = bench.load_records(history)
        self.assertEqual(len(loaded), 21)
        for name, group in groups.items():
            with self.subTest(group=name):
                self.assertEqual(sum(1 for r in loaded if r in group), 7)
        # Each group alone would be a baseline for a current record of its own kind: only the filter excludes it.
        self.assertEqual(len(bench.history_before(loaded, record(9, fp=FP_B))), 7)
        self.assertEqual(len(bench.history_before(loaded, record(9, version="0.2.0"))), 7)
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

    def test_ab_rejects_other_or_missing_fingerprints(self) -> None:
        main = self.write("main.json", record(1, trigger="local"))
        other = self.write("other.json", record(2, decode=70.0, trigger="local", fp=FP_B))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = bench.main(["compare", "--baseline", str(main), "--current", str(other), "--report-only"])
        self.assertEqual(rc, 2)
        self.assertIn("not compared", err.getvalue())
        missing = record(2, trigger="local")
        del missing["host"]["fingerprint"]
        rc, _ = self.cli("compare", "--baseline", str(main), "--current", str(self.write("m.json", missing)))
        self.assertEqual(rc, 2)
        # Two null fingerprints are not the same host (never stringified to a matching "None").
        null_base, null_current = record(1, trigger="local"), record(2, decode=70.0, trigger="local")
        null_base["host"]["fingerprint"] = None
        null_current["host"]["fingerprint"] = None
        rc, _ = self.cli(
            "compare",
            "--baseline",
            str(self.write("nb.json", null_base)),
            "--current",
            str(self.write("nc.json", null_current)),
        )
        self.assertEqual(rc, 2)
        self.assertEqual(bench.history_before([null_base], null_current), [])

    def test_ab_matches_the_active_backend(self) -> None:
        main = self.write("main.json", record(1, trigger="local", requested="AUTO", active="GPU_VULKAN"))
        cpu = self.write("cpu.json", record(2, decode=40.0, trigger="local", requested="AUTO", active="CPU_ONLY"))
        rc, out = self.cli("compare", "--baseline", str(main), "--current", str(cpu))
        self.assertEqual(rc, 0, out)
        self.assertIn("not compared (active CPU_ONLY vs GPU_VULKAN)", out)
        self.assertNotIn("regressed", out)
        vulkan = self.write("vk.json", record(2, decode=40.0, trigger="local", requested="AUTO", active="GPU_VULKAN"))
        self.assertEqual(self.cli("compare", "--baseline", str(main), "--current", str(vulkan))[0], 1)

    def speculative(self, day: int, speedup: float, report_only_detail: bool = True, **kwargs: Any) -> dict[str, Any]:
        """`record` plus a speculative scenario (report-only) next to its llama one."""
        r = record(day, **kwargs)
        metric = {"median": speedup, "min": speedup, "max": speedup, "cv": 0.01, "samples": [speedup]}
        rate = {**metric, "median": 30.0 * speedup, "samples": [30.0 * speedup]}
        r["scenarios"].append(
            {
                "id": "llama-qwen15-q40-speculative",
                "model": "llama-qwen15-q40",
                "status": "ok",
                "backend": {"requested": "CPU_ONLY", "active": "CPU_ONLY", "threads": 4, "flashAttention": True},
                "metrics": {
                    "greedySpeculativeDecodeTokensPerSecond": rate,
                    "greedySpeedup": metric,
                    "loadMs": {**metric, "median": 2000.0, "samples": [2000.0]},
                },
                "details": {"reportOnly": True, "greedyOutputMatches": True} if report_only_detail else {},
            }
        )
        return r

    def test_speculative_scenario_is_report_only(self) -> None:
        history = self.write_history([self.speculative(d, 2.0) for d in range(1, 8)] + [self.speculative(8, 0.5)])
        # Collapsed tokens/s and speedup in the two most recent records: reported, never a regression.
        rows, failed, _ = bench.compare_records(self.speculative(9, 0.5), history)
        self.assertFalse(failed)
        speculative = [r for r in rows if r["scenario"] == "llama-qwen15-q40-speculative"]
        self.assertEqual(
            {r["metric"] for r in speculative}, {"greedySpeculativeDecodeTokensPerSecond", "greedySpeedup", "loadMs"}
        )
        self.assertEqual({r["verdict"] for r in speculative}, {"report only"})
        self.assertEqual(next(r["current"] for r in speculative if r["metric"] == "greedySpeedup"), 0.5)
        self.assertTrue(all(r["change"] is None and r["baseline"] is None for r in speculative))
        # The other scenarios are still judged.
        self.assertEqual(
            self.verdicts([r for r in rows if r["scenario"] == "llama-qwen05-q4km"])["decodeTokensPerSecond"], "ok"
        )
        # A/B: a 4x slower speculative run passes; the id suffix alone marks it report-only.
        main = self.write("main.json", self.speculative(1, 2.0, report_only_detail=False, trigger="local"))
        branch = self.write("branch.json", self.speculative(2, 0.5, report_only_detail=False, trigger="local"))
        rc, out = self.cli("compare", "--baseline", str(main), "--current", str(branch))
        self.assertEqual(rc, 0, out)
        self.assertIn("report only", out)
        self.assertNotIn("regressed", out)

    def test_report_only_detection(self) -> None:
        self.assertTrue(bench.is_report_only({"id": "x-speculative"}))
        self.assertTrue(bench.is_report_only({"id": "x", "details": {"reportOnly": True}}))
        self.assertFalse(bench.is_report_only({"id": "x", "details": {"reportOnly": "yes"}}))
        self.assertFalse(bench.is_report_only({"id": "llama-qwen15-q40", "details": None}))

    def test_non_positive_rss_baseline_is_not_divided(self) -> None:
        for baseline in (0.0, -20.0):
            with self.subTest(baseline=baseline):
                self.assertIsNone(bench.relative_change("peakRssMb", baseline, -10.0))
                rows = bench.judge(record(2, rss=-10.0), [record(1, rss=baseline)], 1)
                verdict = next(r["verdict"] for r in rows.values() if r["metric"] == "peakRssMb")
                self.assertEqual(verdict, "not comparable (baseline <= 0)")
        self.assertAlmostEqual(bench.relative_change("peakRssMb", 100.0, 120.0) or 0.0, 0.2)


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

    def test_paths_with_spaces(self) -> None:
        user = "/" + "/".join(("Users", "John Smith", "models"))
        text = f"cannot open {user}/m.gguf: no such file; runner /Build Cache/bin and C:\\Program Files\\Java\\bin"
        self.assertTrue(bench.find_absolute_paths("/Build Cache/bin"))
        scrubbed = bench.scrub(text)
        self.assertEqual(bench.find_absolute_paths(scrubbed), [])
        self.assertNotIn("John", scrubbed)
        self.assertNotIn("Cache", scrubbed)
        self.assertNotIn("Program", scrubbed)
        self.assertEqual(scrubbed, "cannot open <path>: no such file; runner <path> and <path>")
        # Labels, rates and URLs are not paths.
        for keep in (
            "12 tok/s and 3 MB/s",
            "https://huggingface.co/a/b/resolve/c/f.gguf",
            "android:Pixel-8",
            "a/b c/d",
        ):
            with self.subTest(text=keep):
                self.assertEqual(bench.scrub(keep), keep)

    def test_runner_label(self) -> None:
        for good in ("local", "ubuntu-latest", "android:Pixel-8_Pro", "macos-14+m1"):
            self.assertEqual(bench.check_label(good, "runner"), good)
        for bad in ("/Build Cache/bin", "a b", "", "x" * 65, "C:\\runner", "../up"):
            with self.subTest(label=bad), self.assertRaises(bench.BenchmarkError):
                bench.check_label(bad, "runner")
        with self.assertRaises(bench.BenchmarkError):
            bench.local_host("/Build Cache/bin")
        self.assertEqual(bench.safe_label("android:Pixel 8 Pro (EU)"), "android:Pixel-8-Pro-EU")
        rc, _ = self.cli("run", "--runner", "/Build Cache/bin", "--skip-build")
        self.assertEqual(rc, 1)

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

    def test_same_size_cache_hit_is_hashed(self) -> None:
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
        cached = bench.model_path(cache, entry)
        cached.parent.mkdir(parents=True)
        cached.write_bytes(b"X" * len(payload))  # right size, wrong bytes
        with contextlib.redirect_stderr(io.StringIO()):
            paths = bench.verified_inputs([entry], cache)
        self.assertEqual(paths["tiny"].read_bytes(), payload)
        # Without a source to fetch from, a damaged same-size entry fails instead of being benchmarked.
        cached.write_bytes(b"Y" * len(payload))
        source.unlink()
        with (
            contextlib.redirect_stderr(io.StringIO()),
            unittest.mock.patch.object(bench.time, "sleep"),  # no back-off between the failing download attempts
            self.assertRaises(bench.BenchmarkError),
        ):
            bench.verified_inputs([entry], cache)


class AndroidInputTest(unittest.TestCase):
    def test_device_names_are_digest_qualified(self) -> None:
        self.assertEqual(bench.device_name("ab" * 32, Path("x") / "model.gguf"), "abababababab-model.gguf")
        self.assertNotEqual(bench.device_name("ab" * 32, Path("m.gguf")), bench.device_name("cd" * 32, Path("m.gguf")))

    def test_sha256sum_output(self) -> None:
        digest = "0123456789abcdef" * 4
        self.assertEqual(bench.parse_sha256sum(f"{digest}  files/kggml-bench/m.gguf\n"), digest)
        self.assertIsNone(bench.parse_sha256sum("/system/bin/sh: sha256sum: inaccessible or not found"))
        self.assertIsNone(bench.parse_sha256sum(""))

    def test_fresh_copy_without_device_sha256sum_is_hashed_on_the_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "m.gguf"
            local.write_bytes(b"model")
            digest = hashlib.sha256(b"model").hexdigest()
            with (
                unittest.mock.patch.object(bench, "adb", return_value=""),
                unittest.mock.patch.object(bench, "device_input_ok", return_value=None),
            ):
                with unittest.mock.patch.object(bench, "device_stream_sha256", return_value=digest):
                    self.assertEqual(bench.push_input("emu", local, digest), bench.device_name(digest, local))
                for streamed in ("0" * 64, None):
                    with (
                        self.subTest(streamed=streamed),
                        unittest.mock.patch.object(bench, "device_stream_sha256", return_value=streamed),
                        self.assertRaises(bench.BenchmarkError),
                    ):
                        bench.push_input("emu", local, digest)


class AndroidInstrumentationTest(unittest.TestCase):
    """cmd_android with a fake adb whose instrumentation leaves an `ok` report and prints `output`."""

    def scenario(self, output: str, report: str | None = None) -> tuple[int, dict[str, Any]]:
        if report is None:
            report = json.dumps(
                {
                    "scenario": {
                        "status": "ok",
                        "backend": {"requested": "CPU_ONLY"},
                        "metrics": {},
                        "details": {"peakRssRawMb": 100.0},
                    }
                }
            )

        def adb(_serial: str, *args: str, **_options: Any) -> str:
            if args[:3] == ("shell", "pm", "list"):
                return f"instrumentation:{bench.ANDROID_PACKAGE}/androidx.test.runner.AndroidJUnitRunner (target=x)\n"
            if args[0] == "shell" and args[1].startswith("am instrument"):
                return output
            return report if args[0] == "exec-out" else ""

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            patches: list[Any] = [
                unittest.mock.patch.object(bench, "adb", side_effect=adb),
                unittest.mock.patch.object(bench.glob, "glob", return_value=[str(Path(tmp))]),
                unittest.mock.patch.object(bench, "select_models", return_value=[]),
                unittest.mock.patch.object(bench, "verified_inputs", return_value={}),
                unittest.mock.patch.object(bench, "plan_scenarios", return_value=[]),
                unittest.mock.patch.object(bench, "android_host", return_value={"fingerprint": FP_A}),
                unittest.mock.patch.object(bench, "submodule_commits", return_value={}),
                unittest.mock.patch.object(bench, "run_text", return_value="0" * 40),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ]
            with contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                rc = bench.main(["android", "--serial", "emu", "--skip-build", "--cache", tmp, "--out", str(out)])
            return rc, json.loads((out / "report.json").read_text(encoding="utf-8"))["scenarios"][0]

    def test_a_passed_instrumentation_keeps_the_report(self) -> None:
        for newline in ("\n", "\r\n"):
            rc, entry = self.scenario(newline.join(["", "Time: 1.234", "", "OK (1 test)", "", ""]))
            self.assertEqual((rc, entry["status"]), (0, "ok"))
            self.assertNotIn("error", entry)

    def test_a_failed_instrumentation_fails_the_scenario_despite_an_ok_report(self) -> None:
        for output in (
            "INSTRUMENTATION_RESULT: shortMsg=Process crashed.\nINSTRUMENTATION_CODE: 0\n",
            "There was 1 failure:\n1) benchmark\n\nFAILURES!!!\nTests run: 1,  Failures: 1\n",
            "",
        ):
            with self.subTest(output=output):
                rc, entry = self.scenario(output)
                self.assertEqual((rc, entry["status"]), (1, "failed"))
                self.assertIn("the instrumentation did not pass", entry["error"])
                self.assertIn(output.strip()[-20:], entry["error"])

    def test_a_missing_report_is_named(self) -> None:
        rc, entry = self.scenario("OK (1 test)\n", report="cat: no such file")
        self.assertEqual((rc, entry["status"]), (1, "failed"))
        self.assertIn("wrote no report", entry["error"])


class ChildTimeoutTest(Workspace):
    @unittest.skipUnless(os.name == "posix", "process groups are POSIX")
    def test_timeout_kills_the_whole_process_group(self) -> None:
        pid_file = self.dir / "grandchild.pid"
        # A wrapper (like /usr/bin/time) whose child (like java) would outlive it.
        script = f"sleep 60 & echo $! > '{pid_file}'; wait"
        rc, _ = bench.run_in_session(["sh", "-c", script], self.dir, dict(os.environ), timeout=1.0)
        self.assertIsNone(rc)
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(alive(pid), f"grandchild {pid} survived the timeout")

    def test_exit_code_and_stderr(self) -> None:
        rc, err = bench.run_in_session(["sh", "-c", "echo oops >&2; exit 3"], self.dir, dict(os.environ), timeout=30)
        self.assertEqual((rc, err.strip()), (3, "oops"))


def alive(pid: int) -> bool:
    """Whether `pid` still runs (a zombie waiting for its reaper counts as gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


if __name__ == "__main__":
    unittest.main(verbosity=1)
