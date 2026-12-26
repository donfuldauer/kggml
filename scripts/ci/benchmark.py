#!/usr/bin/env python3
"""Kggml benchmark driver (issue #288): runs the `:benchmarks` harness over the public engine APIs and compares results.

The only entry point of the benchmark suite, shared by .github/workflows/benchmarks.yml, `./scripts/ci-local.sh --only
bench` and contributors (benchmarks/README.md). Standard library only, Python 3.10+; run it as
`python3 -I scripts/ci/benchmark.py <command>`.

Commands:
  fetch-models [--set ci|extended] [--scenarios a,b] [--cache DIR]
      Downloads the benchmarks/models.json entries into <cache>/<sha256>/<file> (default ~/.cache/kggml/bench-models,
      or $KGGML_BENCH_CACHE): a temporary file, SHA-256 and size verified, then renamed.
  run [--set ci|extended] [--scenarios a,b] [--backends cpu,metal,vulkan] [--cpu-variant NAME] [--repetitions 5]
      [--out DIR] [--skip-build]
      Builds :benchmarks:benchmarkDist (scripts/ci/gradle-strict.sh), then runs `noop` and every scenario x backend in
      its own JVM (-Xms512m -Xmx2g) under /usr/bin/time (peak RSS), on the host native builds of build-host.sh.
      Writes <out>/<scenario>-<backend>.json and the combined <out>/report.json.
  android --serial SERIAL [--set ...] [--scenarios ...] [--backends ...] [--out DIR] [--skip-build]
      [--timeout-minutes 60]
      The same scenarios on a connected device / emulator through the :benchmarks device-test APK. The inputs are
      copied as <sha256[:12]>-<file> and reused only when their size and SHA-256 match on the device; a scenario
      whose instrumentation exceeds --timeout-minutes is stopped (am force-stop) and fails.
  compare --baseline DIR|FILE --current FILE [--format text|markdown] [--report-only]
      Prints the comparison table; exits 1 on a regression (rules in benchmarks/README.md, "Regression rules"), 2 when
      an A/B baseline file comes from another host fingerprint (or either fingerprint is missing). Scenarios are
      matched on the requested and the active backend; a row whose active backends differ is "not compared".
  summary --history DIR --current FILE
      Markdown table for $GITHUB_STEP_SUMMARY, with the "vs last release" column.
  record --history DIR --report FILE
      Files a report into the nightly history as <DIR>/<fingerprint>/<yyyy-mm-dd>-<sha12>.json (benchmarks.yml).
  validate-manifest [--manifest FILE]
      Checks benchmarks/models.json (commit-pinned URLs, SHA-256, sizes, licence allowlist, drafts).

`--set ci` selects the CI entries of the manifest, `--set extended` every entry. `--scenarios` names manifest ids
(and overrides `--set`); `noop` always runs, because every other scenario's peakRssMb is measured against it.
A llama entry with `"draft": "<llama id>"` also runs `<id>-speculative` (speculative decoding, #299) with that model
as the harness's `--draft`; the draft is fetched and copied with it, and `compare` lists its metrics without judging
them. A speech entry (text-to-speech, #414) names its `"projector": "<speech-projector id>"`, passed as `--projector`.
A llama entry with `"embeddings": true` also runs `<id>-embeddings` (single against batched `embed`, #417), one with
`"parallel": true` `<id>-parallel` (four generations one after the other against one `generateBatch`, #421), and one
with `"shared": true` `<id>-shared` (four engines on one loaded model, #415).
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "benchmarks" / "models.json"
SCHEMA_VERSION = 1

# The JVM harness (benchmarks/build.gradle.kts): a plain Sync of jvmJar + jvmRuntimeClasspath.
DIST_TASK = ":benchmarks:benchmarkDist"
DIST_LIB = REPO_ROOT / "benchmarks" / "build" / "benchmark-dist" / "lib"
MAIN_CLASS = "com.donfuldauer.kggml.benchmarks.BenchmarkMainKt"
JVM_OPTIONS = ("-Xms512m", "-Xmx2g")

# The Android device-test APK and its instrumentation (benchmarks/src/androidDeviceTest).
ANDROID_TASK = ":benchmarks:assembleAndroidDeviceTest"
ANDROID_APK_GLOB = "benchmarks/build/outputs/apk/**/*.apk"
ANDROID_PACKAGE = "com.donfuldauer.kggml.benchmarks.test"
ANDROID_TEST_CLASS = "com.donfuldauer.kggml.benchmarks.AndroidBenchmarkTest"
ANDROID_STAGING = "/data/local/tmp/kggml-bench"
ANDROID_FILES_DIR = "files/kggml-bench"

DEFAULT_REPETITIONS = 5
DEFAULT_WARMUP = 1
DEFAULT_LOAD_REPETITIONS = 3
CHILD_TIMEOUT_SECONDS = 30 * 60
# One `am instrument -w` (one scenario on one backend, including model load) on a device.
DEFAULT_ANDROID_TIMEOUT_MINUTES = 60

NOOP = "noop"
ENGINES = ("whisper", "llama", "diffusion", "transcribe", "speech")
# A speech entry (text-to-speech, #414) names its `projector`, an entry of this kind: a file without scenarios.
PROJECTOR_KIND = "speech-projector"
# The scenarios of a whisper model: scenario id suffix -> the harness's --workload (benchmarks/README.md, #399).
WHISPER_WORKLOADS = {"": "transcribe", "-stream": "stream", "-stream-fit-audio": "stream-fit-audio"}
# The scenarios of a transcribe (Moonshine streaming, #402) model: the same, without an encoder window to fit.
TRANSCRIBE_WORKLOADS = {"": "transcribe", "-stream": "stream"}
# Engines whose scenarios read the manifest's audio clip.
AUDIO_ENGINES = frozenset({"whisper", "transcribe"})
# A llama entry with a `draft` (another llama entry's id) adds `<id>-speculative`: the harness's --workload speculative
# with that model as --draft (#299). Report-only: `compare` lists its metrics and never judges them.
SPECULATIVE_SUFFIX = "-speculative"
SPECULATIVE_WORKLOAD = "speculative"
# A llama entry with `"embeddings": true` adds `<id>-embeddings`: the harness's --workload embeddings (#417).
EMBEDDINGS_SUFFIX = "-embeddings"
EMBEDDINGS_WORKLOAD = "embeddings"
# A llama entry with `"parallel": true` adds `<id>-parallel`: the harness's --workload parallel (#421).
PARALLEL_SUFFIX = "-parallel"
PARALLEL_WORKLOAD = "parallel"
# A llama entry with `"shared": true` adds `<id>-shared`: the harness's --workload shared (#415).
SHARED_SUFFIX = "-shared"
SHARED_WORKLOAD = "shared"
# A diffusion entry with `"stepCache": true` adds `<id>-step-cache`: the harness's --workload step-cache (#423,
# report-only).
STEP_CACHE_SUFFIX = "-step-cache"
STEP_CACHE_WORKLOAD = "step-cache"
# Scenario detail the harness writes on a report-only scenario (BenchmarkRunner.REPORT_ONLY).
REPORT_ONLY_DETAIL = "reportOnly"
REPORT_ONLY_VERDICT = "report only"
SETS = ("ci", "extended")
# CC-BY-4.0 and OpenMDW-1.1: NVIDIA's FastConformer models (#403), downloaded at run time and never redistributed.
LICENSE_ALLOWLIST = frozenset(
    {"MIT", "Apache-2.0", "CreativeML-OpenRAIL-M", "OpenRAIL++-M", "CC-BY-4.0", "OpenMDW-1.1"}
)
# CLI backend names -> com.donfuldauer.kggml.core.ComputeBackend.
BACKENDS = {
    "cpu": "CPU_ONLY",
    "metal": "GPU_METAL",
    "vulkan": "GPU_VULKAN",
    "opencl": "GPU_OPENCL",
    "auto": "AUTO",
}

# Host native builds (build-host.sh): <build dir>, the -D property the engines read, the JNI library, the module.
NATIVE_BUILDS = {
    "runtime": ("native", "kggml.native.path", "kggml_runtime_jni", "kggml-runtime"),
    "whisper": ("native-whisper", "kggml.whisper.native.path", "kggml_whisper_jni", "kggml-whisper"),
    "llama": ("native-llama", "kggml.llama.native.path", "kggml_llama_jni", "kggml-llama"),
    "diffusion": ("native-diffusion", "kggml.diffusion.native.path", "kggml_diffusion_jni", "kggml-diffusion"),
    "transcribe": ("native-transcribe", "kggml.transcribe.native.path", "kggml_transcribe_jni", "kggml-transcribe"),
    # SpeechSynthesizer is in kggml-llama's multimodal add-on, built with the engine.
    "speech": ("native-llama", "kggml.llama.native.path", "kggml_llama_mtmd_jni", "kggml-llama"),
}
SUBMODULES = {
    "ggmlCommit": "kggml-runtime/native/third_party/ggml",
    "whisperCommit": "kggml-whisper/native/third_party/whisper.cpp",
    "llamaCommit": "kggml-llama/native/third_party/llama.cpp",
    "diffusionCommit": "kggml-diffusion/native/third_party/stable-diffusion.cpp",
    "transcribeCommit": "kggml-transcribe/native/third_party/transcribe.cpp",
}

URL_RE = re.compile(r"^https://huggingface\.co/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/resolve/([0-9a-f]{40})/([^/?#]+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# The line JUnit prints when every test of an `am instrument` run passed (a crash or a failure prints none).
INSTRUMENTATION_OK_RE = re.compile(r"^OK \(\d+ tests?\)\s*$", re.MULTILINE)
ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")  # matched with fullmatch
# Free-form labels recorded in a report (the runner name): never a path, never whitespace.
LABEL_RE = re.compile(r"[A-Za-z0-9._:+-]{1,64}")  # matched with fullmatch

# Regression rules (benchmarks/README.md).
BASELINE_RECORDS = 7
MIN_BASELINE_RECORDS = 3
NOISE_CV = 0.10
NIGHTLY_TRIGGER = "schedule"
LOAD_THRESHOLD = 0.30
RSS_THRESHOLD = 0.10
SPEED_THRESHOLD = 0.15

# Absolute paths (POSIX with at least two components, Windows drive paths) never belong in a report. Best effort for
# paths with spaces: a directory component may hold up to four space-separated words ("/Build Cache/bin",
# "C:\Program Files\Java"); the last component stops at the first space, so the prose after a path survives.
# A path starts only at a "/" not preceded by a word character, ".", ":", "/", "~", ">" or "-" (URLs, "tok/s").
_POSIX_DIR = r"[\w.@+-]+(?: [\w.@+-]+){0,3}/"
_WINDOWS_DIR = r"[^\s'\"\\]+(?: [^\s'\"\\]+){0,3}\\"
ABSOLUTE_PATH_RE = re.compile(
    rf"(?<![\w.:/~>-])/(?:{_POSIX_DIR})+[\w.@+-]*|\b[A-Za-z]:\\(?:{_WINDOWS_DIR})*[^\s'\"\\]*"
)


class BenchmarkError(Exception):
    """A failure the driver reports as one message (exit 1)."""


class NotComparableError(BenchmarkError):
    """Two reports that must not be compared (different or missing host fingerprints): `compare` exits 2."""


def log(message: str) -> None:
    print(f"benchmark: {message}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------------------------


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BenchmarkError(f"cannot read {path.name}: {e}") from e
    if not isinstance(data, dict):
        raise BenchmarkError(f"{path.name}: not a JSON object")
    return data


def model_file_name(entry: dict[str, Any]) -> str:
    return str(entry["url"]).rsplit("/", 1)[-1]


def validate_manifest(data: dict[str, Any]) -> list[str]:
    """Every problem of a parsed models.json (empty when it is valid)."""
    errors: list[str] = []
    if data.get("schemaVersion") != 1:
        errors.append("schemaVersion must be 1")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        return [*errors, "models must be a non-empty list"]
    seen: set[str] = set()
    for i, entry in enumerate(models):
        if not isinstance(entry, dict):
            errors.append(f"models[{i}] is not an object")
            continue
        entry_id = entry.get("id")
        name = entry_id if isinstance(entry_id, str) and entry_id else f"models[{i}]"
        if not isinstance(entry_id, str) or not ID_RE.fullmatch(entry_id):
            errors.append(f"{name}: id must be a string of lower-case letters, digits and dashes")
        elif name in seen or name == NOOP:
            errors.append(f"{name}: duplicate or reserved id")
        seen.add(name)
        if entry.get("engine") not in (*ENGINES, PROJECTOR_KIND):
            errors.append(f"{name}: engine must be one of {', '.join((*ENGINES, PROJECTOR_KIND))}")
        if not URL_RE.match(str(entry.get("url", ""))):
            errors.append(
                f"{name}: url must be https://huggingface.co/<owner>/<repo>/resolve/<40-hex commit>/<file> "
                "(pinned to a commit, never a branch)"
            )
        if not SHA256_RE.match(str(entry.get("sha256", ""))):
            errors.append(f"{name}: sha256 must be 64 lower-case hex digits")
        size = entry.get("sizeBytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            errors.append(f"{name}: sizeBytes must be a positive integer")
        if entry.get("license") not in LICENSE_ALLOWLIST:
            errors.append(
                f"{name}: license {entry.get('license')!r} is not one of {', '.join(sorted(LICENSE_ALLOWLIST))}"
            )
        if not str(entry.get("licenseUrl", "")).startswith("https://"):
            errors.append(f"{name}: licenseUrl must be an https URL")
        if entry.get("set") not in SETS:
            errors.append(f"{name}: set must be one of {', '.join(SETS)}")
        if "draft" in entry:
            errors.extend(draft_errors(name, entry, models))
        if entry.get("engine") == "speech" or "projector" in entry:
            errors.extend(projector_errors(name, entry, models))
        if "embeddings" in entry and (entry["embeddings"] is not True or entry.get("engine") != "llama"):
            errors.append(f"{name}: embeddings must be true, and only on llama entries")
        if "parallel" in entry and (entry["parallel"] is not True or entry.get("engine") != "llama"):
            errors.append(f"{name}: parallel must be true, and only on llama entries")
        if "shared" in entry and (entry["shared"] is not True or entry.get("engine") != "llama"):
            errors.append(f"{name}: shared must be true, and only on llama entries")
        if "stepCache" in entry and (entry["stepCache"] is not True or entry.get("engine") != "diffusion"):
            errors.append(f"{name}: stepCache must be true, and only on diffusion entries")
    audio = data.get("audio")
    if not isinstance(audio, dict):
        errors.append("audio must be an object")
    else:
        path = str(audio.get("path", ""))
        if not path or path.startswith("/") or ".." in Path(path).parts:
            errors.append("audio.path must be a repository-relative path")
        if not SHA256_RE.match(str(audio.get("sha256", ""))):
            errors.append("audio.sha256 must be 64 lower-case hex digits")
        duration = audio.get("durationSeconds")
        if not isinstance(duration, (int, float)) or duration <= 0:
            errors.append("audio.durationSeconds must be positive")
    return errors


def draft_errors(name: str, entry: dict[str, Any], models: Sequence[Any]) -> list[str]:
    """The problems of `entry`'s `draft`: another llama entry, in the `ci` set or the entry's own (so every run that
    selects the speculative scenario by `--set` also fetches its draft)."""
    draft = entry.get("draft")
    if entry.get("engine") != "llama":
        return [f"{name}: draft is only for llama entries"]
    target = next((m for m in models if isinstance(m, dict) and m.get("id") == draft), None)
    if not isinstance(draft, str) or draft == entry.get("id") or target is None:
        return [f"{name}: draft must be the id of another entry"]
    errors: list[str] = []
    if target.get("engine") != "llama":
        errors.append(f"{name}: draft {draft} must be a llama entry")
    if target.get("set") not in ("ci", entry.get("set")):
        errors.append(f"{name}: draft {draft} must be in the ci set or in {entry.get('set')!r} like the entry")
    if "draft" in target:
        errors.append(f"{name}: draft {draft} must not have a draft itself")
    return errors


def projector_errors(name: str, entry: dict[str, Any], models: Sequence[Any]) -> list[str]:
    """The problems of a speech entry's `projector`: a speech-projector entry of the same set."""
    if entry.get("engine") != "speech":
        return [f"{name}: projector is only for speech entries"]
    projector = entry.get("projector")
    target = next((m for m in models if isinstance(m, dict) and m.get("id") == projector), None)
    if not isinstance(projector, str) or target is None or target.get("engine") != PROJECTOR_KIND:
        return [f"{name}: projector must be the id of a {PROJECTOR_KIND} entry"]
    if target.get("set") != entry.get("set"):
        return [f"{name}: projector {projector} must be in {entry.get('set')!r} like the entry"]
    return []


def model_scenarios(model: dict[str, Any]) -> list[tuple[str, str | None]]:
    """The (scenario id, workload) pairs of `model`: one per workload for whisper and transcribe; its id for llama,
    plus `<id>-speculative` when it has a draft, `<id>-embeddings` when it sets `embeddings`, `<id>-parallel` when it
    sets `parallel` and `<id>-shared` when it sets `shared`; its id for diffusion, plus `<id>-step-cache` when it
    sets `stepCache`; none for a speech projector; its id otherwise."""
    if model["engine"] == PROJECTOR_KIND:
        return []
    if model["engine"] in AUDIO_ENGINES:
        workloads = WHISPER_WORKLOADS if model["engine"] == "whisper" else TRANSCRIBE_WORKLOADS
        return [(f"{model['id']}{suffix}", workload) for suffix, workload in workloads.items()]
    scenarios: list[tuple[str, str | None]] = [(str(model["id"]), None)]
    if model["engine"] == "llama" and model.get("draft"):
        scenarios.append((f"{model['id']}{SPECULATIVE_SUFFIX}", SPECULATIVE_WORKLOAD))
    if model["engine"] == "llama" and model.get("embeddings"):
        scenarios.append((f"{model['id']}{EMBEDDINGS_SUFFIX}", EMBEDDINGS_WORKLOAD))
    if model["engine"] == "llama" and model.get("parallel"):
        scenarios.append((f"{model['id']}{PARALLEL_SUFFIX}", PARALLEL_WORKLOAD))
    if model["engine"] == "llama" and model.get("shared"):
        scenarios.append((f"{model['id']}{SHARED_SUFFIX}", SHARED_WORKLOAD))
    if model["engine"] == "diffusion" and model.get("stepCache"):
        scenarios.append((f"{model['id']}{STEP_CACHE_SUFFIX}", STEP_CACHE_WORKLOAD))
    return scenarios


def draft_id(model: dict[str, Any], workload: str | None) -> str | None:
    """The manifest id of the draft model a run of `model` with `workload` needs (None: no draft)."""
    return str(model["draft"]) if workload == SPECULATIVE_WORKLOAD else None


def projector_id(model: dict[str, Any]) -> str | None:
    """The manifest id of the projector a run of `model` needs (None: not a speech model)."""
    return str(model["projector"]) if model["engine"] == "speech" else None


def select_models(manifest: dict[str, Any], set_name: str, scenarios: Sequence[str] | None) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = list(manifest["models"])
    if scenarios:
        by_scenario = {sid: m for m in models for sid, _ in model_scenarios(m)}
        wanted = [s for s in scenarios if s != NOOP]
        unknown = [s for s in wanted if s not in by_scenario]
        if unknown:
            raise BenchmarkError(f"unknown scenario(s) {', '.join(unknown)}; known: {NOOP}, {', '.join(by_scenario)}")
        selected: list[dict[str, Any]] = []
        for s in wanted:
            if by_scenario[s] not in selected:
                selected.append(by_scenario[s])
    elif set_name == "ci":
        selected = [m for m in models if m["set"] == "ci"]
    else:
        selected = models
    # The draft models of the speculative scenarios and the projectors of the speech scenarios that will run: fetched
    # and copied with the others, never run on their own unless selected (plan_scenarios filters by the wanted ids).
    by_id = {m["id"]: m for m in models}
    for _, model, workload in plan_scenarios(selected, scenarios or None):
        for companion in (draft_id(model, workload), projector_id(model)):
            if companion is not None and by_id[companion] not in selected:
                selected = [*selected, by_id[companion]]
    return selected


def plan_scenarios(
    models: Sequence[dict[str, Any]], scenarios: Sequence[str] | None
) -> list[tuple[str, dict[str, Any], str | None]]:
    """The (scenario id, model, workload) runs of `models`: those named in `scenarios`, or all of them."""
    wanted = set(scenarios) if scenarios else None
    return [
        (sid, m, workload) for m in models for sid, workload in model_scenarios(m) if wanted is None or sid in wanted
    ]


def split_list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def parse_backends(value: str) -> list[str]:
    names = split_list(value) or ["cpu"]
    unknown = [n for n in names if n not in BACKENDS]
    if unknown:
        raise BenchmarkError(f"unknown backend(s) {', '.join(unknown)}; known: {', '.join(BACKENDS)}")
    return names


# --------------------------------------------------------------------------------------------------------------
# Model download (cache: <cache>/<sha256>/<file>)
# --------------------------------------------------------------------------------------------------------------


def default_cache() -> Path:
    env = os.environ.get("KGGML_BENCH_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "kggml" / "bench-models"


def model_path(cache: Path, entry: dict[str, Any]) -> Path:
    return cache / str(entry["sha256"]) / model_file_name(entry)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_model(entry: dict[str, Any], cache: Path, attempts: int = 3) -> Path:
    """The verified cached file of a manifest entry, downloaded first when missing (never a partial file).

    A cached file of the right size is hashed too (a few seconds per GB), so a damaged or replaced cache entry is never
    benchmarked under the manifest's id."""
    dest = model_path(cache, entry)
    size = int(entry["sizeBytes"])
    if dest.is_file() and dest.stat().st_size == size:
        if sha256_file(dest) == entry["sha256"]:
            return dest
        log(f"{entry['id']}: cached file does not match its SHA-256, downloading again")
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(1, attempts + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
        tmp = Path(tmp_name)
        try:
            digest = hashlib.sha256()
            written = 0
            next_report = 0.0
            log(f"{entry['id']}: downloading {model_file_name(entry)} ({size / 1e6:.0f} MB, attempt {attempt})")
            request = urllib.request.Request(str(entry["url"]), headers={"User-Agent": "kggml-benchmark"})
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310  # https URL from the validated manifest
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    if written >= next_report * size:
                        log(f"{entry['id']}: {100 * written // size}%")
                        next_report += 0.25
            if written != size or digest.hexdigest() != entry["sha256"]:
                raise BenchmarkError(
                    f"{entry['id']}: downloaded {written} bytes with SHA-256 {digest.hexdigest()}, expected {size} "
                    f"bytes with {entry['sha256']}"
                )
            os.replace(tmp, dest)
            return dest
        except (OSError, urllib.error.URLError, BenchmarkError) as e:
            last_error = str(e)
            log(f"{entry['id']}: download failed: {e}")
            if attempt < attempts:
                time.sleep(min(30, 5 * attempt))
        finally:
            tmp.unlink(missing_ok=True)
    raise BenchmarkError(f"{entry['id']}: download failed after {attempts} attempts: {last_error}")


def verified_inputs(models: Sequence[dict[str, Any]], cache: Path) -> dict[str, Path]:
    """Manifest id -> cached model file, each SHA-256 verified (downloaded again when it does not match)."""
    return {m["id"]: fetch_model(m, cache) for m in models}


def audio_path(manifest: dict[str, Any]) -> Path:
    audio = manifest["audio"]
    path = REPO_ROOT / str(audio["path"])
    if not path.is_file():
        raise BenchmarkError(
            f"{audio['path']} is missing: initialize the whisper.cpp submodule "
            "(git submodule update --init kggml-whisper/native/third_party/whisper.cpp)"
        )
    if sha256_file(path) != audio["sha256"]:
        raise BenchmarkError(f"{audio['path']} does not match the SHA-256 in benchmarks/models.json")
    return path


# --------------------------------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------------------------------


def parse_peak_rss_mb(text: str, system: str) -> float | None:
    """Peak RSS in MiB from /usr/bin/time output: GNU `-v` (KiB, Linux) or BSD `-l` (bytes, macOS)."""
    if system == "Linux":
        matches = re.findall(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        return round(int(matches[-1]) / 1024, 1) if matches else None
    if system == "Darwin":
        matches = re.findall(r"^\s*(\d+)\s+maximum resident set size\s*$", text, re.MULTILINE)
        return round(int(matches[-1]) / (1024 * 1024), 1) if matches else None
    return None


def time_command(system: str) -> list[str]:
    if system == "Linux":
        if not os.access("/usr/bin/time", os.X_OK):
            raise BenchmarkError(
                "GNU time is missing (/usr/bin/time): install it with scripts/ci/setup/linux.sh --bench"
            )
        return ["/usr/bin/time", "-v"]
    if system == "Darwin":
        return ["/usr/bin/time", "-l"]
    log("peak RSS is not measured on this OS (no /usr/bin/time)")
    return []


def metric_stats(samples: Sequence[float]) -> dict[str, Any]:
    """median, min, max and coefficient of variation (population standard deviation / mean) of the samples."""
    values = [float(s) for s in samples]
    if not values:
        return {"median": None, "min": None, "max": None, "cv": None, "samples": []}
    mean = statistics.fmean(values)
    cv = statistics.pstdev(values) / mean if mean else 0.0
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "cv": round(cv, 4),
        "samples": values,
    }


def normalize_metrics(metrics: Any) -> dict[str, Any]:
    """The child's metrics with median/min/max/cv recomputed from the samples (one definition everywhere)."""
    out: dict[str, Any] = {}
    if not isinstance(metrics, dict):
        return out
    for name, metric in metrics.items():
        samples = metric.get("samples") if isinstance(metric, dict) else None
        if isinstance(samples, list) and samples and all(isinstance(s, (int, float)) for s in samples):
            out[str(name)] = metric_stats(samples)
        elif isinstance(metric, dict):
            out[str(name)] = metric
    return out


# --------------------------------------------------------------------------------------------------------------
# Host, runtime and report assembly
# --------------------------------------------------------------------------------------------------------------


def run_text(cmd: Sequence[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def normalize_arch(machine: str) -> str:
    machine = machine.lower()
    return {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64", "arm64-v8a": "aarch64"}.get(machine, machine)


def round_memory_mb(memory_mb: float) -> int:
    """Total memory rounded to whole GiB: VMs of one runner size differ by a few MB of kernel reservations."""
    return int(round(memory_mb / 1024) * 1024)


def fingerprint(host: dict[str, Any]) -> str:
    """SHA-256 of os, arch, cpuModel, logicalCores and memoryMb, truncated to 12 hex digits."""
    key = "\n".join(str(host.get(k, "")) for k in ("os", "arch", "cpuModel", "logicalCores", "memoryMb"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def check_label(value: str, what: str) -> str:
    """`value` when it is a safe report label (letters, digits, `._:+-`, at most 64), else a BenchmarkError."""
    if not isinstance(value, str) or not LABEL_RE.fullmatch(value):
        raise BenchmarkError(f"{what} {value!r} must be 1-64 letters, digits or . _ : + - (a label, never a path)")
    return value


def safe_label(value: str) -> str:
    """A device-reported name as a report label: every run of other characters becomes '-' (at most 64)."""
    label = re.sub(r"[^A-Za-z0-9._:+-]+", "-", value).strip("-")[:64]
    return label or "unknown"


def local_host(runner: str) -> dict[str, Any]:
    check_label(runner, "the runner name")
    system = platform.system()
    cpu_model = ""
    memory_mb = 0.0
    if system == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^(?:model name|Model|Hardware)\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
            cpu_model = m.group(1).strip() if m else ""
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            m = re.search(r"^MemTotal:\s*(\d+) kB", meminfo, re.MULTILINE)
            memory_mb = int(m.group(1)) / 1024 if m else 0.0
        except OSError:
            # /proc unreadable (a restricted container): the fingerprint keeps the empty CPU model / zero memory, so
            # such hosts still compare with each other.
            pass
    elif system == "Darwin":
        cpu_model = run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = run_text(["sysctl", "-n", "hw.memsize"])
        memory_mb = int(mem) / (1024 * 1024) if mem.isdigit() else 0.0
    else:
        cpu_model = platform.processor()
    host: dict[str, Any] = {
        "os": {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}.get(system, system.lower()),
        "arch": normalize_arch(platform.machine()),
        "cpuModel": " ".join(cpu_model.split()),
        "logicalCores": os.cpu_count() or 0,
        "memoryMb": round_memory_mb(memory_mb),
        "runner": runner,
    }
    host["fingerprint"] = fingerprint(host)
    return host


def submodule_commits(repo: Path = REPO_ROOT) -> dict[str, str | None]:
    commits: dict[str, str | None] = {}
    for key, path in SUBMODULES.items():
        out = run_text(["git", "-C", str(repo), "ls-tree", "HEAD", path])
        parts = out.split()
        commits[key] = parts[2] if len(parts) >= 3 and parts[1] == "commit" else None
    return commits


def kggml_version(repo: Path = REPO_ROOT) -> str:
    return read_property(repo, "VERSION_NAME") or "unknown"


def read_property(repo: Path, key: str) -> str | None:
    try:
        text = (repo / "gradle.properties").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(rf"^{re.escape(key)}=(\S+)", text, re.MULTILINE)
    return m.group(1) if m else None


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scrub(text: str, replacements: Sequence[tuple[str, str]] = ()) -> str:
    """Text without absolute paths: known prefixes become placeholders, any other absolute path `<path>`."""
    for old, new in replacements:
        if old:
            text = text.replace(old, new)
    return ABSOLUTE_PATH_RE.sub("<path>", text)


def scrub_tree(value: Any, replacements: Sequence[tuple[str, str]] = ()) -> Any:
    if isinstance(value, str):
        return scrub(value, replacements)
    if isinstance(value, list):
        return [scrub_tree(v, replacements) for v in value]
    if isinstance(value, dict):
        return {k: scrub_tree(v, replacements) for k, v in value.items()}
    return value


def find_absolute_paths(value: Any) -> list[str]:
    """Every absolute path in the string values of a report (must be empty)."""
    if isinstance(value, str):
        return ABSOLUTE_PATH_RE.findall(value)
    if isinstance(value, list):
        return [p for v in value for p in find_absolute_paths(v)]
    if isinstance(value, dict):
        return [p for v in value.values() for p in find_absolute_paths(v)]
    return []


def path_replacements(cache: Path) -> list[tuple[str, str]]:
    pairs = [(str(cache), "<cache>"), (str(REPO_ROOT), "<repo>"), (str(Path.home()), "~")]
    return sorted(pairs, key=lambda p: -len(p[0]))


def scenario_entry(
    scenario_id: str,
    model_id: str | None,
    requested: str,
    child: dict[str, Any] | None,
    peak_raw: float | None,
    noop_raw: float | None,
    error: str | None = None,
    force_failed: bool = False,
) -> dict[str, Any]:
    """One scenarios[] entry from the child's report (None when it wrote none) plus the driver's peak RSS.

    `force_failed` marks it failed whatever the report says (the child did not exit cleanly)."""
    scenario = child.get("scenario") if isinstance(child, dict) else None
    if not isinstance(scenario, dict):
        scenario = {
            "status": "failed",
            "backend": {"requested": requested, "active": None, "threads": None, "flashAttention": None},
            "metrics": {},
            "details": {},
        }
    entry: dict[str, Any] = {
        "id": scenario_id,
        "model": model_id,
        "status": scenario.get("status") if scenario.get("status") in ("ok", "invalid", "failed") else "failed",
        "backend": scenario.get("backend") if isinstance(scenario.get("backend"), dict) else {"requested": requested},
        "metrics": normalize_metrics(scenario.get("metrics")),
        "details": dict(scenario.get("details") or {}),
    }
    entry["backend"].setdefault("requested", requested)
    if force_failed:
        entry["status"] = "failed"
    if peak_raw is None:
        raw = entry["details"].get("peakRssRawMb")
        peak_raw = float(raw) if isinstance(raw, (int, float)) else None
    entry["details"]["peakRssRawMb"] = peak_raw
    if scenario_id == NOOP:
        if peak_raw is not None:
            entry["metrics"]["peakRssMb"] = metric_stats([peak_raw])
    else:
        entry["details"]["noopPeakRssRawMb"] = noop_raw
        if peak_raw is not None and noop_raw is not None and entry["status"] != "failed":
            entry["metrics"]["peakRssMb"] = metric_stats([round(peak_raw - noop_raw, 1)])
    message = error or scenario.get("error")
    if message:
        entry["error"] = str(message)
    return entry


def build_report(
    host: dict[str, Any], runtime: dict[str, Any], scenarios: list[dict[str, Any]], trigger: str, commit: str
) -> dict[str, Any]:
    return {
        "schemaVersion": SCHEMA_VERSION,
        "kggmlVersion": kggml_version(),
        "commit": commit,
        "timestamp": utc_now(),
        "trigger": trigger,
        "host": host,
        "runtime": runtime,
        "scenarios": scenarios,
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_child(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def print_table(report: dict[str, Any]) -> None:
    print(f"{'scenario':<28} {'backend':<11} {'status':<8} {'metric':<40} {'median':>12} {'cv':>7}")
    for s in report["scenarios"]:
        metrics = s.get("metrics") or {}
        backend = (s.get("backend") or {}).get("requested", "")
        if not metrics:
            print(f"{s['id']:<28} {backend:<11} {s['status']:<8} {s.get('error', '')}")
        for name, m in sorted(metrics.items()):
            median = m.get("median")
            cv = m.get("cv")
            print(
                f"{s['id']:<28} {backend:<11} {s['status']:<8} {name:<40} "
                f"{'' if median is None else f'{median:.2f}':>12} {'' if cv is None else f'{cv:.3f}':>7}"
            )


# --------------------------------------------------------------------------------------------------------------
# run (JVM on the host)
# --------------------------------------------------------------------------------------------------------------


def gradle(*args: str) -> None:
    cmd = ["bash", str(REPO_ROOT / "scripts" / "ci" / "gradle-strict.sh"), *args, "--console=plain"]
    log(" ".join(cmd[1:]))
    if subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode != 0:
        raise BenchmarkError(f"Gradle failed: {' '.join(args)}")


def native_dirs(engines: Iterable[str], system: str) -> dict[str, Path]:
    """-D property -> host native library directory, failing with the build commands when one is missing."""
    sub = "bin" if system == "Windows" else "lib"
    wanted = ["runtime", *[e for e in ENGINES if e in set(engines)]]
    found: dict[str, Path] = {}
    missing: list[str] = []
    for name in wanted:
        build_dir, prop, jni, _module = NATIVE_BUILDS[name]
        path = REPO_ROOT / "build" / build_dir / sub
        if path.is_dir() and any(jni in p.name for p in path.iterdir()):
            found[prop] = path
        else:
            missing.append(f"build/{build_dir}/{sub}")
    if missing:
        modules = dict.fromkeys(NATIVE_BUILDS[n][3] for n in ("runtime", *ENGINES))
        commands = "\n".join(f"  ./{module}/native/scripts/build-host.sh --no-tests" for module in modules)
        raise BenchmarkError(
            f"the host native libraries are missing ({', '.join(missing)}). Build them (Release presets "
            f"linux-x64 / linux-arm64 / macos-arm64 / windows-x64) with:\n{commands}"
        )
    return found


def java_binary() -> str:
    home = os.environ.get("JAVA_HOME")
    if home:
        for name in ("java", "java.exe"):
            candidate = Path(home) / "bin" / name
            if candidate.is_file():
                return str(candidate)
    found = shutil.which("java")
    if not found:
        raise BenchmarkError("java not found (set JAVA_HOME or put java on PATH)")
    return found


def child_args(
    scenario_id: str,
    engine: str,
    backend: str,
    out: Path,
    model: Path | None,
    audio: Path | None,
    repetitions: int,
    workload: str | None = None,
    draft: Path | None = None,
    projector: Path | None = None,
) -> list[str]:
    args = ["--scenario", scenario_id, "--engine", engine]
    if model is not None:
        args += ["--model", str(model)]
    if audio is not None:
        args += ["--audio", str(audio)]
    if workload is not None:
        args += ["--workload", workload]
    if draft is not None:
        args += ["--draft", str(draft)]
    if projector is not None:
        args += ["--projector", str(projector)]
    args += [
        "--backend",
        backend,
        "--threads",
        "0",
        "--repetitions",
        str(repetitions),
        "--warmup",
        str(DEFAULT_WARMUP),
        "--load-repetitions",
        str(DEFAULT_LOAD_REPETITIONS),
        "--out",
        str(out),
    ]
    return args


def run_jvm_child(
    java: str,
    natives: dict[str, Path],
    args: list[str],
    timer: list[str],
    env: dict[str, str],
    system: str,
) -> tuple[int, float | None, str]:
    """(exit code, peak RSS MiB of the whole process or None, the tail of stderr)."""
    cmd = [
        *timer,
        java,
        *JVM_OPTIONS,
        *[f"-D{prop}={path}" for prop, path in sorted(natives.items())],
        "-cp",
        str(DIST_LIB / "*"),
        MAIN_CLASS,
        *args,
    ]
    rc, stderr = run_in_session(cmd, REPO_ROOT, env, CHILD_TIMEOUT_SECONDS)
    if rc is None:
        return 124, None, f"timed out after {CHILD_TIMEOUT_SECONDS // 60} min\n{stderr[-2000:]}"
    sys.stderr.write(stderr)
    return rc, parse_peak_rss_mb(stderr, system), stderr[-2000:]


def run_in_session(cmd: Sequence[str], cwd: Path, env: dict[str, str], timeout: float) -> tuple[int | None, str]:
    """(exit code or None on a timeout, stderr) of `cmd`, started in its own session on POSIX.

    `/usr/bin/time` is the direct child and `java` its child: on a timeout the whole process group is killed and
    waited for, so a timed-out JVM never keeps running next to the following scenario."""
    posix = os.name == "posix"
    # errors="replace": llama.cpp's log cuts long metadata values in the middle of a character.
    proc = subprocess.Popen(
        list(cmd), cwd=cwd, env=env, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=posix
    )
    try:
        _, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stderr or ""
    except subprocess.TimeoutExpired:
        kill_group(proc, posix)
        try:
            _, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            stderr = ""
        return None, stderr or ""


def kill_group(proc: subprocess.Popen[str], posix: bool) -> None:
    """SIGKILL to the process group of `proc` (its session), then wait until no member is left (at most 10 s)."""
    if not posix:
        proc.kill()
        proc.wait()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and group_alive(proc.pid):
        time.sleep(0.05)


def group_alive(pgid: int) -> bool:
    """Whether a process of group `pgid` still runs. On Linux a zombie (exited, its memory freed, only waiting for a
    reaper that a container's init may never be) does not count; elsewhere any member that kill(0) still finds does."""
    proc_dir = Path("/proc")
    if not (proc_dir / "self" / "stat").is_file():
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        return True
    for stat in proc_dir.glob("[0-9]*/stat"):
        try:
            fields = stat.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[-1].split()
        except OSError:
            continue  # exited while scanning
        # fields[0] is the state, fields[2] the process group (proc(5)).
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            return True
    return False


def cmd_fetch_models(args: argparse.Namespace) -> int:
    manifest = load_manifest()
    errors = validate_manifest(manifest)
    if errors:
        raise BenchmarkError("benchmarks/models.json is invalid:\n  " + "\n  ".join(errors))
    cache = Path(args.cache) if args.cache else default_cache()
    for entry in select_models(manifest, args.set, split_list(args.scenarios)):
        path = fetch_model(entry, cache)
        log(f"{entry['id']}: OK ({model_file_name(entry)}, {entry['sizeBytes']} bytes, SHA-256 verified)")
        del path
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    system = platform.system()
    manifest = load_manifest()
    errors = validate_manifest(manifest)
    if errors:
        raise BenchmarkError("benchmarks/models.json is invalid:\n  " + "\n  ".join(errors))
    models = select_models(manifest, args.set, split_list(args.scenarios))
    backends = parse_backends(args.backends)
    cache = Path(args.cache) if args.cache else default_cache()
    out_dir = Path(args.out).resolve()
    natives = native_dirs({m["engine"] for m in models}, system)
    timer = time_command(system)
    java = java_binary()
    if not args.skip_build:
        gradle(DIST_TASK)
    if not DIST_LIB.is_dir() or not any(DIST_LIB.glob("*.jar")):
        raise BenchmarkError(f"{DIST_LIB.relative_to(REPO_ROOT)} has no jars: run {DIST_TASK}")
    check_label(args.runner, "the runner name")
    paths = verified_inputs(models, cache)
    audio = audio_path(manifest) if any(m["engine"] in AUDIO_ENGINES for m in models) else None

    env = dict(os.environ)
    if args.cpu_variant:
        env["KGGML_CPU_VARIANT"] = args.cpu_variant
    replacements = path_replacements(cache)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def run_one(
        scenario_id: str,
        engine: str,
        cli_backend: str,
        model: dict[str, Any] | None,
        noop_raw: float | None,
        workload: str | None = None,
    ):
        child_out = raw_dir / f"{scenario_id}-{cli_backend}.child.json"
        child_out.unlink(missing_ok=True)
        log(f"{scenario_id} on {BACKENDS[cli_backend]}")
        draft = draft_id(model, workload) if model else None
        projector = projector_id(model) if model else None
        rc, peak, tail = run_jvm_child(
            java,
            natives,
            child_args(
                scenario_id,
                engine,
                BACKENDS[cli_backend],
                child_out,
                paths[model["id"]] if model else None,
                audio if engine in AUDIO_ENGINES else None,
                args.repetitions,
                workload,
                paths[draft] if draft else None,
                paths[projector] if projector else None,
            ),
            timer,
            env,
            system,
        )
        child = read_child(child_out)
        entry = jvm_scenario_entry(
            scenario_id, model["id"] if model else None, BACKENDS[cli_backend], child, rc, tail, peak, noop_raw
        )
        if draft:
            entry["details"]["draftModel"] = draft
        return child, scrub_tree(entry, replacements)

    noop_child, noop_entry = run_one(NOOP, NOOP, "cpu", None, None)
    noop_raw = noop_entry["details"].get("peakRssRawMb")
    scenarios = [noop_entry]
    for scenario_id, model, workload in plan_scenarios(models, split_list(args.scenarios)):
        for cli_backend in backends:
            scenarios.append(run_one(scenario_id, model["engine"], cli_backend, model, noop_raw, workload)[1])

    runtime: dict[str, Any] = dict(submodule_commits())
    child_runtime = noop_child.get("runtime") if isinstance(noop_child, dict) else None
    runtime["cpuBackendVariant"] = child_runtime.get("cpuBackendVariant") if isinstance(child_runtime, dict) else None
    if args.cpu_variant:
        runtime["cpuBackendVariantRequested"] = args.cpu_variant
    host = local_host(args.runner)
    commit = run_text(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]) or "unknown"
    report = scrub_tree(build_report(host, runtime, scenarios, args.trigger, commit), replacements)
    write_outputs(out_dir, report, backends)
    print_table(report)
    failed = [f"{s['id']} ({s['backend'].get('requested')})" for s in scenarios if s["status"] == "failed"]
    if failed:
        log(f"failed: {', '.join(failed)}")
        return 1
    return 0


def jvm_scenario_entry(
    scenario_id: str,
    model_id: str | None,
    requested: str,
    child: dict[str, Any] | None,
    rc: int,
    tail: str,
    peak_raw: float | None,
    noop_raw: float | None,
) -> dict[str, Any]:
    """The scenarios[] entry of one JVM child: `failed` whenever it exited non-zero, even with a readable report (an
    interrupted child may have written an `ok` report before it died). A zero exit keeps the report's own status."""
    if child is None:
        error: str | None = f"the harness exited with {rc} and wrote no report: {tail}"
    elif rc != 0:
        error = f"the harness exited with {rc}: {tail}"
    else:
        error = None
    entry = scenario_entry(scenario_id, model_id, requested, child, peak_raw, noop_raw, error, force_failed=rc != 0)
    return entry


def android_scenario_entry(
    scenario_id: str,
    model_id: str | None,
    requested: str,
    child: dict[str, Any] | None,
    output: str,
    noop_raw: float | None,
) -> dict[str, Any]:
    """The scenarios[] entry of one `am instrument` run: `failed` unless its output says the test passed, even with a
    readable report (the process may have crashed after writing it; `am instrument` exits with 0 either way)."""
    passed = INSTRUMENTATION_OK_RE.search(output) is not None
    if child is None:
        error: str | None = f"the instrumentation wrote no report: {output[-2000:]}"
    elif not passed:
        error = f"the instrumentation did not pass: {output[-2000:]}"
    else:
        error = None
    return scenario_entry(scenario_id, model_id, requested, child, None, noop_raw, error, force_failed=not passed)


def write_outputs(out_dir: Path, report: dict[str, Any], backends: Sequence[str]) -> None:
    names = {v: k for k, v in BACKENDS.items()}
    for scenario in report["scenarios"]:
        cli = names.get(str(scenario["backend"].get("requested")), "cpu")
        write_json(out_dir / f"{scenario['id']}-{cli}.json", {**report, "scenarios": [scenario]})
    write_json(out_dir / "report.json", report)
    leaked = find_absolute_paths(report)
    if leaked:  # scrub_tree removed them; this only guards against a regression of that rule
        raise BenchmarkError(f"report contains absolute paths: {leaked[:3]}")
    log(f"wrote {len(report['scenarios'])} scenario(s) for {', '.join(backends)} to report.json")


# --------------------------------------------------------------------------------------------------------------
# android (device-test APK)
# --------------------------------------------------------------------------------------------------------------


class AdbTimeout(BenchmarkError):
    """An adb command that did not finish within its timeout (its output so far in `output`)."""

    def __init__(self, message: str, output: str) -> None:
        super().__init__(message)
        self.output = output


def adb_path() -> str:
    adb_bin = shutil.which("adb")
    if adb_bin is None:
        sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
        candidate = Path(sdk) / "platform-tools" / "adb" if sdk else None
        if candidate is None or not candidate.is_file():
            raise BenchmarkError("adb not found (put platform-tools on PATH or set ANDROID_HOME)")
        adb_bin = str(candidate)
    return adb_bin


def adb(serial: str, *args: str, check: bool = True, timeout: float | None = None) -> str:
    adb_bin = adb_path()
    try:
        proc = subprocess.run(
            [adb_bin, "-s", serial, *args], capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        raise AdbTimeout(f"adb {' '.join(args[:3])} timed out after {timeout:.0f} s", out) from e
    if check and proc.returncode != 0:
        raise BenchmarkError(f"adb {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def device_name(sha256: str, local: Path) -> str:
    """The input's file name on the device: digest-qualified, so a new pin never reuses an old copy of the same name."""
    return f"{sha256[:12]}-{local.name}"


def parse_sha256sum(output: str) -> str | None:
    """The digest of `sha256sum <file>` output, None when the tool is missing or failed."""
    first = output.strip().split(maxsplit=1)
    return first[0] if first and SHA256_RE.match(first[0]) else None


def device_input_ok(serial: str, target: str, size: int, sha256: str) -> bool | None:
    """True when the app-private copy has the size and SHA-256, False when it differs, None when it cannot be hashed."""
    found = adb(serial, "shell", "run-as", ANDROID_PACKAGE, "stat", "-c", "%s", target, check=False).strip()
    if found != str(size):
        return False
    digest = parse_sha256sum(adb(serial, "shell", "run-as", ANDROID_PACKAGE, "sha256sum", target, check=False))
    return None if digest is None else digest == sha256


def push_input(serial: str, local: Path, sha256: str) -> str:
    """Copies a verified host input into the APK's files/kggml-bench/ (unless a verified copy is there); its name."""
    name = device_name(sha256, local)
    target = f"{ANDROID_FILES_DIR}/{name}"
    size = local.stat().st_size
    if device_input_ok(serial, target, size, sha256):
        return name
    log(f"copying {local.name} to the device as {name}")
    staged = f"{ANDROID_STAGING}/{name}"
    adb(serial, "push", str(local), staged)
    adb(serial, "shell", "chmod", "644", staged)
    adb(serial, "shell", "run-as", ANDROID_PACKAGE, "cp", staged, target)
    adb(serial, "shell", "rm", "-f", staged, check=False)
    verified = device_input_ok(serial, target, size, sha256)
    if verified is None:
        # No sha256sum on the device: stream the copy back and hash it here, so an unverified input never runs.
        log(f"{name}: sha256sum is not available on the device, hashing the copy on the host")
        verified = device_stream_sha256(serial, target) == sha256
    if not verified:
        raise BenchmarkError(f"the device copy of {local.name} does not match its size / SHA-256")
    return name


def device_stream_sha256(serial: str, target: str) -> str | None:
    """SHA-256 of a file in the APK's files directory, read back with `adb exec-out run-as … cat` (None: unreadable)."""
    proc = subprocess.Popen(
        [adb_path(), "-s", serial, "exec-out", "run-as", ANDROID_PACKAGE, "cat", target],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    digest = hashlib.sha256()
    stdout = proc.stdout
    if stdout is not None:
        while chunk := stdout.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() if proc.wait() == 0 and stdout is not None else None


def parse_instrumentation(output: str, package: str) -> str | None:
    """The runner class of `package` from `pm list instrumentation` output."""
    for line in output.splitlines():
        m = re.match(r"^instrumentation:([\w.]+)/([\w.$]+)\s", line.strip() + " ")
        if m and m.group(1) == package:
            return m.group(2)
    return None


def android_host(serial: str) -> dict[str, Any]:
    def prop(name: str) -> str:
        return adb(serial, "shell", "getprop", name, check=False).strip()

    meminfo = adb(serial, "shell", "cat", "/proc/meminfo", check=False)
    m = re.search(r"^MemTotal:\s*(\d+) kB", meminfo, re.MULTILINE)
    cores = adb(serial, "shell", "nproc", check=False).strip()
    model = prop("ro.product.model")
    host: dict[str, Any] = {
        "os": "android",
        "arch": normalize_arch(prop("ro.product.cpu.abi")),
        "cpuModel": prop("ro.soc.model") or prop("ro.board.platform") or prop("ro.hardware"),
        "logicalCores": int(cores) if cores.isdigit() else 0,
        "memoryMb": round_memory_mb(int(m.group(1)) / 1024 if m else 0),
        "runner": safe_label(f"android:{model}"),
    }
    host["fingerprint"] = fingerprint(host)
    return host


def cmd_android(args: argparse.Namespace) -> int:
    serial = args.serial
    manifest = load_manifest()
    errors = validate_manifest(manifest)
    if errors:
        raise BenchmarkError("benchmarks/models.json is invalid:\n  " + "\n  ".join(errors))
    models = select_models(manifest, args.set, split_list(args.scenarios))
    backends = parse_backends(args.backends)
    cache = Path(args.cache) if args.cache else default_cache()
    out_dir = Path(args.out).resolve()
    if not args.skip_build:
        gradle(ANDROID_TASK, "-Pkggml.bundleNative=true")
    apks = sorted(glob.glob(str(REPO_ROOT / ANDROID_APK_GLOB), recursive=True), key=os.path.getmtime)
    apks = [a for a in apks if "androidDeviceTest" in a or "AndroidTest" in a] or apks
    if not apks:
        raise BenchmarkError(f"no APK under {ANDROID_APK_GLOB}: run {ANDROID_TASK} -Pkggml.bundleNative=true")
    log(f"installing {Path(apks[-1]).name}")
    adb(serial, "install", "-r", "-t", apks[-1])
    runner = parse_instrumentation(adb(serial, "shell", "pm", "list", "instrumentation"), ANDROID_PACKAGE)
    if runner is None:
        raise BenchmarkError(f"no instrumentation of {ANDROID_PACKAGE} is installed")

    inputs = verified_inputs(models, cache)
    audio = audio_path(manifest) if any(m["engine"] in AUDIO_ENGINES for m in models) else None
    timeout = args.timeout_minutes * 60.0
    replacements = path_replacements(cache)
    try:
        adb(serial, "shell", "mkdir", "-p", ANDROID_STAGING)
        adb(serial, "shell", "run-as", ANDROID_PACKAGE, "mkdir", "-p", ANDROID_FILES_DIR)
        device_models = {m["id"]: push_input(serial, inputs[m["id"]], str(m["sha256"])) for m in models}
        device_audio = push_input(serial, audio, str(manifest["audio"]["sha256"])) if audio else None

        def run_one(
            scenario_id: str,
            engine: str,
            cli_backend: str,
            model: dict[str, Any] | None,
            noop_raw: float | None,
            workload: str | None = None,
        ):
            name = f"{scenario_id}-{cli_backend}.json"
            draft = draft_id(model, workload) if model else None
            projector = projector_id(model) if model else None
            # check=True: a report left by an earlier run must never be read as this run's result.
            adb(serial, "shell", "run-as", ANDROID_PACKAGE, "rm", "-f", f"{ANDROID_FILES_DIR}/{name}")
            extras = {
                "class": ANDROID_TEST_CLASS,
                "kggml.bench.scenario": scenario_id,
                "kggml.bench.engine": engine,
                "kggml.bench.model": device_models[model["id"]] if model else None,
                "kggml.bench.audio": device_audio if engine in AUDIO_ENGINES else None,
                "kggml.bench.workload": workload,
                "kggml.bench.draft": device_models[draft] if draft else None,
                "kggml.bench.projector": device_models[projector] if projector else None,
                "kggml.bench.backend": BACKENDS[cli_backend],
                "kggml.bench.threads": "0",
                "kggml.bench.repetitions": str(args.repetitions),
                "kggml.bench.warmup": str(DEFAULT_WARMUP),
                "kggml.bench.out": name,
            }
            cmd = ["am", "instrument", "-w"]
            for key, value in extras.items():
                if value is not None:
                    cmd += ["-e", key, value]
            cmd.append(f"{ANDROID_PACKAGE}/{runner}")
            log(f"{scenario_id} on {BACKENDS[cli_backend]}")
            try:
                output = adb(serial, "shell", " ".join(shlex.quote(c) for c in cmd), check=False, timeout=timeout)
            except AdbTimeout as e:
                print(e.output, file=sys.stderr)
                # Stops the instrumentation still running on the device before the next scenario measures.
                adb(serial, "shell", "am", "force-stop", ANDROID_PACKAGE, check=False)
                entry = scenario_entry(
                    scenario_id, model["id"] if model else None, BACKENDS[cli_backend], None, None, noop_raw
                )
                entry["error"] = f"the instrumentation timed out after {args.timeout_minutes} min: {e.output[-2000:]}"
                if draft:
                    entry["details"]["draftModel"] = draft
                return None, scrub_tree(entry, replacements)
            print(output, file=sys.stderr)
            raw = adb(serial, "exec-out", "run-as", ANDROID_PACKAGE, "cat", f"{ANDROID_FILES_DIR}/{name}", check=False)
            try:
                child = json.loads(raw)
            except ValueError:
                child = None
            if not isinstance(child, dict):
                child = None
            entry = android_scenario_entry(
                scenario_id, model["id"] if model else None, BACKENDS[cli_backend], child, output, noop_raw
            )
            if draft:
                entry["details"]["draftModel"] = draft
            return child, scrub_tree(entry, replacements)

        noop_child, noop_entry = run_one(NOOP, NOOP, "cpu", None, None)
        noop_raw = noop_entry["details"].get("peakRssRawMb")
        scenarios = [noop_entry]
        for scenario_id, model, workload in plan_scenarios(models, split_list(args.scenarios)):
            for cli_backend in backends:
                scenarios.append(run_one(scenario_id, model["engine"], cli_backend, model, noop_raw, workload)[1])
    finally:
        adb(serial, "shell", "rm", "-rf", ANDROID_STAGING, check=False)

    runtime: dict[str, Any] = dict(submodule_commits())
    child_runtime = noop_child.get("runtime") if isinstance(noop_child, dict) else None
    runtime["cpuBackendVariant"] = child_runtime.get("cpuBackendVariant") if isinstance(child_runtime, dict) else None
    commit = run_text(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]) or "unknown"
    report = scrub_tree(build_report(android_host(serial), runtime, scenarios, args.trigger, commit), replacements)
    write_outputs(out_dir, report, backends)
    print_table(report)
    return 1 if any(s["status"] == "failed" for s in scenarios) else 0


# --------------------------------------------------------------------------------------------------------------
# compare / summary
# --------------------------------------------------------------------------------------------------------------


def metric_direction(name: str) -> str | None:
    """'higher' or 'lower' is better; None for metrics that are not judged."""
    if name.endswith("PerSecond"):
        return "higher"
    if name.endswith("Ms") or name in ("realTimeFactor", "peakRssMb"):
        return "lower"
    return None


def metric_threshold(name: str) -> float:
    if name == "loadMs":
        return LOAD_THRESHOLD
    if name == "peakRssMb":
        return RSS_THRESHOLD
    return SPEED_THRESHOLD


def version_line(version: Any) -> str:
    m = re.match(r"^(\d+)\.(\d+)", str(version))
    return f"{m.group(1)}.{m.group(2)}" if m else str(version)


def load_records(path: Path) -> list[dict[str, Any]]:
    """The reports in a file or (recursively) a directory; files that are not schemaVersion 1 reports are skipped."""
    files = [path] if path.is_file() else sorted(path.rglob("*.json")) if path.is_dir() else []
    records: list[dict[str, Any]] = []
    for f in files:
        data = read_child(f)
        if data and data.get("schemaVersion") == SCHEMA_VERSION and isinstance(data.get("scenarios"), list):
            records.append(data)
    return records


def record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (str(record.get("timestamp", "")), str(record.get("commit", "")), fp_of(record))


def fp_of(record: dict[str, Any]) -> str:
    """The host fingerprint, or "" when it is missing, null or not a non-empty string (never comparable)."""
    host = record.get("host")
    fingerprint = host.get("fingerprint") if isinstance(host, dict) else None
    return fingerprint if isinstance(fingerprint, str) else ""


def history_before(history: Sequence[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    """Nightly records of the same fingerprint and major.minor line that are older than `record`, oldest first."""
    line = version_line(record.get("kggmlVersion"))
    stamp = str(record.get("timestamp", ""))
    selected = [
        r
        for r in history
        if fp_of(record)
        and fp_of(r) == fp_of(record)
        and version_line(r.get("kggmlVersion")) == line
        and r.get("trigger") == NIGHTLY_TRIGGER
        and str(r.get("timestamp", "")) < stamp
        and record_key(r) != record_key(record)
    ]
    return sorted(selected, key=lambda r: str(r.get("timestamp", "")))


def is_report_only(scenario: dict[str, Any]) -> bool:
    """A scenario `compare` lists but never judges: the speculative workload (by its id suffix, or the harness's
    `details.reportOnly`), whose speedup depends on the draft model more than on Kggml's code."""
    details = scenario.get("details")
    flagged = isinstance(details, dict) and details.get(REPORT_ONLY_DETAIL) is True
    return flagged or str(scenario.get("id", "")).endswith(SPECULATIVE_SUFFIX)


def scenario_metrics(record: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """(scenario id, requested backend, metric) -> metric, for the scenarios with status ok."""
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for s in record.get("scenarios") or []:
        if s.get("status") != "ok":
            continue
        backend = str((s.get("backend") or {}).get("requested", ""))
        for name, metric in (s.get("metrics") or {}).items():
            if isinstance(metric, dict) and isinstance(metric.get("median"), (int, float)):
                out[(str(s.get("id")), backend, str(name))] = metric
    return out


def active_backends(record: dict[str, Any]) -> dict[tuple[str, str], str]:
    """(scenario id, requested backend) -> the backend that actually ran (`AUTO` resolves per host and build)."""
    return {
        (str(s.get("id")), str((s.get("backend") or {}).get("requested", ""))): str(
            (s.get("backend") or {}).get("active")
        )
        for s in record.get("scenarios") or []
    }


def relative_change(name: str, baseline: float, current: float) -> float | None:
    """The change in the bad direction (positive = worse), relative to the baseline; None when it has no meaning.

    A non-positive baseline is never divided by: peakRssMb is the difference of two process peaks and can be zero or
    negative, and a relative change against it would flip or vanish."""
    direction = metric_direction(name)
    if direction is None or baseline <= 0:
        return None
    return (current - baseline) / baseline if direction == "lower" else (baseline - current) / baseline


def judge(
    current: dict[str, Any], baselines: Sequence[dict[str, Any]], min_records: int
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """One row per judged metric: baseline median, current median, change and verdict."""
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    base_metrics = [scenario_metrics(b) for b in baselines]
    base_active = [active_backends(b) for b in baselines]
    current_active = active_backends(current)
    current_status = {
        (str(s.get("id")), str((s.get("backend") or {}).get("requested", ""))): s.get("status")
        for s in current.get("scenarios") or []
    }
    report_only = {
        (str(s.get("id")), str((s.get("backend") or {}).get("requested", "")))
        for s in current.get("scenarios") or []
        if is_report_only(s)
    }
    for key, metric in sorted(scenario_metrics(current).items()):
        name = key[2]
        if (key[0], key[1]) in report_only:
            rows[key] = {
                "scenario": key[0],
                "backend": key[1],
                "metric": name,
                "current": float(metric["median"]),
                "cv": metric.get("cv"),
                "baseline": None,
                "change": None,
                "verdict": REPORT_ONLY_VERDICT,
            }
            continue
        if metric_direction(name) is None or (key[0] == NOOP and name != "peakRssMb"):
            continue
        active = current_active.get((key[0], key[1]))
        # Only baselines whose scenario ran on the same active backend: under AUTO two builds or hosts may resolve
        # different backends, and those are different measurements.
        values: list[float] = []
        other_active: set[str] = set()
        for m, actives in zip(base_metrics, base_active, strict=True):
            if key not in m:
                continue
            if actives.get((key[0], key[1])) == active:
                values.append(float(m[key]["median"]))
            else:
                other_active.add(str(actives.get((key[0], key[1]))))
        row: dict[str, Any] = {
            "scenario": key[0],
            "backend": key[1],
            "metric": name,
            "current": float(metric["median"]),
            "cv": metric.get("cv"),
            "baseline": statistics.median(values) if values else None,
            "change": None,
        }
        if not values and other_active:
            row["verdict"] = f"not compared (active {active} vs {', '.join(sorted(other_active))})"
        elif len(values) < min_records or row["baseline"] is None:
            row["verdict"] = "no baseline"
        else:
            change = relative_change(name, row["baseline"], row["current"])
            row["change"] = change
            if change is None:
                row["verdict"] = "not comparable (baseline <= 0)"
            elif isinstance(metric.get("cv"), (int, float)) and metric["cv"] > NOISE_CV:
                row["verdict"] = "noisy"
            elif change > metric_threshold(name):
                row["verdict"] = "regressed"
            elif change < -metric_threshold(name):
                row["verdict"] = "improved"
            else:
                row["verdict"] = "ok"
        rows[key] = row
    for (sid, backend), status in sorted(current_status.items()):
        if status != "ok":
            rows[(sid, backend, "")] = {
                "scenario": sid,
                "backend": backend,
                "metric": "",
                "current": None,
                "cv": None,
                "baseline": None,
                "change": None,
                "verdict": f"not compared ({status})",
            }
    return rows


def compare_records(current: dict[str, Any], baseline: Path) -> tuple[list[dict[str, Any]], bool, str]:
    """(rows, failed, what the baseline is). A file is an A/B baseline; a directory is the nightly history."""
    if baseline.is_file():
        records = load_records(baseline)
        if not records:
            raise BenchmarkError(f"{baseline.name} is not a benchmark report")
        base_fp, current_fp = fp_of(records[0]), fp_of(current)
        if not base_fp or not current_fp or base_fp != current_fp:
            raise NotComparableError(
                f"not compared: the baseline's host fingerprint ({base_fp or 'missing'}) differs from the current "
                f"report's ({current_fp or 'missing'}); an A/B comparison needs both reports from the same host"
            )
        rows = judge(current, records[:1], 1)
        failed = any(r["verdict"] == "regressed" for r in rows.values())
        return list(rows.values()), failed, f"A/B against {baseline.name}"
    history = load_records(baseline)
    before = history_before(history, current)
    rows = judge(current, before[-BASELINE_RECORDS:], MIN_BASELINE_RECORDS)
    previous_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    if before:
        previous = before[-1]
        previous_rows = judge(previous, history_before(history, previous)[-BASELINE_RECORDS:], MIN_BASELINE_RECORDS)
    failed = False
    for key, row in rows.items():
        if row["verdict"] == "regressed" and previous_rows.get(key, {}).get("verdict") == "regressed":
            row["verdict"] = "REGRESSION"
            failed = True
    what = f"median of the last {min(len(before), BASELINE_RECORDS)} nightly record(s) of fingerprint {fp_of(current)}"
    return list(rows.values()), failed, what


def fmt_value(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:.1f}" if abs(value) >= 100 else f"{value:.3g}" if abs(value) < 1 else f"{value:.2f}"


def fmt_change(change: Any, name: str = "") -> str:
    if not isinstance(change, (int, float)):
        return "—"
    # Shown as the signed change of the value itself, not of "badness".
    sign = -1 if metric_direction(name) == "higher" else 1
    return f"{sign * change * 100:+.1f} %"


def render_rows(rows: Sequence[dict[str, Any]], fmt: str, extra: dict[tuple[str, str, str], Any] | None = None) -> str:
    headers = ["Scenario", "Backend", "Metric", "Baseline", "Current", "CV", "Change", "Verdict"]
    if extra is not None:
        headers.insert(7, "vs last release")
    lines: list[list[str]] = []
    for r in rows:
        cells = [
            r["scenario"],
            r["backend"],
            r["metric"],
            fmt_value(r["baseline"]),
            fmt_value(r["current"]),
            fmt_value(r["cv"]),
            fmt_change(r["change"], r["metric"]),
            r["verdict"],
        ]
        if extra is not None:
            cells.insert(7, fmt_change(extra.get((r["scenario"], r["backend"], r["metric"])), r["metric"]))
        lines.append(cells)
    if fmt == "markdown":
        out = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
        out += ["| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |" for cells in lines]
        return "\n".join(out)
    widths = [max(len(h), *(len(c[i]) for c in lines)) if lines else len(h) for i, h in enumerate(headers)]
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    out += ["  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) for cells in lines]
    return "\n".join(out)


def load_current(path: Path) -> dict[str, Any]:
    records = load_records(path)
    if not path.is_file() or not records:
        raise BenchmarkError(f"{path.name} is not a benchmark report")
    return records[0]


def cmd_compare(args: argparse.Namespace) -> int:
    current = load_current(Path(args.current))
    try:
        rows, failed, what = compare_records(current, Path(args.baseline))
    except NotComparableError as e:
        log(str(e))
        return 2
    print(("**Baseline:** " if args.format == "markdown" else "baseline: ") + what)
    print(render_rows(rows, args.format))
    if failed:
        print(
            "\nREGRESSION: a metric regressed in the two most recent records"
            if not Path(args.baseline).is_file()
            else "\nregressed: a metric is worse than the baseline by more than its threshold"
        )
    return 1 if failed and not args.report_only else 0


def is_ancestor(repo: Path, commit: str, tag: str) -> bool:
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return False
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, tag], capture_output=True, check=False
    )
    return proc.returncode == 0


def release_record(
    history: Sequence[dict[str, Any]], current: dict[str, Any], repo: Path, tag: str
) -> dict[str, Any] | None:
    """The newest same-fingerprint record whose commit is an ancestor of the release tag."""
    if (
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}"],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    ):
        return None
    candidates = sorted(
        (r for r in history if fp_of(current) and fp_of(r) == fp_of(current) and record_key(r) != record_key(current)),
        key=lambda r: str(r.get("timestamp", "")),
        reverse=True,
    )
    for record in candidates:
        if is_ancestor(repo, str(record.get("commit", "")), tag):
            return record
    return None


def cmd_summary(args: argparse.Namespace) -> int:
    current = load_current(Path(args.current))
    history_path = Path(args.history)
    history = load_records(history_path) if history_path.exists() else []
    repo = Path(args.repo).resolve()
    tag = args.release_tag or f"v{read_property(repo, 'LATEST_RELEASE') or ''}"
    before = history_before(history, current)
    rows = judge(current, before[-BASELINE_RECORDS:], MIN_BASELINE_RECORDS)
    release = release_record(history, current, repo, tag)
    since: dict[tuple[str, str, str], Any] = {}
    if release is not None:
        for key, row in judge(current, [release], 1).items():
            since[key] = row["change"]
    host = current.get("host") or {}
    print(
        f"### Benchmarks: {host.get('runner', '?')} ({host.get('os')}/{host.get('arch')}, {host.get('cpuModel')}, "
        f"{host.get('logicalCores')} cores, {host.get('memoryMb')} MB; fingerprint `{host.get('fingerprint')}`)\n"
    )
    print(
        f"Commit `{str(current.get('commit', ''))[:12]}`, Kggml {current.get('kggmlVersion')}, "
        f"trigger `{current.get('trigger')}`. Baseline: median of {min(len(before), BASELINE_RECORDS)} nightly "
        f"record(s) (at least {MIN_BASELINE_RECORDS} needed). Last release {tag}: "
        + (f"record of `{str(release.get('commit', ''))[:12]}`." if release else "no record of this fingerprint.")
        + "\n"
    )
    print(render_rows(list(rows.values()), "markdown", since))
    print()
    return 0


def record_path(history: Path, report: dict[str, Any]) -> Path:
    """<history>/<fingerprint>/<yyyy-mm-dd>-<sha12>.json, the layout of the benchmark-data branch's results/."""
    fp = fp_of(report)
    commit = str(report.get("commit", ""))
    day = str(report.get("timestamp", ""))[:10]
    if not re.fullmatch(r"[0-9a-f]{12}", fp):
        raise BenchmarkError(f"report has no 12-hex host fingerprint ({fp!r})")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise BenchmarkError(f"report has no 40-hex commit ({commit!r})")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        raise BenchmarkError(f"report has no ISO timestamp ({day!r})")
    return history / fp / f"{day}-{commit[:12]}.json"


def cmd_record(args: argparse.Namespace) -> int:
    report = load_current(Path(args.report))
    leaked = find_absolute_paths(report)
    if leaked:
        raise BenchmarkError(f"report contains absolute paths: {leaked[:3]}")
    dest = record_path(Path(args.history), report)
    write_json(dest, report)
    print(dest.relative_to(Path(args.history)))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    errors = validate_manifest(load_manifest(Path(args.manifest)))
    for e in errors:
        print(f"benchmark: models.json: {e}", file=sys.stderr)
    if not errors:
        print("benchmark: models.json OK")
    return 1 if errors else 0


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--set", choices=SETS, default="ci", help="ci (default) or extended (every manifest entry)")
        p.add_argument(
            "--scenarios",
            help="comma-separated scenario ids: manifest ids, <id>-stream / <id>-stream-fit-audio of whisper "
            "models, <id>-stream of transcribe models, <id>-speculative of llama models with a draft, "
            "<id>-embeddings, <id>-parallel and <id>-shared of those with embeddings, parallel and shared "
            "(overrides --set; noop always runs)",
        )
        p.add_argument("--cache", help="model cache (default ~/.cache/kggml/bench-models or $KGGML_BENCH_CACHE)")

    def running(p: argparse.ArgumentParser, default_out: str) -> None:
        selection(p)
        p.add_argument("--backends", default="cpu", help=f"comma-separated: {', '.join(BACKENDS)} (default cpu)")
        p.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS, help="measured repetitions (5)")
        p.add_argument("--out", default=str(REPO_ROOT / default_out), help=f"output directory (default {default_out})")
        p.add_argument("--skip-build", action="store_true", help="use the already built harness")
        p.add_argument(
            "--trigger",
            default=os.environ.get("GITHUB_EVENT_NAME") or "local",
            help="recorded trigger (default $GITHUB_EVENT_NAME or local)",
        )

    p = sub.add_parser("fetch-models", help="download and verify the models")
    selection(p)
    p.set_defaults(func=cmd_fetch_models)

    p = sub.add_parser("run", help="run the JVM benchmarks on this host")
    running(p, "build/benchmarks")
    p.add_argument("--cpu-variant", help="KGGML_CPU_VARIANT for the harness (prefer this ggml CPU backend variant)")
    p.add_argument(
        "--runner",
        default=os.environ.get("KGGML_BENCH_RUNNER") or "local",
        help="recorded runner name (default $KGGML_BENCH_RUNNER or local)",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("android", help="run the benchmarks on a connected Android device or emulator")
    p.add_argument("--serial", required=True, help="adb serial of the device")
    p.add_argument(
        "--timeout-minutes",
        type=int,
        default=DEFAULT_ANDROID_TIMEOUT_MINUTES,
        help=f"one scenario's instrumentation limit, then it is stopped and fails ({DEFAULT_ANDROID_TIMEOUT_MINUTES})",
    )
    running(p, "build/benchmarks-android")
    p.set_defaults(func=cmd_android)

    p = sub.add_parser("compare", help="compare a report with a baseline report or the nightly history")
    p.add_argument("--baseline", required=True, help="a report (A/B) or a directory of nightly records")
    p.add_argument("--current", required=True, help="the report to judge")
    p.add_argument("--format", choices=("text", "markdown"), default="text")
    p.add_argument("--report-only", action="store_true", help="never exit non-zero on a regression (PR runs)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("summary", help="Markdown summary with the 'vs last release' column")
    p.add_argument("--history", required=True, help="directory of nightly records (may be missing or empty)")
    p.add_argument("--current", required=True, help="the report to summarize")
    p.add_argument("--repo", default=str(REPO_ROOT), help="git repository for the release ancestry (default: this)")
    p.add_argument("--release-tag", help="release tag (default v<LATEST_RELEASE> of gradle.properties)")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("record", help="file a report into a history directory as <fingerprint>/<date>-<sha12>.json")
    p.add_argument("--history", required=True, help="the results/ directory of the benchmark-data branch")
    p.add_argument("--report", required=True, help="the report to file")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("validate-manifest", help="check benchmarks/models.json")
    p.add_argument("--manifest", default=str(MANIFEST))
    p.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    if getattr(args, "repetitions", 1) < 1:
        parser.error("--repetitions must be at least 1")
    if getattr(args, "timeout_minutes", 1) < 1:
        parser.error("--timeout-minutes must be at least 1")
    try:
        return int(args.func(args))
    except BenchmarkError as e:
        log(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
