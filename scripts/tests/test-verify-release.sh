#!/usr/bin/env bash
# Tests for scripts/ci/verify_release.py (the Maven Central staging audit) against small synthetic staging repos.
#
# Builds a valid repository (a BOM plus one Kotlin Multiplatform library with a JVM and an iOS platform component),
# signed with a throwaway gpg key, and asserts the audit passes for it and FAILS for: a missing signature, a
# signature that does not verify, a wrong checksum, a missing javadoc jar, a javadoc jar without HTML, a POM without a license, a POM without
# scm, a dangling `available-at` target, a .module file hash mismatch, a BOM constraint at the wrong version, a
# staged component no root coordinate reaches, a wrong expected version, an Apple klib without its static library
# (issue #285; passes when the library is in the main klib instead of the cinterop klib), and a static library
# expected for a target with no publication. Also checks --skip-targets.
#
# Usage: scripts/tests/test-verify-release.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIT="${REPO_ROOT}/scripts/ci/verify_release.py"
WORK="$(mktemp -d)"
GNUPG="${WORK}/gnupg"
mkdir -m 700 "${GNUPG}"
trap 'gpgconf --homedir "${GNUPG}" --kill all >/dev/null 2>&1 || true; rm -rf "${WORK}"' EXIT

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
ko() {
  echo "  FAIL $1" >&2
  failed=$((failed + 1))
}

gpg --homedir "${GNUPG}" --batch --quiet --passphrase '' --pinentry-mode loopback \
  --quick-generate-key "verify-release test <test@example.invalid>" rsa2048 sign 1d

# make_repo <dir>: a valid signed staging repository for com.example:{x-bom,x-lib} at 2.0.0.
make_repo() {
  local dir="$1"
  python3 -I - "${dir}" <<'PY'
import hashlib, json, sys, zipfile
from pathlib import Path

repo = Path(sys.argv[1])
G, V = "com.example", "2.0.0"

def comp(artifact):
    d = repo / "com" / "example" / artifact / V
    d.mkdir(parents=True, exist_ok=True)
    return d

def pom(artifact, packaging=None, extra=""):
    pk = f"<packaging>{packaging}</packaging>" if packaging else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>{G}</groupId><artifactId>{artifact}</artifactId><version>{V}</version>{pk}
  <name>{artifact}</name><description>Test {artifact}</description><url>https://example.invalid</url>
  <licenses><license><name>MIT License</name><url>https://opensource.org/licenses/MIT</url></license></licenses>
  <developers><developer><id>dev</id><name>Dev</name></developer></developers>
  <scm><url>https://example.invalid</url><connection>scm:git:https://example.invalid.git</connection></scm>
  {extra}
</project>
"""

def jar(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, content in entries.items():
            z.writestr(name, content)

def file_entry(d, name):
    data = (d / name).read_bytes()
    return {"name": name, "url": name, "size": len(data),
            "sha512": hashlib.sha512(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest(),
            "sha1": hashlib.sha1(data).hexdigest(), "md5": hashlib.md5(data).hexdigest()}

# BOM
d = comp("x-bom")
(d / f"x-bom-{V}.pom").write_text(pom("x-bom", "pom",
    f"<dependencyManagement><dependencies><dependency><groupId>{G}</groupId><artifactId>x-lib</artifactId>"
    f"<version>{V}</version></dependency></dependencies></dependencyManagement>"))
(d / f"x-bom-{V}.module").write_text(json.dumps({"formatVersion": "1.1",
    "component": {"group": G, "module": "x-bom", "version": V}, "variants": []}))

# Platform components
for plat in ("x-lib-jvm", "x-lib-iosarm64"):
    d = comp(plat)
    ext = "jar" if plat.endswith("jvm") else "klib"
    variants = []
    if ext == "jar":
        (d / f"{plat}-{V}.{ext}").write_bytes(f"binary of {plat}".encode())
    else:
        # A klib is a zip; the cinterop klib carries the static library (issue #285).
        jar(d / f"{plat}-{V}.klib", {"default/linkdata/module": f"klib of {plat}"})
        jar(d / f"{plat}-{V}-cinterop-xLib.klib", {"default/included/libx_lib.a": "!<arch>\n"})
        variants.append({"name": "cinterop", "files": [file_entry(d, f"{plat}-{V}-cinterop-xLib.klib")]})
    jar(d / f"{plat}-{V}-sources.jar", {"x/X.kt": f"sources of {plat}"})
    jar(d / f"{plat}-{V}-javadoc.jar", {"index.html": f"<html>{plat}</html>"})
    (d / f"{plat}-{V}.pom").write_text(pom(plat, None if ext == "jar" else "klib"))
    (d / f"{plat}-{V}.module").write_text(json.dumps({"formatVersion": "1.1",
        "component": {"url": f"../../x-lib/{V}/x-lib-{V}.module", "group": G, "module": "x-lib", "version": V},
        "variants": [{"name": "main", "files": [file_entry(d, f"{plat}-{V}.{ext}")]}, *variants]}))

# Root
d = comp("x-lib")
(d / f"x-lib-{V}.jar").write_bytes(b"metadata")
jar(d / f"x-lib-{V}-sources.jar", {"x/X.kt": "sources"})
jar(d / f"x-lib-{V}-javadoc.jar", {"index.html": "<html>x-lib</html>"})
(d / f"x-lib-{V}.pom").write_text(pom("x-lib"))
(d / f"x-lib-{V}.module").write_text(json.dumps({"formatVersion": "1.1",
    "component": {"group": G, "module": "x-lib", "version": V},
    "variants": [
        {"name": "metadataApiElements", "files": [file_entry(d, f"x-lib-{V}.jar")]},
        {"name": "jvmApiElements-published", "available-at": {"url": f"../../x-lib-jvm/{V}/x-lib-jvm-{V}.module", "group": G, "module": "x-lib-jvm", "version": V}},
        {"name": "iosArm64ApiElements-published", "available-at": {"url": f"../../x-lib-iosarm64/{V}/x-lib-iosarm64-{V}.module", "group": G, "module": "x-lib-iosarm64", "version": V}},
    ]}))
PY
  finalize "${dir}"
}

# finalize <dir>: (re)write checksums and signatures for every artifact, as Gradle's maven-publish + signing do.
finalize() {
  local f
  while IFS= read -r -d '' f; do
    case "${f}" in *.asc | *.md5 | *.sha1 | *.sha256 | *.sha512) continue ;; esac
    rm -f "${f}.asc"
    gpg --homedir "${GNUPG}" --batch --quiet --armor --detach-sign --output "${f}.asc" "${f}"
    python3 -I - "${f}" <<'PY'
import hashlib, sys
p = sys.argv[1]
data = open(p, "rb").read()
for a in ("md5", "sha1", "sha256", "sha512"):
    open(f"{p}.{a}", "w").write(hashlib.new(a, data).hexdigest())
PY
  done < <(find "$1" -type f -print0)
}

audit() {
  python3 -I "${AUDIT}" "$1" --version "${2:-2.0.0}" --group com.example --bom x-bom --libraries x-lib \
    --apple-static-libs x-lib:libx_lib.a:iosArm64 --required-targets jvm,iosarm64 --gnupg-home "${GNUPG}" "${@:3}"
}
expect_pass() {
  local name="$1"
  shift
  if audit "$@" >/dev/null 2>&1; then ok "${name}"; else
    ko "${name} (expected pass)"
    audit "$@" || true
  fi
}
expect_fail() {
  local name="$1"
  shift
  if audit "$@" >/dev/null 2>&1; then ko "${name} (expected failure)"; else ok "${name}"; fi
}
# expect_fail_with <name> <message> <audit args...>: the audit fails and reports <message>.
expect_fail_with() {
  local name="$1" message="$2"
  shift 2
  if audit "$@" >"${WORK}/out" 2>&1; then ko "${name} (expected failure)"; elif grep -qF -- "${message}" "${WORK}/out"; then
    ok "${name}"
  else
    ko "${name} (expected '${message}' in:)"
    cat "${WORK}/out" >&2
  fi
}
lib() { echo "$1/com/example/$2/2.0.0"; }

make_repo "${WORK}/clean"
expect_pass "valid signed repository" "${WORK}/clean"
expect_fail "wrong expected version" "${WORK}/clean" 9.9.9

make_repo "${WORK}/no-asc"
rm "$(lib "${WORK}/no-asc" x-lib-jvm)/x-lib-jvm-2.0.0.jar.asc"
expect_fail "missing signature" "${WORK}/no-asc"

make_repo "${WORK}/bad-sig"
f="$(lib "${WORK}/bad-sig" x-lib-jvm)/x-lib-jvm-2.0.0-sources.jar"
cp "$(lib "${WORK}/bad-sig" x-lib-jvm)/x-lib-jvm-2.0.0-javadoc.jar.asc" "${f}.asc"
expect_fail "signature of another file" "${WORK}/bad-sig"

make_repo "${WORK}/bad-sum"
echo 0000 >"$(lib "${WORK}/bad-sum" x-lib)/x-lib-2.0.0.pom.sha1"
expect_fail "wrong checksum" "${WORK}/bad-sum"

make_repo "${WORK}/no-javadoc"
rm "$(lib "${WORK}/no-javadoc" x-lib-iosarm64)"/x-lib-iosarm64-2.0.0-javadoc.jar*
expect_fail "missing javadoc jar" "${WORK}/no-javadoc"

make_repo "${WORK}/empty-javadoc"
f="$(lib "${WORK}/empty-javadoc" x-lib-jvm)/x-lib-jvm-2.0.0-javadoc.jar"
python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1], "w").writestr("README.txt", "KDoc is in the sources jar")' "${f}"
finalize "${WORK}/empty-javadoc"
expect_fail "javadoc jar without the Dokka HTML" "${WORK}/empty-javadoc"

make_repo "${WORK}/no-license"
sed -i.bak 's|<licenses>.*</licenses>||' "$(lib "${WORK}/no-license" x-lib-jvm)/x-lib-jvm-2.0.0.pom"
rm -f "$(lib "${WORK}/no-license" x-lib-jvm)"/*.bak
finalize "${WORK}/no-license"
expect_fail "POM without license" "${WORK}/no-license"

make_repo "${WORK}/no-scm"
sed -i.bak 's|<scm>.*</scm>||' "$(lib "${WORK}/no-scm" x-bom)/x-bom-2.0.0.pom"
rm -f "$(lib "${WORK}/no-scm" x-bom)"/*.bak
finalize "${WORK}/no-scm"
expect_fail "POM without scm" "${WORK}/no-scm"

make_repo "${WORK}/dangling"
rm -rf "${WORK}/dangling/com/example/x-lib-iosarm64"
expect_fail "dangling available-at target" "${WORK}/dangling"
expect_pass "dangling target skipped with --skip-targets ios" "${WORK}/dangling" 2.0.0 --skip-targets ios

make_repo "${WORK}/module-hash"
printf 'changed' >"$(lib "${WORK}/module-hash" x-lib-jvm)/x-lib-jvm-2.0.0.jar"
finalize "${WORK}/module-hash"
expect_fail ".module file hash mismatch" "${WORK}/module-hash"

make_repo "${WORK}/bom"
sed -i.bak 's|<artifactId>x-lib</artifactId><version>2.0.0</version>|<artifactId>x-lib</artifactId><version>1.0.0</version>|' \
  "$(lib "${WORK}/bom" x-bom)/x-bom-2.0.0.pom"
rm -f "$(lib "${WORK}/bom" x-bom)"/*.bak
finalize "${WORK}/bom"
expect_fail "BOM constraint at the wrong version" "${WORK}/bom"

make_repo "${WORK}/stray"
cp -R "${WORK}/stray/com/example/x-lib-jvm" "${WORK}/stray/com/example/x-extra"
expect_fail "staged component not reachable from a root" "${WORK}/stray"

# rejar <klib> <entry>: rewrites a klib (zip) to hold only <entry>.
rejar() {
  python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1], "w").writestr(sys.argv[2], "x")' "$1" "$2"
}
# rehash_ios_module <repo>: drops the iOS .module's variant files that no longer exist and rewrites the sizes and
# hashes of the others (finalize then re-signs the repository).
rehash_ios_module() {
  python3 -I - "$(lib "$1" x-lib-iosarm64)" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
m = d / "x-lib-iosarm64-2.0.0.module"
module = json.loads(m.read_text())
for variant in module["variants"]:
    variant["files"] = [e for e in variant["files"] if (d / e["url"]).is_file()]
module["variants"] = [v for v in module["variants"] if v["files"]]
for variant in module["variants"]:
    for entry in variant["files"]:
        data = (d / entry["url"]).read_bytes()
        entry["size"] = len(data)
        for a in ("sha1", "sha256", "sha512", "md5"):
            entry[a] = hashlib.new(a, data).hexdigest()
m.write_text(json.dumps(module))
PY
}

make_repo "${WORK}/no-static"
rejar "$(lib "${WORK}/no-static" x-lib-iosarm64)/x-lib-iosarm64-2.0.0-cinterop-xLib.klib" default/linkdata/module
rehash_ios_module "${WORK}/no-static"
finalize "${WORK}/no-static"
expect_fail_with "Apple klib without its static library" "no published .klib contains the static library libx_lib.a" \
  "${WORK}/no-static"
expect_pass "missing static library skipped with --skip-targets ios" "${WORK}/no-static" 2.0.0 --skip-targets ios
expect_fail_with "static library expected for a target with no publication" \
  "x-lib-macosarm64: no publication staged" "${WORK}/clean" 2.0.0 \
  --apple-static-libs x-lib:libx_lib.a:iosArm64+macosArm64

# Issue #93: every library publishes each required target (e.g. -macosarm64); --skip-targets exempts the ones the
# host cannot build.
expect_fail_with "library without a required target (macosarm64)" \
  "x-lib.module: no variant is available at x-lib-macosarm64" "${WORK}/clean" 2.0.0 \
  --required-targets jvm,iosarm64,macosarm64
expect_pass "missing required macosarm64 target skipped with --skip-targets ios,macos" "${WORK}/clean" 2.0.0 \
  --required-targets jvm,iosarm64,macosarm64 --skip-targets ios,macos

make_repo "${WORK}/static-in-main"
rejar "$(lib "${WORK}/static-in-main" x-lib-iosarm64)/x-lib-iosarm64-2.0.0.klib" default/included/libx_lib.a
rm "$(lib "${WORK}/static-in-main" x-lib-iosarm64)"/x-lib-iosarm64-2.0.0-cinterop-xLib.klib*
rehash_ios_module "${WORK}/static-in-main"
finalize "${WORK}/static-in-main"
expect_pass "static library in the main klib" "${WORK}/static-in-main"

echo "${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
