#!/usr/bin/env bash
# Uploads a bundle made by scripts/ci/stage-release.sh to the Maven Central Publisher Portal and waits until Central
# has validated it. Used only by .github/workflows/release.yml, never by PR CI.
#
# Credentials: a Central Portal user token in MAVEN_CENTRAL_USERNAME / MAVEN_CENTRAL_PASSWORD (repository secrets).
#
# Usage: scripts/ci/upload-central-bundle.sh <bundle.zip> <deployment-name> [USER_MANAGED|AUTOMATIC]
#   USER_MANAGED (default): Central validates the deployment and the owner presses "Publish" in the portal
#                           (https://central.sonatype.com/publishing/deployments), which is the last manual gate.
#   AUTOMATIC:              Central publishes as soon as validation passes. Publishing to Central is permanent.
# A bundle whose version Maven Central already serves is not uploaded again (exit 0): a re-run after a later step failed
# then continues with the steps after the upload (#537).
# Exit status: 0 validated (USER_MANAGED), publishing/published (AUTOMATIC) or already served, 1 Central rejected the bundle or
# the request failed (check the deployments page before running it again: Central may hold the bundle although its
# answer was lost), 2 Central had not finished after the deadline (30 min).
set -euo pipefail

bundle="${1:?usage: upload-central-bundle.sh <bundle.zip> <deployment-name> [USER_MANAGED|AUTOMATIC]}"
name="${2:?deployment name required}"
publishing_type="${3:-USER_MANAGED}"
api="${KGGML_CENTRAL_API:-https://central.sonatype.com/api/v1/publisher}"
repository="${KGGML_CENTRAL_REPOSITORY:-https://repo1.maven.org/maven2}"

case "${publishing_type}" in USER_MANAGED | AUTOMATIC) ;; *)
  echo "FAIL: unknown publishing type ${publishing_type}" >&2
  exit 1
  ;;
esac
[[ -f "${bundle}" ]] || {
  echo "FAIL: bundle ${bundle} not found" >&2
  exit 1
}
: "${MAVEN_CENTRAL_USERNAME:?MAVEN_CENTRAL_USERNAME (Central Portal user token name) is not set}"
: "${MAVEN_CENTRAL_PASSWORD:?MAVEN_CENTRAL_PASSWORD (Central Portal user token password) is not set}"

token="$(printf '%s:%s' "${MAVEN_CENTRAL_USERNAME}" "${MAVEN_CENTRAL_PASSWORD}" | base64 | tr -d '\n')"
# The header goes through a file so the token never appears in a process listing.
header_file="$(mktemp)"
# Each response body goes to a file: curl truncates it before a retry, while captured stdout would join the bodies of
# the failed attempts to the final one.
response_file="$(mktemp)"
trap 'rm -f "${header_file}" "${response_file}"' EXIT
printf 'Authorization: Bearer %s\n' "${token}" >"${header_file}"

# Published components can never be replaced, so Central would only reject the upload. Any answer but 200 for the BOM's
# POM (a new version: 404) goes on to the upload, where Central decides.
bom_pom="$(python3 -I -c '
import sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
print(next((n for n in names if "/kggml-bom/" in n and n.endswith(".pom")), ""))
' "${bundle}")"
[[ -n "${bom_pom}" ]] || {
  echo "FAIL: ${bundle} holds no kggml-bom POM" >&2
  exit 1
}
served="$(curl --silent --head --output /dev/null --write-out '%{http_code}' --max-time 60 "${repository}/${bom_pom}")" || true
if [[ "${served}" == 200 ]]; then
  echo "Maven Central already serves ${bom_pom}: nothing to upload."
  exit 0
fi

echo "==> Uploading ${bundle} as '${name}' (${publishing_type})"
# Not idempotent: every upload Central receives becomes a deployment, also when its answer is lost (a timeout, a 5xx
# from a gateway). So it is repeated only when no connection was made (curl exit 5-7: proxy or host not resolved,
# connection failed), never after the bundle may have been sent.
attempt=1
while :; do
  rc=0
  curl --fail-with-body --silent --show-error --output "${response_file}" \
    -H @"${header_file}" \
    --form-string "name=${name}" \
    --form "bundle=@${bundle};type=application/zip" \
    "${api}/upload?publishingType=${publishing_type}" || rc=$?
  ((rc == 0)) && break
  if ((rc >= 5 && rc <= 7 && attempt < 4)); then
    sleep $((2 ** (attempt - 1)))
    attempt=$((attempt + 1))
    continue
  fi
  echo "FAIL: the upload failed (curl exit ${rc}): $(head -c 2000 "${response_file}")" >&2
  echo "Central may have received the bundle anyway: look for a deployment named '${name}' at" >&2
  echo "https://central.sonatype.com/publishing/deployments before uploading it again." >&2
  exit 1
done
deployment_id="$(tr -d '[:space:]"' <"${response_file}")"
[[ "${deployment_id}" =~ ^[A-Za-z0-9-]+$ ]] || {
  echo "FAIL: unexpected upload response: ${deployment_id}" >&2
  exit 1
}
echo "Deployment id: ${deployment_id}"
[[ -n "${GITHUB_OUTPUT:-}" ]] && echo "deployment_id=${deployment_id}" >>"${GITHUB_OUTPUT}"

deadline=$(($(date +%s) + 30 * 60))
while :; do
  curl --fail-with-body --silent --show-error --retry 3 --retry-all-errors --output "${response_file}" -X POST \
    -H @"${header_file}" "${api}/status?id=${deployment_id}" || {
      echo "FAIL: cannot read the status of deployment ${deployment_id}: $(head -c 2000 "${response_file}")" >&2
      exit 1
    }
  status_json="$(cat "${response_file}")"
  state="$(python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("deploymentState",""))' <<<"${status_json}")"
  echo "$(date -u +%H:%M:%S) deployment ${deployment_id}: ${state}"
  case "${state}" in
    VALIDATED)
      if [[ "${publishing_type}" == USER_MANAGED ]]; then
        echo "Validated. Publish it from https://central.sonatype.com/publishing/deployments"
        exit 0
      fi
      ;;
    PUBLISHING | PUBLISHED)
      echo "Central is publishing deployment ${deployment_id}."
      exit 0
      ;;
    FAILED)
      echo "FAIL: Central rejected the deployment:" >&2
      python3 -I -c 'import json,sys; print(json.dumps(json.load(sys.stdin).get("errors", {}), indent=2))' <<<"${status_json}" >&2
      exit 1
      ;;
  esac
  if (($(date +%s) > deadline)); then
    echo "FAIL: deployment ${deployment_id} still ${state} after 30 minutes" >&2
    exit 2
  fi
  sleep 20
done
