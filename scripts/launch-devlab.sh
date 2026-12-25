#!/usr/bin/env bash
# Launch the TraceOme single-user workspace on Nebius Serverless AI Devlab (#44).
# Dry-run by default (passes `--dry-run` to `nebius ai devlab create`); pass `--apply` to create.
#
# Required env vars:
#   TRACEOME_APP_IMAGE       Pushed app image (e.g. cr.eu-north1.nebius.cloud/<reg>/traceome-app:<tag>)
#   DEVLAB_AUTH_SECRET       SecretStash selector with AUTH_TOKEN for managed HTTPS route auth (required)
# Optional env vars:
#   DEVLAB_NAME              Default: traceome-workspace
#   DEVLAB_CPU               Default: amd:4
#   DEVLAB_DISK_SIZE         Default: 100Gi
#   DEVLAB_NEBIUS_API_SECRET SecretStash selector for TRACEOME_NEBIUS_API_KEY
#   DEVLAB_S3_KEY_SECRET     SecretStash selector for TRACEOME_S3_ACCESS_KEY_ID
#   DEVLAB_S3_SEC_SECRET     SecretStash selector for TRACEOME_S3_SECRET_ACCESS_KEY
#   NEBIUS_PROFILE           Optional Nebius CLI profile
set -euo pipefail

apply=0
if [[ "${1:-}" == "--apply" ]]; then
  apply=1
elif [[ -n "${1:-}" && "${1:-}" != "--dry-run" ]]; then
  echo "usage: launch-devlab.sh [--dry-run | --apply]" >&2
  exit 2
fi

image="${TRACEOME_APP_IMAGE:?set TRACEOME_APP_IMAGE to the pushed traceome-app image}"
auth_secret="${DEVLAB_AUTH_SECRET:?set DEVLAB_AUTH_SECRET to a SecretStash selector with AUTH_TOKEN (refusing unauthenticated Devlab route)}"
name="${DEVLAB_NAME:-traceome-workspace}"
cpu="${DEVLAB_CPU:-amd:4}"
disk_size="${DEVLAB_DISK_SIZE:-100Gi}"

cmd=(
  nebius ai devlab create
  --name "${name}"
  --image "${image}"
  --cpu "${cpu}"
  --disk-size "${disk_size}"
  --primary-route-port 8080
  --auth-token-secret "${auth_secret}"
  --workspace-path /data
  --env "TRACEOME_DATA_DIR=/data"
  --container-command "traceome web --embedded-api --host 0.0.0.0 --port 8080 --trusted-ingress private-bridge"
)

[[ -n "${NEBIUS_PROFILE:-}" ]] && cmd+=(--profile "${NEBIUS_PROFILE}")
[[ -n "${DEVLAB_NEBIUS_API_SECRET:-}" ]] && cmd+=(--env-secret "TRACEOME_NEBIUS_API_KEY=${DEVLAB_NEBIUS_API_SECRET}")
[[ -n "${DEVLAB_S3_KEY_SECRET:-}" ]] && cmd+=(--env-secret "TRACEOME_S3_ACCESS_KEY_ID=${DEVLAB_S3_KEY_SECRET}")
[[ -n "${DEVLAB_S3_SEC_SECRET:-}" ]] && cmd+=(--env-secret "TRACEOME_S3_SECRET_ACCESS_KEY=${DEVLAB_S3_SEC_SECRET}")

if [[ "${apply}" -eq 0 ]]; then
  cmd+=(--dry-run)
  echo "DRY-RUN (pass --apply to create Devlab):"
fi

printf '  %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
