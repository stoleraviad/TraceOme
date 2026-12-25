#!/usr/bin/env bash
# Cut a verified, source-only Host-Build packet for the Parabricks worker image
# (docs/development.md#worker-image-policy, step 1 "Packet (Container Agent)").
#
# Usage: containers/parabricks-worker/cut-host-build-packet.sh <packet-id> [--allow-dirty]
#   e.g. containers/parabricks-worker/cut-host-build-packet.sh i6c
#
# Writes into .traceome/image-build/<packet-id>/ (gitignored):
#   build-context.tar.gz     deterministic tarball (Dockerfile, .dockerignore, pinned requirements,
#                            pyproject.toml, README.md, src/traceome, MANIFEST.sha256, build-image.sh)
#   packet-ready.txt         tarball + worker SHA-256, source commit/state, immutable tag prefix
#   HANDOFF-image-build.md   exact host instructions (build only; zero Nebius contact on the host)
#
# The policy requires a COMMITTED worker head: a dirty tree is refused unless --allow-dirty is
# given; the preview then lands in .traceome/image-build/<packet-id>-dirty-preview/ with
# `source_state: dirty` so nobody pushes it as final.
set -euo pipefail

packet_id="${1:?usage: cut-host-build-packet.sh <packet-id> [--allow-dirty]}"
allow_dirty="${2:-}"
if [[ ! "${packet_id}" =~ ^[a-z0-9]+$ ]]; then
  echo "packet id must be lowercase alphanumeric (it prefixes the immutable image tag)" >&2
  exit 2
fi

repo_root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "${repo_root}"
packet_dir="${repo_root}/.traceome/image-build/${packet_id}"
context_paths=(
  containers/parabricks-worker/Dockerfile
  containers/parabricks-worker/Dockerfile.dockerignore
  containers/parabricks-worker/requirements.txt
  pyproject.toml
  README.md
  src/traceome
)

source_commit="$(git rev-parse HEAD)"
source_state="clean"
if [[ -n "$(git status --porcelain -- "${context_paths[@]}")" ]]; then
  if [[ "${allow_dirty}" != "--allow-dirty" ]]; then
    echo "refusing to cut a packet from uncommitted worker sources (pass --allow-dirty for a preview)" >&2
    exit 1
  fi
  source_state="dirty"
  # A dirty preview never occupies the real packet slot: re-cut <packet-id> after committing.
  packet_dir="${packet_dir}-dirty-preview"
fi

if [[ -e "${packet_dir}" ]]; then
  echo "packet dir already exists (packets are write-once): ${packet_dir}" >&2
  exit 1
fi

staging="$(mktemp -d)"
trap 'rm -rf "${staging}"' EXIT
context="${staging}/context"
mkdir -p "${context}"
for path in "${context_paths[@]}"; do
  mkdir -p "${context}/$(dirname "${path}")"
  cp -R "${path}" "${context}/${path}"
done
find "${context}" \( -name '__pycache__' -o -name '*.pyc' \) -prune -exec rm -rf {} +

worker_sha256="$(sha256sum "${context}/src/traceome/workflows/execution/worker.py" | cut -d' ' -f1)"
(cd "${context}" && find . -type f ! -name MANIFEST.sha256 -printf '%P\n' | LC_ALL=C sort \
  | xargs -d '\n' sha256sum > MANIFEST.sha256)

cat > "${context}/build-image.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
# Verify every packet source file before any docker build (stop on the first mismatch).
sha256sum --check --strict --quiet MANIFEST.sha256
printf '%s  %s\n' "${worker_sha256}" src/traceome/workflows/execution/worker.py | sha256sum --check --strict
export WORKER_SHA256="${worker_sha256}"
export PACKET_ID="${packet_id}"
echo "All packet source hashes verified."
echo "WORKER_SHA256=\${WORKER_SHA256}"
EOF
chmod +x "${context}/build-image.sh"

mkdir -p "${packet_dir}"
tarball="${packet_dir}/build-context.tar.gz"
tar --sort=name --mtime='2026-01-01 00:00:00Z' --owner=0 --group=0 --numeric-owner \
  -C "${context}" -cf - . | gzip -n > "${tarball}"
tarball_sha256="$(sha256sum "${tarball}" | cut -d' ' -f1)"
tarball_bytes="$(stat -c '%s' "${tarball}")"
container_id="$(hostname)"
schemas="$(sed -n 's/^WORKER_\(REQUEST\|RECEIPT\|FAILURE\)_SCHEMA = "\(.*\)"$/\2/p' \
  src/traceome/workflows/execution/models.py | paste -sd' ' -)"
tool_versions="$(grep -E '^ARG (PARABRICKS|BWA|SAMTOOLS|PYTHON)_VERSION=' \
  containers/parabricks-worker/Dockerfile | sed 's/^ARG //' | paste -sd' ' -)"
uv_image="$(sed -n 's/^COPY --from=\(ghcr.io\/astral-sh\/uv:[^ ]*\) .*/\1/p' containers/parabricks-worker/Dockerfile)"

cat > "${packet_dir}/packet-ready.txt" <<EOF
packet: ${packet_id}
tarball_sha256: ${tarball_sha256}
tarball_bytes: ${tarball_bytes}
source_commit: ${source_commit}
source_state: ${source_state}
worker_sha256: ${worker_sha256}
image_tag_prefix: ${packet_id}-<UTC>-${worker_sha256:0:8}
schemas: ${schemas}
pinned_toolchain: ${tool_versions} uv=${uv_image}
container_id: ${container_id}
container_packet_dir: ${packet_dir}
EOF

cat > "${packet_dir}/HANDOFF-image-build.md" <<EOF
# Handoff: Build TraceOme Parabricks CPU/GPU Worker Image (\`${packet_id}\`)

You are an outside worker on the owner's Docker host (with \`docker buildx\`). The TraceOme devcontainer
(\`${container_id}\`) has no Docker daemon: copy this verified source-only packet out, build the
\`linux/amd64\` OCI archive on the host, and copy the archive + receipts back. **The devcontainer agent
does all Nebius Container Registry authentication and pushing.**

| Side | Path |
| --- | --- |
| Devcontainer | \`${container_id}:${packet_dir}\` |
| Host scratch | \`/tmp/traceome-build-${packet_id}\` (fresh, empty) |

Source commit \`${source_commit}\` (state: **${source_state}**). Do not build a \`dirty\` packet for push.
Do NOT edit, commit or push anything in any repository.

## Steps (build only — zero Nebius contact)

1. Copy the packet:
   \`\`\`bash
   rm -rf /tmp/traceome-build-${packet_id} && mkdir -p /tmp/traceome-build-${packet_id} && cd /tmp/traceome-build-${packet_id}
   docker cp ${container_id}:${packet_dir}/build-context.tar.gz .
   docker cp ${container_id}:${packet_dir}/packet-ready.txt .
   \`\`\`
2. Verify the tarball (stop on mismatch):
   \`\`\`bash
   printf '%s  build-context.tar.gz\n' "${tarball_sha256}" | sha256sum --check --strict
   \`\`\`
3. Extract and verify every source file:
   \`\`\`bash
   mkdir build && tar xzf build-context.tar.gz -C build && (cd build && bash build-image.sh)
   \`\`\`
4. Build the OCI archive WITHOUT pushing:
   \`\`\`bash
   cd build
   docker buildx build --platform linux/amd64 \\
     --build-arg WORKER_SHA256=${worker_sha256} \\
     --file containers/parabricks-worker/Dockerfile \\
     --output type=oci,dest=../image-oci.tar \\
     . 2>&1 | tee ../build-log.txt
   cd ..
   \`\`\`
   The Dockerfile pins \`${uv_image}\`, ${tool_versions}; it checks the installed
   \`bwa\`/\`samtools\` versions with \`dpkg-query\`, verifies \`WORKER_SHA256\`, and runs a \`USER traceome\`
   import smoke test (zero \`pydantic_ai\`/\`pysam\`; \`WORKER_TOOL_VERSIONS\` must equal the ARG pins).
   If the default builder refuses \`--output type=oci\`, run
   \`docker buildx create --name traceome-oci --driver docker-container --use\`, retry, and note it in DONE.txt.
5. Receipts:
   \`\`\`bash
   sha256sum image-oci.tar > image-oci.sha256
   stat -c '%s  image-oci.tar' image-oci.tar >> image-oci.sha256
   \`\`\`
   Write \`DONE.txt\` with: \`packet: ${packet_id}\`, \`source_commit: ${source_commit}\`,
   \`worker_sha256: ${worker_sha256}\`, \`image_oci_sha256: <sha256>\`, \`image_oci_bytes: <bytes>\`,
   \`builder: <name>\`, \`status: hash check and build passed\`.
6. Copy back and fix ownership:
   \`\`\`bash
   for f in image-oci.tar image-oci.sha256 build-log.txt DONE.txt; do docker cp "\$f" ${container_id}:${packet_dir}/; done
   docker exec --user root ${container_id} chown 1000:1000 ${packet_dir}/image-oci.tar ${packet_dir}/image-oci.sha256 ${packet_dir}/build-log.txt ${packet_dir}/DONE.txt
   docker exec ${container_id} sha256sum ${packet_dir}/image-oci.tar
   \`\`\`

On any failure write \`FAILED.txt\` (step, exact command, full output), copy it and \`build-log.txt\` back to
\`${packet_dir}/\`, and stop. Do not edit the Dockerfile or retry with modified scripts.

## Limits
- Zero Nebius contact on the host: no login, no registry push, no buckets, no secrets.
- Only the public NGC base image, \`${uv_image}\`, Ubuntu apt packages and PyPI wheels may be pulled.

Reply **"${packet_id} image done"** (with the \`image-oci.tar\` SHA-256 and byte count) or
**"${packet_id} image failed"**. The devcontainer agent then verifies \`image-oci.sha256\`, pushes, and pins the
immutable \`${packet_id}-<UTC>-${worker_sha256:0:8}\` tag / \`@sha256:<digest>\`.
EOF

echo "packet ${packet_id} cut (${source_state}): ${packet_dir}"
cat "${packet_dir}/packet-ready.txt"
