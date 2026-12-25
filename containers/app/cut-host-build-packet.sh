#!/usr/bin/env bash
# Cut a verified, source-only Host-Build packet for the TraceOme app image.
#
# Usage: containers/app/cut-host-build-packet.sh <packet-id> [--allow-dirty]
set -euo pipefail

packet_id="${1:?usage: cut-host-build-packet.sh <packet-id> [--allow-dirty]}"
allow_dirty="${2:-}"
if [[ ! "${packet_id}" =~ ^[a-z0-9]+$ ]]; then
  echo "packet id must be lowercase alphanumeric (it prefixes the immutable image tag)" >&2
  exit 2
fi

repo_root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "${repo_root}"
packet_dir="${repo_root}/.traceome/image-build/app-${packet_id}"
context_paths=(
  Dockerfile
  .dockerignore
  docker-compose.yml
  pyproject.toml
  uv.lock
  README.md
  src/traceome
)

source_commit="$(git rev-parse HEAD)"
source_state="clean"
if [[ -n "$(git status --porcelain -- "${context_paths[@]}")" ]]; then
  if [[ "${allow_dirty}" != "--allow-dirty" ]]; then
    echo "refusing to cut a packet from uncommitted app sources (pass --allow-dirty for a preview)" >&2
    exit 1
  fi
  source_state="dirty"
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

(cd "${context}" && find . -type f ! -name MANIFEST.sha256 -printf '%P\n' | LC_ALL=C sort \
  | xargs -d '\n' sha256sum > MANIFEST.sha256)

mkdir -p "${packet_dir}"
tarball="${packet_dir}/build-context.tar.gz"
tar --sort=name --mtime='2026-01-01 00:00:00Z' --owner=0 --group=0 --numeric-owner \
  -C "${context}" -cf - . | gzip -n > "${tarball}"
tarball_sha256="$(sha256sum "${tarball}" | cut -d' ' -f1)"
tarball_bytes="$(stat -c '%s' "${tarball}")"
container_id="$(hostname)"

cat > "${packet_dir}/packet-ready.txt" <<EOF
packet: app-${packet_id}
tarball_sha256: ${tarball_sha256}
tarball_bytes: ${tarball_bytes}
source_commit: ${source_commit}
source_state: ${source_state}
image_tag_prefix: app-${packet_id}-<UTC>-${source_commit:0:8}
container_id: ${container_id}
container_packet_dir: ${packet_dir}
EOF

cat > "${packet_dir}/HANDOFF-image-build.md" <<EOF
# Handoff: Build TraceOme App Image (\`app-${packet_id}\`)

Copy the verified source-only packet out of \`${container_id}:${packet_dir}\`, build the \`linux/amd64\`
OCI archive on the Docker host (zero Nebius credentials on the host), and optionally run a local
\`docker compose up\` zero-key demo smoke check.

1. Copy and verify tarball:
   \`\`\`bash
   rm -rf /tmp/traceome-app-${packet_id} && mkdir -p /tmp/traceome-app-${packet_id} && cd /tmp/traceome-app-${packet_id}
   docker cp ${container_id}:${packet_dir}/build-context.tar.gz .
   printf '%s  build-context.tar.gz\n' "${tarball_sha256}" | sha256sum --check --strict
   mkdir build && tar xzf build-context.tar.gz -C build && (cd build && sha256sum --check --strict --quiet MANIFEST.sha256)
   \`\`\`
2. Build OCI archive:
   \`\`\`bash
   cd build
   docker buildx build --platform linux/amd64 --output type=oci,dest=../image-oci.tar . 2>&1 | tee ../build-log.txt
   cd ..
   sha256sum image-oci.tar > image-oci.sha256
   \`\`\`
3. Optional zero-key compose smoke test on the host:
   \`\`\`bash
   cd build && docker compose up -d --build && curl -fsS http://127.0.0.1:8080/ >/dev/null && docker compose down -v
   \`\`\`
EOF

echo "app packet ${packet_id} cut (${source_state}): ${packet_dir}"
cat "${packet_dir}/packet-ready.txt"
