# Container images

TraceOme uses two container images with pinned toolchains so every run records an exact, verifiable execution environment.

| Image | Location | Purpose |
| --- | --- | --- |
| **Application & Web UI** | [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [app/](app/) | Runs the FastAPI control plane and web workspace (`traceome serve` / `traceome web`) behind an isolated bridge network |
| **Parabricks GPU/CPU Worker** | [parabricks-worker/](parabricks-worker/) | Digest-pinned NVIDIA Clara Parabricks (`4.8.0-1`) image with pinned `bwa`, `samtools`, Python 3.12, and [requirements.txt](parabricks-worker/requirements.txt) for Nebius AI Cloud H100 jobs |

## Reproducible host-build packets

Both [app/cut-host-build-packet.sh](app/cut-host-build-packet.sh) and [parabricks-worker/cut-host-build-packet.sh](parabricks-worker/cut-host-build-packet.sh) assemble a verified, source-only build packet whose SHA-256 digest is embedded into the image labels (`io.traceome.worker.*`) and checked by Stage 2 preflight before submitting paid GPU jobs.
