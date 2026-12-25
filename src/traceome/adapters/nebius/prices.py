"""Read on-demand and preemptible hourly rates from the Nebius CLI."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Final

from traceome.adapters.nebius.cli import NebiusCli
from traceome.domain.faults import ProviderError
from traceome.domain.ports import ComputeRate
from traceome.domain.vocab import GpuCapacity

PLATFORM_PRESETS: Final[Mapping[str, tuple[str, str, int]]] = {
    "h100:1": ("gpu-h100-sxm", "1gpu-16vcpu-200gb", 1),
    "amd:16": ("cpu-d3", "16vcpu-64gb", 0),
}
"""The ``--gpu``/``--cpu`` selector → (platform, preset, GPU count) the Serverless job runs on."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _price(raw: Any, *, detail: str) -> float:
    """A provider price string as a finite, non-negative float, else a semantic provider fault."""
    if isinstance(raw, bool):
        raise ProviderError("semantic", detail)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ProviderError("semantic", detail) from None
    if not math.isfinite(value) or value < 0:
        raise ProviderError("semantic", detail)
    return value


class NebiusPriceSource:
    """Implements ``ComputePricePort`` with two read-only billing calls."""

    def __init__(self, cli: NebiusCli, *, clock: Callable[[], str] = _now) -> None:
        self._cli = cli
        self._clock = clock

    def rate(self, hardware: str, *, capacity: GpuCapacity) -> ComputeRate:
        mapped = PLATFORM_PRESETS.get(hardware)
        if mapped is None:
            raise ProviderError("rejected", "no_price_mapping", {"hardware": hardware})
        platform, preset, gpus = mapped
        if capacity == "preemptible":
            if gpus == 0:
                raise ProviderError("rejected", "spot_is_gpu_only", {"hardware": hardware})
            usd, source = self._spot(platform) * gpus, "nebius spot-price list"
        else:
            usd, source = self._on_demand(platform, preset), "nebius calculator estimate"
        return ComputeRate(
            hardware=hardware,
            capacity=capacity,
            usd_per_hour=usd,
            source=f"{source} ({self._cli.config.region} {platform})",
            pulled_at=self._clock(),
        )

    def _on_demand(self, platform: str, preset: str) -> float:
        args = [
            "billing",
            "v1alpha1",
            "calculator",
            "estimate",
            "--resource-spec-compute-instance-spec-resources-platform",
            platform,
            "--resource-spec-compute-instance-spec-resources-preset",
            preset,
            "--resource-spec-compute-instance-spec-on-demand",
        ]
        if self._cli.config.project_id:
            args.extend(
                ("--resource-spec-compute-instance-spec-parent-id", self._cli.config.project_id)
            )
        payload = self._cli.read_json(tuple(args))
        try:
            raw = payload["hourly_cost"]["general"]["total"]["cost"]
        except (KeyError, TypeError):
            raise ProviderError("semantic", "nebius_price_payload_invalid") from None
        return _price(raw, detail="nebius_price_payload_invalid")

    def _spot(self, platform: str) -> float:
        payload = self._cli.read_json(("billing", "v1alpha1", "spot-price", "list"))
        items = payload.get("items") if isinstance(payload, Mapping) else None
        region = self._cli.config.region
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, Mapping) or item.get("region") != region:
                continue
            instance = item.get("compute_instance")
            if isinstance(instance, Mapping) and instance.get("platform") == platform:
                price = item.get("price")
                raw = price.get("value") if isinstance(price, Mapping) else None
                return _price(raw, detail="nebius_price_payload_invalid")
        raise ProviderError("semantic", "no_spot_price", {"platform": platform, "region": region})
