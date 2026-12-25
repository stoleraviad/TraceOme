"""Configure the Nebius Pydantic AI model and its HTTP clients."""

from __future__ import annotations

from typing import Any

import httpx
import httpx2
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer
from pydantic_ai.providers.nebius import NebiusProvider
from pydantic_ai.settings import ModelSettings

from traceome.adapters.policies import LlmClientPolicy
from traceome.domain.contracts import ONE_LINE_PATTERN, TEXT_PATTERN
from traceome.domain.faults import ProviderError
from traceome.settings import Settings


class _NebiusSchema(OpenAIJsonSchemaTransformer):
    """Nebius cannot combine a pattern with lengths. Local validation always checks both."""

    def transform(self, schema: dict[str, Any]) -> dict[str, Any]:
        if schema.get("pattern") in (TEXT_PATTERN, ONE_LINE_PATTERN):
            if "maxLength" in schema:
                del schema["pattern"]
            elif schema.get("minLength") == 1:
                del schema["minLength"]
        return super().transform(schema)


def _nebius_profile(profile: ModelProfile) -> ModelProfile:
    """Preserve any model-specific schema transformer supplied by the provider."""
    if profile.get("json_schema_transformer") is OpenAIJsonSchemaTransformer:
        return {**profile, "json_schema_transformer": _NebiusSchema}
    return profile


def build_nebius_model(
    settings: Settings,
    *,
    http_client: httpx2.AsyncClient | None = None,
) -> OpenAIChatModel:
    """Build the default Nebius ``OpenAIChatModel``, carrying its own limits from ``Settings``."""
    api_key = settings.nebius_api_key.get_secret_value() if settings.nebius_api_key else None
    if not api_key:
        raise ProviderError(
            "rejected",
            "nebius_api_key_missing: set TRACEOME_NEBIUS_API_KEY in Settings",
        )

    policy = LlmClientPolicy.from_settings(settings)
    openai_client = AsyncOpenAI(
        api_key=api_key,
        base_url=settings.nebius_base_url,
        max_retries=policy.max_retries,
        http_client=http_client,
    )
    return OpenAIChatModel(
        settings.default_model_name,
        provider=NebiusProvider(openai_client=openai_client),
        profile=_nebius_profile,
        settings=ModelSettings(
            temperature=policy.temperature,
            max_tokens=policy.max_tokens,
            timeout=httpx.Timeout(policy.timeout_seconds, connect=policy.connect_timeout_seconds),
        ),
    )
