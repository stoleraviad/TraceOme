"""Freeze validated JSON while preserving native serialization and explicit writable copies."""

import math
from copy import deepcopy
from typing import Annotated, Any

from pydantic import AfterValidator, JsonValue


def _refuse_payload_mutation(*_args: Any, **_kwargs: Any) -> Any:
    raise TypeError("shared Journey payload is read-only; copy it before changing it")


class ReadOnlyDict(dict):
    """Deeply read-only JSON object wrapper; serializes natively as a ``dict``.

    Explicit copies (``copy``, ``deepcopy``, ``model_copy(deep=True)``, unpickling) return
    ordinary writable ``dict`` objects. Note that ``JourneyEvent`` instances carrying a
    ``payload`` are unhashable.
    """

    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = _refuse_payload_mutation
    clear = pop = popitem = setdefault = update = _refuse_payload_mutation

    def __copy__(self) -> dict[Any, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        return {key: deepcopy(value, memo) for key, value in self.items()}

    def __reduce__(self) -> tuple[type[dict[Any, Any]], tuple[dict[Any, Any]]]:
        return dict, (dict(self),)


class ReadOnlyList(list):
    """Deeply read-only JSON array wrapper; serializes natively as a ``list``."""

    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse_payload_mutation
    append = extend = insert = pop = remove = _refuse_payload_mutation
    clear = sort = reverse = _refuse_payload_mutation

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [deepcopy(value, memo) for value in self]

    def __reduce__(self) -> tuple[type[list[Any]], tuple[list[Any]]]:
        return list, (list(self),)


def read_only_json(value: Any) -> Any:
    """Freeze nested JSON containers and reject non-finite floats (``NaN`` / ``Infinity``)."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON payload must not contain NaN or Infinity")
    if isinstance(value, dict):
        return ReadOnlyDict({key: read_only_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return ReadOnlyList(read_only_json(item) for item in value)
    return value


ReadOnlyJsonObject = Annotated[dict[str, JsonValue], AfterValidator(read_only_json)]
