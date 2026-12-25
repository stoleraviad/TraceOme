"""Shared async UI action error boundary and inspector host for NiceGUI controls."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from nicegui import ui
from nicegui.element import Element

from traceome.interfaces.web.client import ApiError


async def run_ui_action[T](
    action: Callable[[], Awaitable[T]],
    *,
    on_error: Callable[[str], None],
    error_prefix: str,
    api_error_prefix: str | None = None,
) -> T | None:
    """Execute one UI action and route ``ApiError`` or unexpected errors to ``on_error``."""
    try:
        return await action()
    except ApiError as exc:
        if api_error_prefix is not None:
            on_error(f"{api_error_prefix} ({exc.code}): {exc.detail}")
        else:
            on_error(f"{error_prefix}: {exc}")
        return None
    # Fault boundary: Keep an unexpected failure local to the current UI action.
    except Exception as exc:  # noqa: BLE001
        on_error(f"{error_prefix}: {type(exc).__name__}")
        return None


@dataclass(frozen=True, slots=True)
class Inspector:
    """Keep an open action attached to the selected run across harmless stream refreshes."""

    current: Callable[[], bool]
    root: Element = field(default_factory=lambda: ui.context.client.layout)

    async def open[T](
        self, load: Callable[[], Awaitable[T]], render: Callable[[T], None], *, error: str
    ) -> None:
        errors: list[str] = []
        value = await run_ui_action(load, on_error=errors.append, error_prefix=error)
        if self.root.is_deleted or not self.current():
            return
        with self.root:
            if errors:
                ui.notify(errors[0], type="negative")
            elif value is not None:
                render(value)
