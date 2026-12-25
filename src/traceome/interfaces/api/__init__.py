"""Create and host the control plane. Wire models can load without FastAPI."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from traceome.interfaces.api.app import create_app
    from traceome.interfaces.api.server import background_server


def __getattr__(name: str) -> object:
    if name == "create_app":
        from traceome.interfaces.api.app import create_app

        return create_app
    if name == "background_server":
        from traceome.interfaces.api.server import background_server

        return background_server
    raise AttributeError(name)


__all__ = ["background_server", "create_app"]
