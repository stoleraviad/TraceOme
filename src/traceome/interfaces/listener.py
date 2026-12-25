"""Validate browser peers before routing. Log only matched routes on both servers."""

import logging
from dataclasses import dataclass
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("traceome.access")
_PRIVATE_BRIDGE = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")


def is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ip_address(cleaned).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class WebIngress:
    """The upstream proxy or isolated bridge authenticates the single browser operator."""

    peers: tuple[IPv4Network | IPv6Network, ...]

    @classmethod
    def for_bind(cls, host: str, trusted: str | None) -> "WebIngress":
        if not trusted:
            if not is_loopback_host(host):
                raise ValueError(
                    "Binding the browser outside loopback requires --trusted-ingress and an authenticated upstream."
                )
            return cls(())
        try:
            peers = tuple(
                ip_network(value)
                for value in (_PRIVATE_BRIDGE if trusted == "private-bridge" else (trusted,))
            )
        except ValueError as exc:
            raise ValueError("Use an IP address or network for --trusted-ingress.") from exc
        if any(network.prefixlen == 0 for network in peers):
            raise ValueError("--trusted-ingress must identify a specific proxy or bridge.")
        return cls(peers)

    def accepts(self, scope: Scope) -> bool:
        headers = Headers(scope=scope)
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        if (
            not scope.get("client")
            or not host
            or headers.get("sec-fetch-site") in ("cross-site", "same-site")
        ):
            return False
        try:
            peer = ip_address(scope["client"][0])
            if self.peers:
                if not any(peer in network for network in self.peers):
                    return False
            elif not (peer.is_loopback and is_loopback_host(urlsplit("//" + host).hostname or "")):
                return False
            if origin:
                source = urlsplit(origin)
                return source.scheme in ("http", "https") and source.netloc.lower() == host
            return scope["type"] != "websocket"
        except ValueError:
            return False


class Listener:
    def __init__(self, app: ASGIApp, *, web: WebIngress | None = None) -> None:
        self.app = app
        self.web = web

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if self.web and not self.web.accepts(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("Browser access refused.", status_code=403)(
                    scope, receive, send
                )
            return

        async def deliver(message: Message) -> None:
            if message["type"] == "http.response.start":
                route = getattr(scope.get("route"), "path", "unmatched")
                logger.info("%s %s %s", scope["method"], route, message["status"])
            await send(message)

        await self.app(scope, receive, deliver)
