"""Which requests may reach which routes.

Port 8000 is published to the internet so the field devices can upload: their SIM800/SIM868
modems speak plain HTTP to a fixed address, and since 2026-11-23 the university border rule
accepts that port from any source address (the devices' carriers in Sri Lanka are not known in
advance). Everything else this server offers (annotation, the thermal viewer, dataset export,
training, model promotion, the processing switch) was written for a private network and has no
login. Those routes are therefore answered only for requests that come from this host itself,
which is where the documented access path, an SSH tunnel to sentinel-compute, arrives.

Deciding "from this host" inside the container:

- The app sees the socket peer. Docker publishes the port with iptables DNAT, which keeps an
  outside client's real address (the logs show scanners at public IPs), while a connection made
  on the host, by curl or through `ssh -L 8000:localhost:8000`, reaches the container from the
  bridge gateway (172.18.0.1 on this deployment). That gateway is read from the container's
  default route, so it follows whatever network Compose creates.
- A request carrying a forwarding header is never treated as local. The ngrok agent runs on the
  host too, so its traffic also arrives from the gateway, but it adds X-Forwarded-For. Without
  this check, the ngrok URL would open every browser route to the internet.
- The host has no global IPv6 address, so Docker's userland proxy (which would hide IPv6
  clients behind the gateway address) never carries outside traffic here. If that changes, this
  check needs revisiting.

The public routes are listed exactly, not by prefix, so no path a client invents can borrow a
public route's exemption.
"""

import ipaddress
import logging
from pathlib import Path

# What the field devices need, plus two endpoints that hold no project data: the health probe
# and the static SMS command builder the field team opens on a phone.
PUBLIC_PATHS = frozenset({
    "/upload",
    "/health",
    "/config-help",
    "/client-update/manifest",
    "/client-update/bundle",
})

# Headers a proxy or tunnel adds. Their presence means the socket peer is not the real client.
_FORWARDING_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip")

DENIED_MESSAGE = (
    "This page is only available on sentinel-compute itself. Open it through the SSH tunnel:\n"
    "  ssh -N -L 8000:localhost:8000 <user>@sentinel-compute\n"
    "then browse to http://localhost:8000\n"
)


def _default_gateway() -> str | None:
    """The IPv4 default gateway from /proc/net/route, or None outside Linux. In a Docker
    container this is the host's address on the bridge network. The file stores the address as
    little-endian hex (192.168.0.1 is 0100A8C0)."""
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 2 and fields[1] == "00000000":
                return str(ipaddress.IPv4Address(int(fields[2], 16).to_bytes(4, "little")))
    except (OSError, ValueError):
        pass
    return None


class BrowserAccess:
    """Decides whether a request may use the browser routes."""

    def __init__(self, extra_addresses: str = ""):
        self.gateway = _default_gateway()
        self.extra = set()
        for item in extra_addresses.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                self.extra.add(ipaddress.ip_address(item))
            except ValueError:
                logging.warning(f"Ignoring invalid address in UI_ALLOWED_ADDRESSES: {item!r}")

    def describe(self) -> str:
        parts = ["loopback"]
        if self.gateway:
            parts.append(f"the Docker host ({self.gateway})")
        parts += [str(a) for a in sorted(self.extra, key=str)]
        return ", ".join(parts)

    def allows(self, path: str, client_host: str | None, headers) -> bool:
        if path in PUBLIC_PATHS:
            return True
        if any(h in headers for h in _FORWARDING_HEADERS):
            return False
        try:
            ip = ipaddress.ip_address(client_host or "")
        except ValueError:
            return False
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if ip.is_loopback or ip in self.extra:
            return True
        return self.gateway is not None and str(ip) == self.gateway
