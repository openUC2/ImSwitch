"""Find other ImSwitch servers in this server's subnets (an Angry-IP-style sweep).

Every host of each local IPv4 network (at most the /24 around our own address) is
tried on port 80 (Caddy on the Pi / Docker) and 8001 (plain ImSwitch). An open port
counts when GET /imswitch/api/version answers with a version. No ImSwitch imports.
"""
import http.client
import ipaddress
import json
import re
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor

import psutil

PORTS = (80, 8001)
HTTP_TIMEOUT_S = 1.5  # only for hosts whose port is open
_SKIP_IFACES = ("lo", "docker", "br-", "veth", "utun", "awdl", "llw")
_NO_VERIFY = ssl._create_unverified_context()  # instances use a self-signed certificate


def local_networks():
    """IPv4 networks of the interfaces that are up, each cut to the /24 around us."""
    stats = psutil.net_if_stats()
    nets = set()
    for name, addrs in psutil.net_if_addrs().items():
        if name.startswith(_SKIP_IFACES) or not getattr(stats.get(name), "isup", False):
            continue
        for a in addrs:
            if a.family != socket.AF_INET or not a.netmask or a.address.startswith("127."):
                continue
            net = ipaddress.IPv4Network(f"{a.address}/{a.netmask}", strict=False)
            if net.prefixlen < 24:  # ponytail: a /16 would be 65k probes; widen if asked
                net = ipaddress.IPv4Network(f"{a.address}/24", strict=False)
            nets.add(net)
    return sorted(nets)


def _get_json(scheme, host, port, path):
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=HTTP_TIMEOUT_S, context=_NO_VERIFY)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=HTTP_TIMEOUT_S)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        data = json.loads(resp.read(4096)) if resp.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        data = None
    finally:
        conn.close()
    return data if isinstance(data, dict) else {}


def probe(host, port, timeout=0.4):
    """{url, host, port, version, hostname} if ImSwitch answers on host:port, else None."""
    try:
        socket.create_connection((host, port), timeout).close()
    except OSError:
        return None
    for scheme in ("https", "http") if port == 8001 else ("http", "https"):
        version = _get_json(scheme, host, port, "/imswitch/api/version").get("version")
        if version is not None:
            hostname = _get_json(scheme, host, port, "/imswitch/api/hostname").get("hostname")
            if hostname is None or re.fullmatch(r"[0-9a-f]{12}", hostname):  # Docker container id
                try:
                    hostname = socket.gethostbyaddr(host)[0]
                except OSError:
                    pass
            return {"url": f"{scheme}://{host}", "host": host, "port": port,
                    "version": version, "hostname": hostname}
    return None


def scan(timeout=0.4, workers=128):
    """Probe every host:port of the local networks; returns the networks and what answered."""
    nets = local_networks()
    targets = [(str(ip), port) for net in nets for ip in net.hosts() for port in PORTS]
    with ThreadPoolExecutor(workers) as pool:
        found = pool.map(lambda t: probe(*t, timeout), targets)
    return {"networks": [str(n) for n in nets], "instances": [f for f in found if f]}
