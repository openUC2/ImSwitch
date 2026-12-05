"""
SiLa2Manager for OpenUC2 ImSwitch.

Runs the SiLA 2 server (UniteLabs CDK ``Connector``) in a daemon thread with its own
asyncio event loop. Configuration comes from the setup JSON block ``sila2`` (SiLA2Info).
"""

import asyncio
import ipaddress
import json
import logging
import pathlib
import socket
import threading
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional, Tuple

from imswitch.imcommon.model import dirtools, initLogger
from imswitch.imcontrol.model import workcell_lock

try:
    import structlog
    from unitelabs.cdk import Connector
    from unitelabs.cdk.config import ConnectorBaseConfig, SiLAServerConfig, CloudServerConfig
    from unitelabs.cdk.config.connector_base_config import CloudServersConfig, DiscoveryConfig
    HAS_SILA2 = True
    IMPORT_ERROR = ""
except ImportError as error:  # also a dependency of unitelabs-cdk that is missing
    Connector = None
    HAS_SILA2 = False
    IMPORT_ERROR = f"{type(error).__name__}: {error}"

SERVER_TYPE = "Microscope"
UUID_NAMESPACE = uuid.UUID("6f1b4c59-3d0e-4d3f-9a59-0c2a1b6e5e11")  # openUC2 ImSwitch SiLA servers


def lan_addresses() -> List[str]:
    """IPv4 addresses of this computer's network interfaces, without loopback and
    link-local ones: where a SiLA client on another computer can reach the server."""
    import psutil
    found = set()
    for addresses in psutil.net_if_addrs().values():
        for a in addresses:
            if a.family == socket.AF_INET:
                ip = ipaddress.ip_address(a.address)
                if not (ip.is_loopback or ip.is_link_local):
                    found.add(a.address)
    return sorted(found)


def cloud_target(endpoint: str, port: int) -> Tuple[str, int]:
    """Host and port of a cloud endpoint given as a host name, host:port or URL. gRPC takes
    host:port only: with "https://<host>/" the channel never connects and reports nothing."""
    parsed = urllib.parse.urlsplit(endpoint.strip() if "//" in endpoint
                                   else f"//{endpoint.strip()}")
    return parsed.hostname or endpoint.strip(), parsed.port or port


CLOUD_CHECK_S = 30  # warn when the cloud connection is not up this long after the start
HOUSEKEEPING_S = 10  # expired binaries, prepared files, evictable runs


class _ToImSwitchLog(logging.Handler):
    """The SiLA library logs (cloud connection attempts, reconnects, refusals) on the standard
    'sila' loggers, which ImSwitch does not print; this passes them to the manager's log."""

    def __init__(self, logger):
        super().__init__(logging.INFO)
        self._logger = logger

    def emit(self, record):
        self._logger.log(record.levelno, f"[{record.name}] {record.getMessage()}")


def stable_server_uuid(port: int) -> str:
    """One UUID per instrument: the same host and port always give the same UUID, so a
    workcell that registered the microscope finds it again after a restart."""
    return str(uuid.uuid5(UUID_NAMESPACE, f"{socket.gethostname()}:{port}"))


def _one_line_refusals(logger, method, event: dict) -> dict:
    """A refusal the client is told about (defined error, validation error) needs no
    traceback; rendering one took 0.1-0.3 s per refused call."""
    if str(event.get("event", "")).startswith(("Defined error", "SiLAError during")):
        error = event.pop("exc_info", None)
        if isinstance(error, BaseException):
            event["error"] = f"{type(error).__name__}: {error}"
    return event


def _configure_cdk_logging() -> None:
    """INFO and up (the CDK logs every feature definition at debug), refusals on one line,
    plain tracebacks for real errors."""
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            _one_line_refusals,
            structlog.dev.ConsoleRenderer(colors=False,
                                          exception_formatter=structlog.dev.plain_traceback),
        ],
    )


class SiLa2Manager:
    """Manager for the SiLA2 server integration in ImSwitch."""

    def __init__(self, setupInfo, listed: bool = True):
        self.__logger = initLogger(self)
        self._info = setupInfo
        self.listed = listed          # "SiLa2" in the setup's availableWidgets: the on switch
        self._connector: Optional[Any] = None
        self._features: List[Any] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server_thread: Optional[threading.Thread] = None
        self._running = False
        self._stopping = False
        self._error = ""
        self.on_ready = None          # callable(connector) on the server loop once it serves
        self.housekeeping = None      # callable() every HOUSEKEEPING_S on the server loop

        if not HAS_SILA2:
            self.__logger.warning(f"SiLA2 disabled: unitelabs-cdk does not import ({IMPORT_ERROR})")
        elif setupInfo is None:
            self.__logger.info("No 'sila2' block in the setup – SiLA2 disabled")

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def is_enabled(self) -> bool:
        return (HAS_SILA2 and self.listed and self._info is not None
                and bool(self._info.enabled))

    def set_info(self, info, listed: bool) -> None:
        """New settings (SiLA settings panel); they apply at the next start_server()."""
        self._info, self.listed = info, listed

    @property
    def server_uuid(self) -> str:
        return self._info.serverUUID or stable_server_uuid(self._info.serverPort)

    @property
    def info(self):
        """The setup's sila2 block (SiLA2Info), or None."""
        return self._info

    def get_config(self) -> Dict[str, Any]:
        """Configuration as reported by getSiLA2Status (no key material)."""
        if self._info is None:
            return {"enabled": False}
        i = self._info
        return {
            "enabled": bool(i.enabled), "name": i.serverName, "uuid": self.server_uuid,
            "host": i.serverHost, "port": i.serverPort, "tls": i.tls,
            "discovery": i.discovery, "cloudEndpoint": i.cloudEndpoint,
            "handoverPositionName": i.handoverPositionName,
        }

    def _connector_config(self):
        i = self._info
        sila_server = SiLAServerConfig(
            hostname=i.serverHost, port=i.serverPort, uuid=self.server_uuid,
            name=i.serverName, type=SERVER_TYPE, description=i.serverDescription,
            version=i.serverVersion, vendor_url=i.vendorUrl, tls=i.tls,
            certificate_chain=i.certificateChain, private_key=i.privateKey,
        )
        cloud = self._saved_cloud_servers()
        if i.cloudEndpoint:
            host, port = cloud_target(i.cloudEndpoint, i.cloudPort)
            if host != i.cloudEndpoint:
                self.__logger.warning(f"sila2.cloudEndpoint should be a host name: using "
                                      f"'{host}' port {port} from '{i.cloudEndpoint}'")
            if not any(e.hostname == host for e in cloud.endpoints):
                cloud.endpoints.append(CloudServerConfig(
                    name="setup", hostname=host, port=port, tls=True))
                cloud.enabled = True
        config = ConnectorBaseConfig(sila_server=sila_server, cloud_servers=cloud)
        # Without interfaces the library announces 127.0.0.1 for a server on 0.0.0.0, and
        # clients on other computers (UniteLabs GroundControl) then connect to themselves.
        # With interfaces it announces each interface's own address through that interface.
        config.discovery = DiscoveryConfig(network_interfaces=lan_addresses()) if i.discovery \
            else None
        # The Connection Configuration Service saves server-initiated connections (e.g. to a
        # cloud) with config.dump(); without a file it fails with NeverLoadedConfig.
        config._source_path = self._connections_file()
        return config

    @staticmethod
    def _connections_file() -> pathlib.Path:
        return pathlib.Path(dirtools.UserFileDirs.Config) / "sila2_connections.json"

    def _saved_cloud_servers(self):
        """Server-initiated connections a workcell set up earlier (ConnectSiLAClient with
        Persist), as the connector last saved them; none when there is no file."""
        path = self._connections_file()
        try:
            saved = json.loads(path.read_text()).get("cloud_servers") or {}
            return CloudServersConfig(**saved)
        except FileNotFoundError:
            return CloudServersConfig(enabled=False, endpoints=[])
        except Exception as e:
            self.__logger.warning(f"Ignoring {path}: {e}")
            return CloudServersConfig(enabled=False, endpoints=[])

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register_feature(self, feature) -> None:
        """Register a feature before ``start_server()``: a CDK ``sila.Feature`` or a feature
        parsed from its definition (``sila.framework.Feature`` with server handlers)."""
        self._features.append(feature)

    def set_error(self, message: str) -> None:
        """A start-up refusal (e.g. an invalid sila2 setup value) for getSiLA2Status."""
        self._error = message

    def start_server(self) -> None:
        """Start the Connector in a daemon thread with its own event loop.

        CDK's ``run()`` installs signal handlers, which only works on the main thread, so
        the thread calls ``Connector.start()`` directly.
        """
        if not self.is_enabled():
            self.__logger.info("SiLA2 server not started (disabled)")
            return
        if self._server_thread is not None and self._server_thread.is_alive():
            self.__logger.warning("SiLA2 server is already running")
            return
        self._stopping = False
        self._server_thread = threading.Thread(
            target=self._run_server_loop, daemon=True, name="SiLA2Server")
        self._server_thread.start()

    def _run_server_loop(self) -> None:
        # Everything this thread runs acts for the workcell: the workcell lock lets it through.
        workcell_lock.sila_call.set(True)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_connector())
            loop.run_forever()
        except Exception as e:
            self._error = str(e)
            self.__logger.error(f"SiLA2 server error: {e}")
        finally:
            self._running = False
            self._connector = None
            loop.close()
            self.__logger.info("SiLA2 server stopped")

    async def _start_connector(self) -> None:
        if not structlog.is_configured():
            _configure_cdk_logging()
        sila_log = logging.getLogger("sila")
        if not any(isinstance(h, _ToImSwitchLog) for h in sila_log.handlers):
            sila_log.addHandler(_ToImSwitchLog(self.__logger))
            sila_log.setLevel(logging.INFO)
        from unitelabs.cdk import sila as cdk_sila
        app = Connector(self._connector_config())
        for feature in self._features:
            if isinstance(feature, cdk_sila.Feature):
                app.register(feature)
            else:   # parsed from fdl/: the contract served unchanged
                app.sila_server.register_feature(feature)
        self._connector = app
        # start() keeps running while the cloud connection retries; the local server is
        # up as soon as wait_for_ready() returns.
        task = asyncio.get_running_loop().create_task(app.start())
        task.add_done_callback(self._on_start_done)
        await app.wait_for_ready()
        self._running = True
        if self.on_ready is not None:
            self.on_ready(app)
        asyncio.get_running_loop().create_task(self._housekeeping())
        i = self._info
        self.__logger.info(f"SiLA2 server '{i.serverName}' {self.server_uuid} on "
                           f"{i.serverHost}:{i.serverPort} (tls={i.tls}, "
                           f"discovery={i.discovery}, cloud={i.cloudEndpoint or 'off'})")
        if app.config.cloud_servers.enabled and app.cloud_servers:
            asyncio.get_running_loop().call_later(CLOUD_CHECK_S, self._check_cloud)

    async def _housekeeping(self) -> None:
        while not self._stopping:
            await asyncio.sleep(HOUSEKEEPING_S)
            if self.housekeeping is not None:
                try:
                    await asyncio.to_thread(self.housekeeping)
                except Exception as e:
                    self.__logger.warning(f"SiLA2 housekeeping: {e}")

    def cloud_status(self) -> List[Dict[str, Any]]:
        """Each cloud connection: name, target (host:port) and whether it is up."""
        app = self._connector
        if app is None:
            return []
        return [{"name": name, "target": f"{s._config.hostname}:{s._config.port}",
                 "connected": bool(getattr(s, "_connected", False))}
                for name, s in app.cloud_servers.items()]

    def _check_cloud(self) -> None:
        """Runs on the server loop: a cloud connection that is not up names its channel state
        (TRANSIENT_FAILURE: host not reachable, wrong name, TLS refused; READY but not
        connected: the host answers but is not a SiLA cloud endpoint)."""
        app = self._connector
        if app is None or self._stopping:
            return
        for c in self.cloud_status():
            if c["connected"]:
                continue
            channel = getattr(app.cloud_servers[c["name"]], "_channel", None)
            state = channel.get_state().name if channel is not None else "no channel"
            self.__logger.warning(f"SiLA2 cloud '{c['name']}' ({c['target']}) not connected "
                                  f"{CLOUD_CHECK_S} s after the start, channel {state}")

    def _on_start_done(self, task) -> None:
        error = None if task.cancelled() else task.exception()  # read, or asyncio prints it
        # stop() closes the cloud channel under the still-running start(), which then ends
        # with "Channel is closed": that is the shutdown, not an error.
        if error is not None and not self._stopping:
            self._error = str(error)
            self.__logger.error(f"SiLA2 connector: {error}")

    def call_soon(self, fn, *args) -> None:
        """Run fn(*args) on the server's event loop (thread-safe); no-op when it is not running."""
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(fn, *args)

    def is_running(self) -> bool:
        return self._running

    def last_error(self) -> str:
        return self._error

    def stop_server(self) -> None:
        """Stop the Connector (graceful, 5 s) and the event loop."""
        loop, app = self._loop, self._connector
        if loop is None or not loop.is_running():
            return
        self._stopping = True
        if app is not None:
            try:
                asyncio.run_coroutine_threadsafe(app.stop(), loop).result(timeout=10)
            except Exception as e:
                self.__logger.warning(f"SiLA2 stop: {e}")
        loop.call_soon_threadsafe(loop.stop)
        self._running = False
        thread = self._server_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10)      # the port is free again for a restart
        self._features = []

    def shutdown(self) -> None:
        self.stop_server()
