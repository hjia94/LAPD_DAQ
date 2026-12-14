"""motor_web --config FILE [--config FILE ...]: the browser page of the motor IOC(s); people watch and move a probe.

    python -m epics_ioc.motor_web --config /etc/diag-ioc/motor.toml

Each FILE is a motor IOC's own config (epics_ioc/deploy/motor.toml.example): it names the drive (probe port and side)
and its PV prefix. Serves 127.0.0.1:8082 (MOTOR_WEB_HOST, MOTOR_WEB_PORT); the lab opens it through nginx.

- The page never talks to a drive: it reads and writes the IOC's PVs over CA, so the IOC's checks apply to it as to
  every other client. CA, not PVA: the IOC's access file lets this machine write, and CA's host check is the tested one.
- Each page first chooses the probe port and side; only then are its controls live.
- Any page may move, STOP, Set zero, Clear alarm and set the speed (rev/s, at rest). A move while the probe moves
  needs a confirmation from that page ("probe is moving; change its destination?"). STOP is never refused, rate-limited or queued behind another write.
- Every page shows what the last command from any page was, and from which address.
- Limits as on the interferometer and pressure pages: 20 viewers, 3 pages per address. A WebSocket from a page served
  by another site (its Origin) is refused, so a web page elsewhere cannot drive the motor through a lab browser.
- One shared passphrase guards everything: without it a browser gets only the passphrase box (no position, no status,
  no WebSocket). The passphrase file (MOTOR_WEB_PASSPHRASE_FILE, default /etc/diag-ioc/motor-web.passphrase) holds only
  its scrypt hash and stays on the host. `motor_web --set-passphrase` writes it; the page notices within seconds and
  every browser types the new one. A login lasts 7 days in that browser (a cookie, not the address); a page restart
  also ends every login.

    python -m epics_ioc.motor_web --set-passphrase   # as root; asks twice

Needs pyepics (bapsf_epics_core's clients extra), fastapi, uvicorn and websockets.
"""
import argparse
import asyncio
import collections
import concurrent.futures
import contextlib
import dataclasses
import getpass
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import socket
import sys
import time
import types
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from diag_ioc.host import load_config
from diag_ioc.outage import LOG_FORMAT

log = logging.getLogger(__name__)

FACTORY = "epics_ioc.motor_ioc:MotorModule"
STATIC_DIR = Path(__file__).resolve().parent / "motor_web_static"
STATUS_PERIOD_S = 1.0  # a status frame at least this often; also how soon a socket notices its browser left
SEND_DELAY_S = 0.05  # changes that arrive together go out in one frame
PUT_TIMEOUT_S = 5.0
STOP_TIMEOUT_S = 5  # for open sockets at exit

# Limits, the interferometer and pressure pages'.
MAX_VIEWERS = 20
MAX_VIEWERS_PER_ADDRESS = 3
TRY_AGAIN_LATER = 1013  # WebSocket close code for a refused socket
POLICY_VIOLATION = 1008  # WebSocket close code for a socket from another site
MAX_CONNECTIONS = 4 * MAX_VIEWERS
KEEP_ALIVE_S = 30
SEND_TIMEOUT_S = 30.0
TCP_USER_TIMEOUT_S = 90
WS_MAX_SIZE = 4096  # bytes of an incoming WebSocket message: one command
PING_INTERVAL_S = 30.0
PING_TIMEOUT_S = 60.0
COMMAND_RATE_PER_S = 5.0  # commands per address, STOP excepted
COMMAND_BURST = 10
MAX_PENDING_COMMANDS = 8  # per page, STOP excepted (STOP has its own put thread)
BUSY = json.dumps({"kind": "result", "id": None, "ok": False, "message": "too many commands waiting; wait a moment"})
LOG_LINES_PER_MIN = 30

# The login: one shared passphrase (README, "The page").
PASSPHRASE_FILE = "/etc/diag-ioc/motor-web.passphrase"  # MOTOR_WEB_PASSPHRASE_FILE
PASSPHRASE_MIN_LENGTH = 8
PASSPHRASE_CHECK_S = 2.0  # how often the page looks for a changed passphrase file
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}  # about 16 MB and 50 ms per check
SESSION_COOKIE = "motor_web_session"
SESSION_S = 7 * 24 * 3600  # a login lasts this long in the browser
MAX_SESSIONS = 200  # the oldest goes first
LOGIN_RATE_PER_S = 5 / 60  # login attempts per address: 5 a minute
LOGIN_BURST = 5
MAX_LOGIN_BODY = 1024  # bytes of the login form
LOGGED_OUT = 4401  # WebSocket close code: not (or no longer) logged in; the page reloads into the login box

# The PVs each page shows, after the drive's prefix. Text ones are read as text.
NUMBERS = ("RBV", "DRIVE_RBV", "DMOV", "MOVN", "TARGET", "POS_LOST", "POS_MISMATCH", "ENABLED", "ALARM_CODE", "LIM_CW",
           "LIM_CCW", "CONNECTED", "STOP_PENDING", "ZERO_TIME", "ZERO_FROM", "SPEED", "VELO", "SPEED_SET", "SPEED_DEFAULT",
           "SPEED_MIN", "SPEED_MAX", "POWER_CYCLED", "POWER_CYCLE_TIME", "RESTORED", "CM_PER_TURN", "SLIP", "STAT:STALE")
TEXTS = ("STATUS", "ALARM", "ERROR")
COMMANDS = {"move": "VAL", "stop": "STOP", "zero": "SET_ZERO", "clear": "CLEAR_ALARM", "speed": "SPEED_SET"}


#===================================================================================================================================================
# Configuration

@dataclasses.dataclass(frozen=True)
class Drive:
    key: str  # "P29:WEST45"
    probe: str
    side: str
    prefix: str


def load_drives(paths):
    """{key: Drive} from motor IOC config files; ValueError names a file that has no motor module, or a drive twice."""
    from epics_ioc.motor_ioc import parse_options

    drives = {}
    for path in paths:
        config = load_config(path)
        modules = [m for m in config.modules if m.factory == FACTORY]
        if not modules:
            raise ValueError(f"{path}: no [[module]] with factory {FACTORY!r}")
        for module in modules:
            options = dict(module.options)
            if "<" in str(options.get("address", "")):
                options["address"] = "unused"  # the page never uses the drive's address; the IOC refuses a placeholder
            parsed = parse_options(options)
            drive = Drive(f"{parsed.probe}:{parsed.side}", parsed.probe, parsed.side, module.prefix)
            if drive.key in drives:
                raise ValueError(f"{path}: drive {drive.key} is in two configs")
            drives[drive.key] = drive
    return drives


def page_info(drives):
    """Sent once (api/info): the drives a page can choose."""
    return {"drives": [{"key": d.key, "probe": d.probe, "side": d.side, "prefix": d.prefix} for d in drives.values()],
            "status_period_s": STATUS_PERIOD_S}


def _number(value):
    """JSON has no NaN or infinity."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


#===================================================================================================================================================
# The login: one passphrase, its hash in a host file; sessions in memory

def hash_passphrase(passphrase, salt=None):
    """'scrypt$<n>$<r>$<p>$<salt hex>$<hash hex>', the passphrase file's one line."""
    salt = os.urandom(16) if salt is None else salt
    digest = hashlib.scrypt(passphrase.encode(), salt=salt, dklen=32, **SCRYPT)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${digest.hex()}"


def check_passphrase(passphrase, line):
    """True if passphrase matches the file's line. A malformed line matches nothing."""
    try:
        kind, n, r, p, salt, digest = line.split("$")
        if kind != "scrypt":
            return False
        found = hashlib.scrypt(passphrase.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(found, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


class PassphraseFile:
    """The passphrase file's line, read again whenever the file changes (a new passphrase replaces the file)."""

    def __init__(self, path):
        self.path = Path(path)
        self.line = None
        self._stamp = False  # never read
        self.refresh()

    def _stat(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_ino, st.st_size, st.st_mtime_ns)

    def refresh(self):
        """True if the file changed since the last look (after the first)."""
        stamp = self._stat()
        if stamp == self._stamp:
            return False
        first, self._stamp = self._stamp is False, stamp
        try:
            line = self.path.read_text().strip()
        except OSError as e:
            line, why = None, f"{type(e).__name__}: {e.strerror or e}"
        else:
            why = None if line.startswith("scrypt$") and line.count("$") == 5 else "not a passphrase file"
            line = None if why else line
        self.line = line
        if why:
            log.error("passphrase file %s: %s; nobody can log in until `motor_web --set-passphrase`", self.path, why)
        elif not first:
            log.info("passphrase file %s changed", self.path)
        return not first


class Sessions:
    """Logged-in browsers: a random token (the cookie) and when it ends."""

    def __init__(self, clock=time.time):
        self._clock = clock
        self._ends = {}

    def new(self):
        now = self._clock()
        self._ends = {t: end for t, end in self._ends.items() if end > now}
        while len(self._ends) >= MAX_SESSIONS:
            del self._ends[min(self._ends, key=self._ends.get)]
        token = secrets.token_urlsafe(32)
        self._ends[token] = now + SESSION_S
        return token

    def valid(self, token):
        return token is not None and self._ends.get(token, 0) > self._clock()

    def drop(self, token):
        self._ends.pop(token, None)

    def clear(self):
        count = len(self._ends)
        self._ends.clear()
        return count


def set_passphrase(path):
    """`motor_web --set-passphrase`: ask for a new passphrase twice and save its hash; 0 when saved."""
    path = Path(path)
    passphrase = getpass.getpass("New passphrase: ")
    if len(passphrase) < PASSPHRASE_MIN_LENGTH:
        print(f"motor_web: the passphrase needs at least {PASSPHRASE_MIN_LENGTH} characters; nothing changed", file=sys.stderr)
        return 2
    if getpass.getpass("Same again: ") != passphrase:
        print("motor_web: the two differ; nothing changed", file=sys.stderr)
        return 2
    new = path.with_name(path.name + ".new")
    try:
        fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
        with os.fdopen(fd, "w") as f:
            f.write(hash_passphrase(passphrase) + "\n")
            f.flush()
            os.fsync(f.fileno())
        existed = path.exists()
        if existed:  # keep the old file's owner and mode (root:diag-ioc 0640)
            st = path.stat()
            os.chmod(new, st.st_mode & 0o777)
            with contextlib.suppress(PermissionError):
                os.chown(new, st.st_uid, st.st_gid)
        os.replace(new, path)
    except OSError as e:
        print(f"motor_web: {path}: {e}", file=sys.stderr)
        return 1
    print(f"Saved in {path}. Open pages log out within {PASSPHRASE_CHECK_S:.0f} s; everyone logs in with the new passphrase.")
    if not existed:
        print(f"New file: let the page's account read it, e.g. chown root:diag-ioc {path}")
    return 0


#===================================================================================================================================================
# The values: event loop only, so no lock

class Hub:
    """The newest value of every PV, the last command, and the viewers."""

    def __init__(self, drives, clock=time.time):
        self.drives = drives
        self.values = {key: {} for key in drives}  # {drive key: {suffix: {"v": value, "sev": severity}}}
        self.linked = {key: False for key in drives}  # CA connection to the drive's CONNECTED PV: the IOC is reachable
        self.last_command = {key: None for key in drives}  # {"what", "by", "at", "ok"}
        self.viewers = collections.Counter()
        self._clock = clock
        self._changed = asyncio.Event()

    @contextlib.contextmanager
    def admitted(self, address):
        if self.viewers.total() >= MAX_VIEWERS:
            yield f"the page already has {MAX_VIEWERS} viewers; try again later"
        elif self.viewers[address] >= MAX_VIEWERS_PER_ADDRESS:
            yield f"{MAX_VIEWERS_PER_ADDRESS} pages are already open from this address; try again later"
        else:
            self.viewers[address] += 1
            try:
                yield None
            finally:
                self.viewers -= collections.Counter([address])

    def set_value(self, key, suffix, value, severity, stamp=None):
        self.values[key][suffix] = {"v": value, "sev": severity, "t": stamp}  # t: the record's time stamp (Unix s)
        self._notify()

    def set_linked(self, key, linked):
        self.linked[key] = linked
        self._notify()

    def command(self, key, what, by, ok):
        self.last_command[key] = {"what": what, "by": by, "at": self._clock(), "ok": ok}
        self._notify()

    def value(self, key, suffix):
        entry = self.values[key].get(suffix)
        return None if entry is None else entry["v"]

    def moving(self, key):
        return self.value(key, "DMOV") == 0 or self.value(key, "MOVN") == 1

    def _notify(self):
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    async def wait_change(self, timeout):
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._changed.wait(), timeout)

    def status(self):
        return json.dumps({"kind": "status", "now": self._clock(), "drives": {
            key: {"linked": self.linked[key], "pv": self.values[key], "last_command": self.last_command[key]}
            for key in self.drives}}, allow_nan=False, separators=(",", ":"))


#===================================================================================================================================================
# CA: pyepics monitors in, puts out

class Channels:
    """pyepics PVs of every drive. Callbacks come on CA threads and only hand values to the event loop. Puts run on two
    threads: one for STOP alone, so a STOP never waits behind another write."""

    def __init__(self, drives, loop, hub):
        import epics  # bapsf_epics_core's clients extra; EPICS_CA_* from the environment

        self._epics = epics
        self.loop, self.hub = loop, hub
        self._pvs = {}
        epics.ca.use_initial_context()  # pyepics' one context (made on first use); every CA thread here attaches to it
        self._writer = concurrent.futures.ThreadPoolExecutor(1, "motor_web put", initializer=epics.ca.use_initial_context)
        self._stopper = concurrent.futures.ThreadPoolExecutor(1, "motor_web stop", initializer=epics.ca.use_initial_context)
        for key, drive in drives.items():
            for suffix in NUMBERS + TEXTS:
                self._pvs[(key, suffix)] = epics.PV(
                    f"{drive.prefix}:{suffix}", auto_monitor=True, form="time",
                    callback=self._callback(key, suffix, suffix in TEXTS),
                    connection_callback=self._connection(key) if suffix == "CONNECTED" else None)
            for suffix in COMMANDS.values():
                self._pvs[(key, suffix)] = epics.PV(f"{drive.prefix}:{suffix}")
        log.info("monitoring %d PVs of %s", len(self._pvs), ", ".join(drives))

    def _callback(self, key, suffix, text):
        def on_update(value=None, char_value=None, severity=None, timestamp=None, **kw):
            value = char_value if text else _number(value)
            self.loop.call_soon_threadsafe(self.hub.set_value, key, suffix, value, severity, _number(timestamp))
        return on_update

    def _connection(self, key):
        def on_connection(conn=None, **kw):
            self.loop.call_soon_threadsafe(self.hub.set_linked, key, bool(conn))
        return on_connection

    async def put(self, key, suffix, value):
        """True if the IOC took the write (a refusal for cause still completes: the IOC's ERROR says why)."""
        pv = self._pvs[(key, suffix)]
        pool = self._stopper if suffix == "STOP" else self._writer
        result = await self.loop.run_in_executor(pool, lambda: pv.put(value, wait=True, timeout=PUT_TIMEOUT_S))
        return result == 1

    def close(self):
        for pool in (self._writer, self._stopper):
            pool.shutdown(wait=False, cancel_futures=True)
        for pv in self._pvs.values():
            pv.clear_callbacks()
            pv.disconnect()


#===================================================================================================================================================
# Commands from a page

async def handle_command(message, address, hub, channels, limiter):
    """One command from a page -> the reply frame for that page (dict). Never raises for bad input."""
    try:
        command = json.loads(message)
        cid, key, cmd = command.get("id"), command.get("drive"), command.get("cmd")
    except (ValueError, AttributeError):
        return {"kind": "result", "id": None, "ok": False, "message": "not a command"}
    reply = {"kind": "result", "id": cid}
    if key not in hub.drives or cmd not in COMMANDS:
        return dict(reply, ok=False, message="unknown drive or command")
    if cmd != "stop" and not limiter.allow(address):
        return dict(reply, ok=False, message="too many commands from this address; wait a moment")
    if not hub.linked[key]:
        return dict(reply, ok=False, message="the IOC cannot be reached")
    if cmd == "move":
        value = _number(command.get("value"))
        if value is None:
            return dict(reply, ok=False, message="the destination must be a number")
        if hub.moving(key) and command.get("confirm") is not True:
            target = hub.value(key, "TARGET")
            where = f" to {target:.3f} cm" if target is not None else ""
            return {"kind": "confirm", "id": cid, "drive": key, "value": value,
                    "message": f"The probe is moving{where}. Change its destination to {value:.3f} cm?"}
        what, put_value = f"move to {value:.3f} cm", value
    elif cmd == "speed":  # rev/s; the IOC checks it (lowest speed, at rest) and ERROR says why not
        value = _number(command.get("value"))
        if value is None:
            return dict(reply, ok=False, message="the speed must be a number (rev/s)")
        if hub.moving(key):
            return dict(reply, ok=False, message="the speed can only be changed at rest")
        what, put_value = f"speed {value:.3f} rev/s", value
    elif cmd == "zero":
        if hub.moving(key):
            return dict(reply, ok=False, message="Set zero is refused while the probe moves; STOP first")
        what, put_value = f"Set zero at {hub.value(key, 'RBV') or 0:.3f} cm", 1
    else:
        what, put_value = {"stop": "STOP", "clear": "Clear alarm"}[cmd], 1
    try:
        ok = await channels.put(key, COMMANDS[cmd], put_value)
    except Exception as e:
        log.warning("%s from %s for %s failed: %s: %s", what, address, key, type(e).__name__, e)
        ok = False
    log.info("%s from %s for %s%s", what, address, key, "" if ok else " (not taken)")
    hub.command(key, what, address, ok)
    return dict(reply, ok=ok, message="sent" if ok else "the IOC did not take the write")


#===================================================================================================================================================
# The server. RateLimiter, ThrottledLog, _timed_h11_protocol and server_settings are the pressure page's
# (bapsf_gaspuff pressure_web.py), themselves the interferometer page's; all can move to bapsf_epics_core.

class RateLimiter:
    def __init__(self, rate, burst):
        self.rate, self.burst = rate, burst
        self._buckets = {}

    def allow(self, key):
        now = time.monotonic()
        if len(self._buckets) > 1024:
            self._buckets = {k: b for k, b in self._buckets.items() if now - b[1] < self.burst / self.rate}
        tokens, last = self._buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        allowed = tokens >= 1
        self._buckets[key] = (tokens - allowed, now)
        return allowed


class ThrottledLog(logging.Filter):
    def __init__(self, per_minute, clock=time.monotonic):
        super().__init__()
        self.per_minute, self._clock = per_minute, clock
        self._start, self._passed, self._dropped = clock(), 0, 0

    def filter(self, record):
        if record.levelno >= logging.ERROR:
            return True
        now = self._clock()
        if now - self._start >= 60:
            if self._dropped:
                log.warning("%d lines of the %s log dropped in %.0f s", self._dropped, record.name, now - self._start)
            self._start, self._passed, self._dropped = now, 0, 0
        if self._passed < self.per_minute:
            self._passed += 1
            return True
        self._dropped += 1
        return False


_refused_log = log.getChild("refused")
_refused_log.addFilter(ThrottledLog(LOG_LINES_PER_MIN))


def _timed_h11_protocol():
    import h11
    from uvicorn.protocols.http.h11_impl import H11Protocol

    class TimedH11(H11Protocol):
        def connection_made(self, transport):
            super().connection_made(transport)
            if self.timeout_keep_alive_task is not None:
                self.timeout_keep_alive_task.cancel()
            self.timeout_keep_alive_task = self.loop.call_later(self.timeout_keep_alive, self.timeout_keep_alive_handler)
            sock = transport.get_extra_info("socket")
            if sock is not None and hasattr(socket, "TCP_USER_TIMEOUT"):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, int(TCP_USER_TIMEOUT_S * 1000))

        def data_received(self, data):
            self.conn.receive_data(data)
            self.handle_events()
            if self.conn.our_state is not h11.IDLE and self.timeout_keep_alive_task is not None:
                self.timeout_keep_alive_task.cancel()
                self.timeout_keep_alive_task = None

    return TimedH11


def server_settings(host, port):
    return dict(host=host, port=port, proxy_headers=True, forwarded_allow_ips="127.0.0.1",
                http=_timed_h11_protocol(), ws="websockets-sansio",
                ws_per_message_deflate=False, ws_max_size=WS_MAX_SIZE, ws_ping_interval=PING_INTERVAL_S,
                ws_ping_timeout=PING_TIMEOUT_S, limit_concurrency=MAX_CONNECTIONS, timeout_keep_alive=KEEP_ALIVE_S,
                lifespan="on", log_config=None, access_log=False, timeout_graceful_shutdown=STOP_TIMEOUT_S)


def _is_stop(message):
    with contextlib.suppress(ValueError, AttributeError):
        return json.loads(message).get("cmd") == "stop"
    return False


def _address(connection):
    return connection.client.host if connection.client else ""


def same_origin(headers):
    """True for a WebSocket opened by this site's own page (or by a program that sends no Origin)."""
    origin = headers.get("origin")
    if origin is None:
        return True
    return urlsplit(origin).netloc.lower() == (headers.get("host") or "").lower()


def create_app(drives, channels=Channels, clock=time.time, passphrase_file=None):
    """`channels(drives, loop, hub)` makes the CA side; tests may pass another. passphrase_file: MOTOR_WEB_PASSPHRASE_FILE or
    PASSPHRASE_FILE by default."""
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, RedirectResponse, Response

    info = json.dumps(page_info(drives), allow_nan=False)
    limiter = RateLimiter(COMMAND_RATE_PER_S, COMMAND_BURST)
    login_limiter = RateLimiter(LOGIN_RATE_PER_S, LOGIN_BURST)
    passphrase = PassphraseFile(passphrase_file or os.environ.get("MOTOR_WEB_PASSPHRASE_FILE") or PASSPHRASE_FILE)
    sessions = Sessions(clock)
    sockets = {}  # open WebSocket -> its session token, to close them all when the passphrase changes
    state = types.SimpleNamespace(hub=None, channels=None, sessions=sessions, passphrase=passphrase)

    async def watch_passphrase():
        """A new passphrase logs every browser out: sessions dropped, WebSockets closed (the page then shows the login)."""
        while True:
            await asyncio.sleep(PASSPHRASE_CHECK_S)
            if passphrase.refresh():
                log.info("passphrase changed: %d logins ended, %d pages closed", sessions.clear(), len(sockets))
                for websocket in list(sockets):
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(websocket.close(LOGGED_OUT, "the passphrase changed"), SEND_TIMEOUT_S)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state.hub = Hub(drives, clock)
        state.channels = channels(drives, asyncio.get_running_loop(), state.hub)
        watcher = asyncio.create_task(watch_passphrase())
        try:
            yield
        finally:
            watcher.cancel()
            state.channels.close()

    def logged_in(connection):
        return sessions.valid(connection.cookies.get(SESSION_COOKIE))

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)
    app.state.motor = state
    no_store = {"Cache-Control": "no-store"}  # one URL, two pages: the login box or the page

    @app.get("/")
    async def page(request: Request):
        return FileResponse(STATIC_DIR / ("index.html" if logged_in(request) else "login.html"), headers=no_store)

    @app.post("/login")
    async def login(request: Request):
        """The login box's form. Every answer is a redirect to the page (relative, so it works under nginx's prefix);
        ?e= tells the login box what went wrong."""
        address = _address(request)
        if not same_origin(request.headers):
            _refused_log.warning("login from %s refused: Origin %s", address, request.headers.get("origin"))
            return Response(status_code=403)
        if not login_limiter.allow(address):
            _refused_log.warning("login from %s refused: too many tries", address)
            return RedirectResponse("./?e=wait", 303)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_LOGIN_BODY:
                return Response(status_code=413)
        typed = parse_qs(body.decode("utf-8", "replace")).get("passphrase", [""])[0]
        line = passphrase.line
        ok = line is not None and await asyncio.get_running_loop().run_in_executor(None, check_passphrase, typed, line)
        if not ok:
            _refused_log.warning("login from %s refused: %s", address, "wrong passphrase" if line else "no passphrase set")
            return RedirectResponse("./?e=" + ("wrong" if line else "unset"), 303)
        log.info("login from %s", address)
        response = RedirectResponse("./", 303)
        # No Path: the browser keeps the cookie to this page's own path (/diagnostic/probes/ behind nginx).
        response.set_cookie(SESSION_COOKIE, sessions.new(), max_age=SESSION_S, path=None, httponly=True, samesite="strict")
        return response

    @app.get("/api/info")
    async def api_info(request: Request):
        if not logged_in(request):
            return Response(status_code=401, headers=no_store)
        return Response(info, media_type="application/json")

    @app.websocket("/ws")
    async def stream(websocket: WebSocket):
        hub, address = state.hub, _address(websocket)
        if not same_origin(websocket.headers):
            _refused_log.warning("/ws from %s refused: Origin %s", address, websocket.headers.get("origin"))
            await websocket.close(POLICY_VIOLATION, "opened from another site")
            return
        token = websocket.cookies.get(SESSION_COOKIE)
        if not sessions.valid(token):
            # Accepted, then closed with LOGGED_OUT: a socket refused before accept reaches the page only as 1006.
            _refused_log.info("/ws from %s refused: not logged in", address)
            with contextlib.suppress(WebSocketDisconnect, TimeoutError, RuntimeError):
                await asyncio.wait_for(websocket.accept(), SEND_TIMEOUT_S)
                await asyncio.wait_for(websocket.close(LOGGED_OUT, "log in first"), SEND_TIMEOUT_S)
            return
        with hub.admitted(address) as refusal, contextlib.suppress(WebSocketDisconnect, TimeoutError):
            await asyncio.wait_for(websocket.accept(), SEND_TIMEOUT_S)
            if refusal is not None:
                _refused_log.info("/ws from %s refused: %s", address, refusal)
                await asyncio.wait_for(websocket.close(TRY_AGAIN_LATER, refusal), SEND_TIMEOUT_S)
                return
            sockets[websocket] = token
            send_lock = asyncio.Lock()
            sender = asyncio.create_task(_send_status(websocket, hub, send_lock))
            commands = set()  # each command runs on its own, so a STOP never waits for this page's earlier write

            async def run(message):
                reply = await handle_command(message, address, hub, state.channels, limiter)
                async with send_lock:
                    await asyncio.wait_for(websocket.send_text(json.dumps(reply, allow_nan=False)), SEND_TIMEOUT_S)

            try:
                while True:
                    message = await websocket.receive_text()
                    stop = _is_stop(message)
                    # STOP always goes: this socket was logged in when it opened. Anything else needs a login that
                    # has not run out since.
                    if not stop and not sessions.valid(token):
                        await asyncio.wait_for(websocket.close(LOGGED_OUT, "the login ran out"), SEND_TIMEOUT_S)
                        break
                    if len(commands) >= MAX_PENDING_COMMANDS and not stop:
                        async with send_lock:
                            await asyncio.wait_for(websocket.send_text(BUSY), SEND_TIMEOUT_S)
                        continue
                    task = asyncio.create_task(run(message))
                    commands.add(task)
                    task.add_done_callback(commands.discard)
            finally:
                sockets.pop(websocket, None)
                sender.cancel()
                for task in commands:
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, TimeoutError, RuntimeError):
                    await sender

    return app


async def _send_status(websocket, hub, lock):
    while True:
        async with lock:
            await asyncio.wait_for(websocket.send_text(hub.status()), SEND_TIMEOUT_S)
        await hub.wait_change(STATUS_PERIOD_S)
        await asyncio.sleep(SEND_DELAY_S)  # changes that come together go in one frame


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motor_web", description="browser page of the motor IOC(s)")
    parser.add_argument("--config", action="append", help="a motor IOC's config file (TOML); repeat for more drives")
    parser.add_argument("--set-passphrase", action="store_true",
                        help="ask for a new passphrase and save its hash in the passphrase file, then exit")
    args = parser.parse_args(argv)
    passphrase_file = os.environ.get("MOTOR_WEB_PASSPHRASE_FILE") or PASSPHRASE_FILE
    if args.set_passphrase:
        return set_passphrase(passphrase_file)
    if not args.config:
        parser.error("--config is required")
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    try:
        drives = load_drives(args.config)
        host = os.environ.get("MOTOR_WEB_HOST", "127.0.0.1")
        port = int(os.environ.get("MOTOR_WEB_PORT", "8082"))
        if not 1 <= port <= 65535:
            raise ValueError(f"MOTOR_WEB_PORT must be 1..65535, got {port}")
    except (OSError, ValueError) as e:
        print(f"motor_web: {e}", file=sys.stderr)
        return 2
    import uvicorn

    logging.getLogger("uvicorn.error").addFilter(ThrottledLog(LOG_LINES_PER_MIN))
    log.info("motor_web for %s on %s:%d", ", ".join(drives), host, port)
    uvicorn.run(create_app(drives), **server_settings(host, port))
    return 0


if __name__ == "__main__":
    sys.exit(main())
