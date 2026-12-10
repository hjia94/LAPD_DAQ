"""diag_ioc module that hosts one 1D probe drive (an Applied Motion stepper) and serves it over EPICS (CA + PVA).

The drive is driven with motion/Motor_Control_1D.py in its keep_open mode (one connection, kept open, bounded by
timeout_s; the IOC is the only program that talks to the drive): positions in cm, no coordinate conversion (a 45-degree
probe moves along its shaft only). Config: factory = "epics_ioc.motor_ioc:MotorModule" with no `listen`, the
LAPD_DAQ checkout on PYTHONPATH; epics_ioc/deploy/motor.toml.example lists the options, epics_ioc/README.md the PVs.

One worker thread owns the drive and its connection and makes every call to it, one at a time:
- it polls status, position and alarm every poll_s and publishes them through the host's pipeline;
- STOP, a new destination, Set zero and Clear alarm are put in a slot by the record callbacks and picked up at once;
  STOP goes first;
- a new destination while the probe moves: STOP, wait until it stands, then move to the new destination;
- a move is never sent twice: a lost connection or a refused command ends it with the reason in ERROR;
- a move watchdog stops the motor when a move takes longer than distance / speed x move_time_factor + move_margin_s;
- after a move ends (arrived, stopped, limit switch, watchdog) the motor is disabled again, as the old 45-degree code
  did, unless disable_after_move = false.
At start the IOC only reads: no move, no enable, no zeroing. Motor_Control's own start-up does talk to the drive (it
sets decimal replies, the stop switch mode, equal encoder and motor resolution, and clears an alarm that is not a limit
switch), the same as every script that uses it.

There are no soft limits: the drive's hardware limit switches stop it (stop_switch_mode, DL).

Imports neither softioc (the host passes `builder`) nor any EPICS library.
"""
import logging
import math
import re
import threading
import time
from dataclasses import MISSING, dataclass
from pathlib import Path

from diag_ioc.module import DiagnosticModule
from diag_ioc.outage import Outage
from diag_ioc.records import INVALID_ALARM, MAJOR_ALARM, MINOR_ALARM, READ_ALARM, SOFT_ALARM, fit_text

from motion.Motor_Control_1D import Motor_Control

log = logging.getLogger(__name__)

DEFAULT_PORT = Motor_Control.MOTOR_SERVER_PORT  # 7776
WRITE_ASG = "MOTOR"  # the access security group of the records a client may write (deploy/motor.acf)
ERROR_TEXT_BYTES = 256  # ERROR length, NUL included
STRING_BYTES = 40  # a stringin, NUL included
RECONNECT_DELAYS_S = (1, 2, 5, 10)
STOP_TIMEOUT_S = 5.0
# A call to the drive that has not returned after this many timeouts: the drive is not answering (CONNECTED 0).
UNRESPONSIVE_TIMEOUTS = 3
# Applied Motion alarm code bits (AL; Host Command Reference). Several depend on the drive model.
ALARM_BITS = {
    0x0001: "position limit", 0x0002: "CCW limit", 0x0004: "CW limit", 0x0008: "over temp",
    0x0010: "excess regen", 0x0020: "over voltage", 0x0040: "under voltage", 0x0080: "over current",
    0x0100: "hall sensor or winding", 0x0200: "bad encoder", 0x0400: "comm error", 0x0800: "bad flash",
    0x1000: "no move", 0x2000: "current foldback", 0x4000: "blank Q segment", 0x8000: "no move",
}
ALARM_CCW_LIMIT, ALARM_CW_LIMIT = 0x0002, 0x0004
MOVING_LETTERS = set("FMHJS")  # RS: moving, motion in progress, homing, jogging, stopping
_NAME = re.compile(r"[A-Z0-9]+")


#===============================================================================================================================================
# Options

@dataclass(frozen=True)
class Options:
    probe: str  # port, e.g. "P29"
    side: str  # e.g. "WEST45"
    address: str  # the drive's IP address or host name
    cm_per_turn: float
    stop_switch_mode: int  # DL: 1 energized open, 2 energized closed, 3 no switch
    speed_rev_s: float  # VE, set at every connect
    state_dir: str  # Motor_Control's address cache file goes here
    port: int = DEFAULT_PORT
    poll_s: float = 0.2
    timeout_s: float = 2.0  # the connect and each reply
    move_time_factor: float = 1.5
    move_margin_s: float = 5.0
    mismatch_cm: float = 0.01  # encoder vs drive count, at rest, above this: POS_MISMATCH and no new moves
    power_on_speed_rev_s: float = 10.0  # VE a drive has after power-up: found at a connect, its position is lost
    disable_after_move: bool = True

    @property
    def speed_cm_s(self):
        return self.speed_rev_s * self.cm_per_turn


def parse_options(options):
    """Options from the module's [module.options]; ValueError names the first problem. Unknown keys are errors."""
    allowed = set(Options.__dataclass_fields__)
    unknown = set(options) - allowed
    _require(not unknown, f"unknown keys {sorted(unknown)}")
    required = [name for name, f in Options.__dataclass_fields__.items() if f.default is MISSING]
    missing = [name for name in required if name not in options]
    _require(not missing, f"missing keys {missing}")
    for key in ("probe", "side", "address", "state_dir"):
        value = options[key]
        _require(type(value) is str and value, f"{key} must be a non-empty string")
        _require("<" not in value, f"{key}: the placeholder {value!r} is still in the config; fill it in")
    for key in ("probe", "side"):
        _require(_NAME.fullmatch(options[key]), f"{key} must be upper-case letters and digits, got {options[key]!r}")
    for key in ("cm_per_turn", "speed_rev_s", "poll_s", "timeout_s", "move_time_factor", "move_margin_s", "mismatch_cm",
                "power_on_speed_rev_s"):
        if key in options:
            value = options[key]
            _require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"{key} must be a positive number")
    if "move_time_factor" in options:
        _require(options["move_time_factor"] >= 1, "move_time_factor must be at least 1")
    _require(options["stop_switch_mode"] in (1, 2, 3) and type(options["stop_switch_mode"]) is int,
             "stop_switch_mode must be 1, 2 or 3")
    _require(options.get("power_on_speed_rev_s", Options.power_on_speed_rev_s) != options["speed_rev_s"],
             "speed_rev_s must differ from power_on_speed_rev_s, or a power cycle cannot be told apart")
    if "port" in options:
        _require(type(options["port"]) is int and 0 < options["port"] < 65536, "port must be a TCP port number")
    if "disable_after_move" in options:
        _require(type(options["disable_after_move"]) is bool, "disable_after_move must be true or false")
    return Options(**{key: float(value) if type(value) is int and key not in ("stop_switch_mode", "port") else value
                      for key, value in options.items()})


def _require(condition, message):
    if not condition:
        raise ValueError(f"motor options: {message}")


def alarm_text(code):
    """'CW limit, no move' for an AL code; '' for 0."""
    return ", ".join(text for bit, text in sorted(ALARM_BITS.items()) if code & bit)


#===============================================================================================================================================
# What the worker publishes

@dataclass(frozen=True)
class Sample:
    time: float
    connected: bool
    letters: str = ""  # RS status letters
    position_cm: float = math.nan  # encoder (EP)
    drive_cm: float = math.nan  # the drive's own count (SP)
    alarm_code: int = 0
    moving: bool = False
    mismatch: bool = False
    target_cm: float = math.nan  # destination of the move under way; NaN with none


@dataclass
class Move:
    target_cm: float
    deadline: float  # time.monotonic()
    ending: str = ""  # why it is being stopped, once it is


class DriveError(Exception):
    """The drive answered something the IOC cannot use, or refused a command."""


#===============================================================================================================================================
# The module

class MotorModule(DiagnosticModule):
    """ValueError at construction names a bad option."""

    def __init__(self, name, options):
        super().__init__(name, options)
        self.config = parse_options(self.options)
        self._drive_class = _drive_class(self.config.port)
        self._drive = None
        self._submit = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()  # the request slot below
        self._stop_requested = False
        self._move_requested = None  # cm
        self._zero_requested = False
        self._clear_requested = False
        self._move = None  # the Move under way, worker thread only
        self._connected = False  # read by the record callbacks
        self._moving = False
        self._mismatch = False
        self._pos_lost = False  # the drive was power-cycled: its position means nothing until Set zero
        self._connects = 0
        self._call_started = None  # time.monotonic() of the drive call under way
        self._unresponsive = False
        self._threads = []
        self._outage = Outage(log, f"motor {self.config.probe} drive")
        self._rec = {}

    #===========================================================================================================================================
    # Records

    def create_records(self, builder):
        c = self.config
        writable = {"ASG": WRITE_ASG}
        r = self._rec
        # Written by clients. VAL is never set by the IOC: a set() would process it and start a move.
        r["val"] = builder.aOut("VAL", EGU="cm", PREC=3, initial_value=0.0, always_update=True,
                                validate=self._validate_move, on_update=self._on_move, DESC="destination; a write moves", **writable)
        r["stop"] = builder.boolOut("STOP", ZNAM="", ONAM="STOP", always_update=True, on_update=self._on_stop,
                                    DESC="any write stops the motor", **writable)
        r["set_zero"] = builder.boolOut("SET_ZERO", ZNAM="", ONAM="ZERO", always_update=True,
                                        validate=self._validate_zero, on_update=self._on_zero,
                                        DESC="1: this position becomes 0 (at rest)", **writable)
        r["clear_alarm"] = builder.boolOut("CLEAR_ALARM", ZNAM="", ONAM="CLEAR", always_update=True,
                                           validate=self._validate_connected, on_update=self._on_clear,
                                           DESC="1: clear the drive's alarm", **writable)
        # Set by the worker.
        r["rbv"] = builder.aIn("RBV", EGU="cm", PREC=3, MDEL=-1, DESC="position, encoder")
        r["drive_rbv"] = builder.aIn("DRIVE_RBV", EGU="cm", PREC=3, DESC="position, the drive's own count")
        r["pos_lost"] = builder.boolIn("POS_LOST", ZNAM="ok", ONAM="lost", OSV="MAJOR",
                                       DESC="drive power-cycled; Set zero first")
        r["mismatch"] = builder.boolIn("POS_MISMATCH", ZNAM="ok", ONAM="mismatch", OSV="MAJOR",
                                       DESC="encoder and drive count disagree")
        r["movn"] = builder.boolIn("MOVN", ZNAM="still", ONAM="moving", DESC="the motor is moving")
        r["target"] = builder.aIn("TARGET", EGU="cm", PREC=3, DESC="destination under way; NaN: none")
        r["status"] = builder.stringIn("STATUS", DESC="drive status letters (RS)")
        r["enabled"] = builder.boolIn("ENABLED", ZNAM="disabled", ONAM="enabled", DESC="motor current on")
        r["alarm_code"] = builder.longIn("ALARM_CODE", DESC="drive alarm code (AL), bits")
        r["alarm"] = builder.stringIn("ALARM", DESC="drive alarm, in words")
        r["lim_cw"] = builder.boolIn("LIM_CW", ZNAM="off", ONAM="hit", OSV="MAJOR", DESC="CW limit switch alarm")
        r["lim_ccw"] = builder.boolIn("LIM_CCW", ZNAM="off", ONAM="hit", OSV="MAJOR", DESC="CCW limit switch alarm")
        r["connected"] = builder.boolIn("CONNECTED", ZNAM="no", ONAM="yes", ZSV="MAJOR", DESC="the drive answers")
        r["error"] = builder.longStringIn("ERROR", length=ERROR_TEXT_BYTES, DESC="last refused or failed command")
        r["reconnects"] = builder.longIn("RECONNECTS", initial_value=0, DESC="connections regained since IOC start")
        r["zero_time"] = builder.aIn("ZERO_TIME", EGU="s", PREC=0, DESC="epoch s of the last Set zero; 0: none")
        r["zero_from"] = builder.aIn("ZERO_FROM", EGU="cm", PREC=3, DESC="position just before the last Set zero")
        # DMOV last in each update: a client waiting on it sees the rest current.
        r["dmov"] = builder.boolIn("DMOV", ZNAM="moving", ONAM="done", initial_value=0, DESC="no move under way")
        # Fixed from the config.
        builder.stringIn("PROBE", initial_value=c.probe, DESC="port of the probe drive")
        builder.stringIn("SIDE", initial_value=c.side, DESC="side of the machine")
        builder.aIn("CM_PER_TURN", initial_value=c.cm_per_turn, PREC=4, EGU="cm", DESC="lead of the screw")
        builder.aIn("SPEED", initial_value=c.speed_rev_s, PREC=2, EGU="rev/s", DESC="speed set at connect (VE)")
        builder.aIn("VELO", initial_value=c.speed_cm_s, PREC=3, EGU="cm/s", DESC="speed in cm/s")
        builder.longIn("STOP_SWITCH_MODE", initial_value=c.stop_switch_mode, DESC="DL: 1 open, 2 closed, 3 none")
        return None

    #===========================================================================================================================================
    # Record callbacks: validate runs on the CA/PVA server thread, on_update on the dispatcher. Both stay short.

    def _available(self):
        return self._connected and not self._unresponsive

    def _validate_connected(self, record, value):
        if not self._available():
            self._refuse(f"{record.name}: refused, the drive is not connected")
            return False
        return True

    def _validate_move(self, record, value):
        if not math.isfinite(value):
            self._refuse(f"VAL {value}: refused, not a number")
            return False
        if not self._validate_connected(record, value):
            return False
        if self._pos_lost:
            self._refuse("VAL: refused, the drive was power-cycled and lost its position (POS_LOST); "
                         "check where the probe is, then Set zero")
            return False
        if self._mismatch:
            self._refuse("VAL: refused, encoder and drive count disagree (POS_MISMATCH); check the drive, then Set zero")
            return False
        return True

    def _validate_zero(self, record, value):
        if not value:
            return True  # writing 0 does nothing
        if not self._validate_connected(record, value):
            return False
        with self._lock:
            busy = self._moving or self._move_requested is not None or self._move is not None
        if busy:
            self._refuse("SET_ZERO: refused while the probe moves; STOP first")
            return False
        return True

    def _on_move(self, value):
        with self._lock:
            self._move_requested = float(value)
        self._wake.set()

    def _on_stop(self, value):
        with self._lock:
            self._stop_requested = True
            self._move_requested = None  # STOP also cancels a destination not yet sent
        self._wake.set()

    def _on_zero(self, value):
        if value:
            with self._lock:
                self._zero_requested = True
            self._wake.set()

    def _on_clear(self, value):
        if value:
            with self._lock:
                self._clear_requested = True
            self._wake.set()

    def _refuse(self, text):
        log.warning("motor %s: %s", self.config.probe, text)
        self._error(text)

    def _error(self, text):
        self._rec["error"].set(fit_text(text, ERROR_TEXT_BYTES), severity=MINOR_ALARM, alarm=SOFT_ALARM)

    #===========================================================================================================================================
    # Pipeline worker: publish one sample

    def analyze(self, sample):
        return sample

    def publish(self, s):
        r = self._rec
        bad = {} if s.connected else {"severity": INVALID_ALARM, "alarm": READ_ALARM}
        r["rbv"].set(s.position_cm, **bad)
        r["drive_rbv"].set(s.drive_cm, **bad)
        r["mismatch"].set(int(s.mismatch), **({"severity": MAJOR_ALARM, "alarm": SOFT_ALARM} if s.mismatch else bad))
        r["movn"].set(int(s.moving), **bad)
        r["target"].set(s.target_cm)
        r["status"].set(fit_text(s.letters, STRING_BYTES), **bad)
        r["enabled"].set(int(s.connected and "D" not in s.letters), **bad)
        alarm = {"severity": MAJOR_ALARM, "alarm": SOFT_ALARM} if s.alarm_code else bad
        r["alarm_code"].set(s.alarm_code, **alarm)
        r["alarm"].set(fit_text(alarm_text(s.alarm_code), STRING_BYTES), **alarm)
        r["lim_cw"].set(int(bool(s.alarm_code & ALARM_CW_LIMIT)), **bad)
        r["lim_ccw"].set(int(bool(s.alarm_code & ALARM_CCW_LIMIT)), **bad)
        r["dmov"].set(int(s.connected and not s.moving and math.isnan(s.target_cm)), **bad)

    #===========================================================================================================================================
    # Threads

    def start(self, host):
        self._submit = host.pipeline.submit
        Path(self.config.state_dir).mkdir(parents=True, exist_ok=True)
        self._rec["connected"].set(0)
        self._rec["pos_lost"].set(0)
        self._rec["zero_time"].set(0)
        self._rec["zero_from"].set(math.nan)
        for target, name in ((self._run, "drive"), (self._watch, "watch")):
            thread = threading.Thread(target=target, name=f"motor-{self.config.probe}-{name}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self):
        """At IOC exit. A move under way is stopped: no motor keeps running without its IOC."""
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(STOP_TIMEOUT_S)
        drive = self._drive
        if drive is not None and self._move is not None:
            try:
                drive.stop_now()
                log.info("motor %s: stopped at IOC exit", self.config.probe)
            except Exception as e:
                log.warning("motor %s: STOP at IOC exit failed (%s: %s)", self.config.probe, type(e).__name__, e)
        if drive is not None:
            drive.close()

    def _watch(self):
        """A drive call that never returns: report the drive as not answering, so new commands are refused."""
        limit = UNRESPONSIVE_TIMEOUTS * self.config.timeout_s
        while not self._stop.wait(0.5):
            started = self._call_started
            stuck = started is not None and time.monotonic() - started > limit
            if stuck and not self._unresponsive:
                self._unresponsive = True
                self._rec["connected"].set(0)
                self._error(f"the drive has not answered for {limit:g} s")
                log.warning("motor %s: the drive has not answered for %g s", self.config.probe, limit)
            elif not stuck and self._unresponsive:
                self._unresponsive = False
                if self._connected:
                    self._rec["connected"].set(1)

    def _call(self, function, *args):
        """One call to the drive, timed for _watch()."""
        self._call_started = time.monotonic()
        try:
            return function(*args)
        finally:
            self._call_started = None

    def _run(self):
        delay = 0
        while not self._stop.is_set():
            if self._drive is None:
                if not self._connect():
                    self._stop.wait(RECONNECT_DELAYS_S[min(delay, len(RECONNECT_DELAYS_S) - 1)])
                    delay += 1
                    continue
                delay = 0
            self._wake.clear()
            try:
                self._cycle()
            except Exception as e:
                self._lost(e)
                continue
            self._wake.wait(self.config.poll_s)

    #===========================================================================================================================================
    # Connection

    def _connect(self):
        c = self.config
        drive = None
        try:
            cache = str(Path(c.state_dir) / f"{c.probe}_{c.side}_address.tmp")
            # keep_open: one connection for every command, and a refused or silent drive raises instead of retrying.
            drive = self._call(lambda: self._drive_class(server_ip_addr=c.address, cm_per_turn=c.cm_per_turn,
                                                         stop_switch_mode=c.stop_switch_mode, msipa_cache_fn=cache,
                                                         name=c.probe, keep_open=True, timeout_s=c.timeout_s))
            # Before setting the speed: a drive back from a power cut has its power-up speed and has lost its position.
            speed = self._call(lambda: drive.motor_speed)
            self._call(setattr, drive, "motor_speed", c.speed_rev_s)
        except Exception as e:
            if drive is not None:
                drive.close()
            self._outage.failed(e, "retrying", exc_info=not isinstance(e, (OSError, ValueError)))
            if self._connects == 0:  # after a connection was lost, ERROR keeps what that loss ended
                self._error(f"no connection to the drive: {type(e).__name__}: {e}")
            return False
        if abs(speed - c.power_on_speed_rev_s) < 1e-6:
            self._lose_position(f"the drive reports its power-up speed {speed:g} rev/s")
        self._drive = drive
        self._connected = True
        self._connects += 1
        self._rec["connected"].set(1)
        self._rec["reconnects"].set(self._connects - 1)
        if self._connects == 1 and not self._pos_lost:
            self._rec["error"].set("")  # the start-up's "no connection"; after a loss, ERROR keeps what it ended
        self._outage.ended()
        log.info("motor %s: connected to the drive at %s:%d", c.probe, c.address, c.port)
        return True

    def _lose_position(self, why):
        self._pos_lost = True
        self._rec["pos_lost"].set(1, severity=MAJOR_ALARM, alarm=SOFT_ALARM)
        text = f"position lost: {why}, so it was power-cycled; check where the probe is, then Set zero"
        log.warning("motor %s: %s", self.config.probe, text)
        self._error(text)

    def _lost(self, error):
        expected = isinstance(error, (OSError, DriveError, ValueError))
        self._outage.failed(error, "reconnecting", exc_info=not expected)
        text = f"{type(error).__name__}: {error}"
        move, self._move = self._move, None
        with self._lock:
            self._move_requested = None  # never sent after a reconnect
            self._zero_requested = self._clear_requested = self._stop_requested = False
        if move is not None:
            text = f"connection lost during the move to {move.target_cm:g} cm; it is not resent ({text})"
        self._error(text)
        if self._drive is not None:
            self._drive.close()
        self._drive = None
        self._connected = False
        self._moving = False
        self._rec["connected"].set(0)
        self._submit(Sample(time.time(), connected=False))

    #===========================================================================================================================================
    # One poll cycle

    def _cycle(self):
        drive, c = self._drive, self.config
        with self._lock:
            stop, self._stop_requested = self._stop_requested, False
        if stop:
            self._call(drive.stop_now)
            if self._move is not None and not self._move.ending:
                self._move.ending = "stopped by STOP"
            log.info("motor %s: STOP", c.probe)

        letters = self._status_letters()
        moving = bool(MOVING_LETTERS & set(letters))
        position, drive_count = self._positions()
        alarm_code = self._alarm_code(letters)
        mismatch = not moving and abs(position - drive_count) > c.mismatch_cm
        self._moving, self._mismatch = moving, mismatch
        now = time.monotonic()

        move = self._move
        if move is not None:
            if moving and now > move.deadline and not move.ending:
                self._call(drive.stop_now)
                move.ending = "timed out"
            elif not moving:
                self._end_move(move, position, alarm_code)
                move = None

        busy = moving or move is not None
        with self._lock:
            target = self._move_requested
            if target is not None and not busy:
                self._move_requested = None  # taken; while busy it stays in the slot until the probe stands
        if target is not None and busy:  # a new destination while moving: stop first, move once still
            if move is not None and not move.ending:
                self._call(drive.stop_now)
                move.ending = "new destination"
            elif move is None:
                self._call(drive.stop_now)  # moving with no move of ours (e.g. still stopping)
        elif target is not None:
            if mismatch:
                self._error("move refused: encoder and drive count disagree (POS_MISMATCH)")
            else:
                self._start_move(target, position)
                move = self._move

        with self._lock:
            zero, self._zero_requested = self._zero_requested, False
            clear, self._clear_requested = self._clear_requested, False
        if zero:
            if moving or move is not None:
                self._error("Set zero refused: the probe is moving")
            else:
                position, drive_count = self._set_zero(position)
                mismatch = False
                self._mismatch = False
        if clear:
            self._call(lambda: drive.clear_alarm)
            log.info("motor %s: alarm cleared (was %s)", c.probe, alarm_text(alarm_code) or "none")

        target_cm = self._move.target_cm if self._move is not None else math.nan
        self._submit(Sample(time.time(), True, letters, position, drive_count, alarm_code, moving, mismatch, target_cm))

    def _status_letters(self):
        reply = self._call(lambda: self._drive.motor_status)
        if not isinstance(reply, str) or "RS=" not in reply:
            raise DriveError(f"status reply {reply!r}")
        return reply.split("RS=", 1)[1].strip()

    def _positions(self):
        """(encoder, drive count) in cm: the EP and SP that Motor_Control.motor_position reads, without its retry loop."""
        drive = self._drive
        values = []
        for command in ("EP", "SP"):
            reply = self._call(drive.send_text, command)
            try:
                values.append(drive.steps_to_cm(int(reply[5:])))
            except (TypeError, ValueError):
                raise DriveError(f"{command} reply {reply!r}") from None
        return tuple(values)

    def _alarm_code(self, letters):
        if "A" not in letters:
            return 0
        reply = self._call(self._drive.send_text, "AL")
        try:
            return int(reply.split("AL=", 1)[1].strip(), 16)
        except (AttributeError, IndexError, ValueError):
            raise DriveError(f"alarm reply {reply!r}") from None

    #===========================================================================================================================================
    # Commands

    def _start_move(self, target, position):
        c, drive = self.config, self._drive
        enabled = self._call(lambda: drive.enable)
        if enabled is False:
            raise DriveError("enable (ME) failed")
        self._call(setattr, drive, "motor_position", target)  # DI + FP
        duration = abs(target - position) / c.speed_cm_s * c.move_time_factor + c.move_margin_s
        self._move = Move(target, time.monotonic() + duration)
        self._rec["error"].set("")
        log.info("motor %s: move %.3f -> %.3f cm (watchdog %.0f s)", c.probe, position, target, duration)

    def _end_move(self, move, position, alarm_code):
        c = self.config
        self._move = None
        if self.config.disable_after_move:
            self._call(lambda: self._drive.disable)
        arrived = abs(position - move.target_cm) <= c.mismatch_cm
        if move.ending == "timed out":
            self._error(f"move to {move.target_cm:g} cm timed out at {position:.3f} cm; stopped")
        elif move.ending == "stopped by STOP":
            log.info("motor %s: stopped at %.3f cm on the way to %g cm", c.probe, position, move.target_cm)
        elif move.ending == "new destination":
            pass
        elif not arrived:
            why = alarm_text(alarm_code) or "the drive stopped"
            self._error(f"move to {move.target_cm:g} cm ended at {position:.3f} cm: {why}")
        log.info("motor %s: move to %g cm ended at %.3f cm%s", c.probe, move.target_cm, position,
                 f" ({move.ending})" if move.ending else "")

    def _set_zero(self, before):
        drive = self._drive
        self._call(lambda: drive.set_zero)  # EP0, then SP0, with its own read-back prints
        position, drive_count = self._positions()
        if position != 0 or drive_count != 0:
            self._error(f"Set zero failed: encoder {position:.4f} cm, drive {drive_count:.4f} cm after it")
            return position, drive_count
        self._rec["zero_time"].set(time.time())
        self._rec["zero_from"].set(before)
        self._rec["error"].set("")
        if self._pos_lost:
            self._pos_lost = False
            self._rec["pos_lost"].set(0)
        log.info("motor %s: Set zero at %.4f cm", self.config.probe, before)
        return position, drive_count


def _drive_class(port):
    """Motor_Control, or a subclass that only changes its TCP port (the fake drive in tests)."""
    if port == Motor_Control.MOTOR_SERVER_PORT:
        return Motor_Control
    return type("Motor_Control", (Motor_Control,), {"MOTOR_SERVER_PORT": port})
