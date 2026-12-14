"""diag_ioc module that hosts one 1D probe drive (an Applied Motion stepper) and serves it over EPICS (CA + PVA).

The drive is driven with motion/Motor_Control_1D.py in its keep_open mode (one connection, kept open, bounded by
timeout_s, every reply checked against its command; the IOC is the drive's only client): positions in cm, no
coordinate conversion (a 45-degree probe moves along its shaft only). Config: factory = "epics_ioc.motor_ioc:MotorModule"
with no `listen`, the LAPD_DAQ checkout on PYTHONPATH; epics_ioc/deploy/motor.toml.example lists the options,
epics_ioc/README.md the PVs.

One worker thread owns the drive and its connection and makes every call to it, one at a time:
- it polls with the drive's immediate commands only (RS status, IE encoder, IP drive count, AL alarm), which answer
  while the motor moves; the others (EP, SP, VE, ER, ...) are queued by the drive during a move and answered with '*';
- STOP goes first in every cycle and is cleared only once the drive has answered it; while the drive does not
  answer it waits (STOP_PENDING) and goes out the moment it does;
- a move is the old 45-degree sequence (position_manager.move_45deg_probes): enable, DI + FP, follow it until it
  stands, compare the position with the destination, send it again up to reissue_max times if it stood short for no
  reason, then disable; and at rest the motor is always kept disabled (less motor noise during data acquisition);
- a new destination while the probe moves: STOP, wait until it stands, then move to the new destination;
- a lost connection keeps the move: it is followed again after the reconnect (never sent again);
- the move watchdog is acquisition/motor_recovery.py's progress rule, not a time estimate: a move whose encoder makes
  no progress for stall_s is stopped, and any move is stopped at max_move_s (Motor_Control.py's 5 min); without a
  connection only max_move_s runs, and past it a STOP is pending;
- the motor counts as standing once RS shows no motion for SETTLE_S (0.2 s, as Motor_Control.py waits);
- encoder vs drive count is checked at rest and only warned about (POS_MISMATCH, MINOR), as motor_recovery.py does;
- after a connect the drive is set up only once the motor stands: the first time in this IOC, and after a power cycle,
  Motor_Control's configure() (equal resolutions, DL) without its alarm clear; otherwise reads only. VE is written
  when it is not the speed in use. Nothing at connect clears an alarm: that is Clear alarm's job;
- a power cycle is told at the first reading after a connect, only by counts at 0 (and, on a drive whose power-up
  mode PM is 2/8, the motor on): where the IOC last saw something else, or at 0 with the motor on at rest where the
  IOC had left it off. Counts anywhere else (e.g. moved by another program) are kept as they are. At rest it is
  restored at set-up (the saved position written back, the alarm cleared unless a limit switch, POWER_CYCLED for the
  page); during a move, or if the write-back fails, POS_LOST until Set zero.
At start the IOC does not move, enable or zero the motor (an enabled motor at rest is disabled).

There are no soft limits: the drive's hardware limit switches stop it (stop_switch_mode, DL).

Imports neither softioc (the host passes `builder`) nor any EPICS library.
"""
import json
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
DISABLE_RETRY_S = 5.0  # at rest, an enabled motor is sent MD again at most this often
ARRIVED_CM = 0.005  # the old 45-degree code's check, round(position, 2) == destination
SETTLE_S = 0.2  # the motor stands once RS shows no motion this long (Motor_Control.py's wait)
PROGRESS_CM = 0.001  # encoder change that counts as progress for the stall watchdog
VE_STEP_REV_S = 0.0042  # the drive's speed (VE) resolution (Host Command Reference, VE): read-backs differ by this
SLIP_POLLS = 2  # polls in a row with the encoder behind the drive count before SLIP is shown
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
    speed_rev_s: float  # VE by default, set at rest when the drive has another; SPEED_SET changes it (kept in state_dir)
    state_dir: str  # Motor_Control's address cache file and the IOC's state file go here
    port: int = DEFAULT_PORT
    poll_s: float = 0.2
    timeout_s: float = 2.0  # the connect and each reply
    stall_s: float = 10.0  # a move whose encoder makes no progress this long is stopped (motor_recovery.py)
    max_move_s: float = 300.0  # any move is stopped after this (Motor_Control.py's 5 min, motor_recovery.py's 300 s)
    mismatch_rev: float = 0.01  # encoder vs drive count at rest, in revolutions, above this: POS_MISMATCH (a warning)
    reissue_max: int = 3  # a move that stood short for no reason is sent again up to this often (the old code's 3)
    min_speed_rev_s: float = 0.5  # SPEED_SET below this is refused
    max_speed_rev_s: float = math.inf  # SPEED_SET above this is refused; unset: no limit (the drive's own range)
    slip_rev: float = 0.1  # during a move, encoder behind the drive count by more than this: SLIP (a warning)

    @property
    def speed_cm_s(self):
        return self.speed_rev_s * self.cm_per_turn

    def speed_problem(self, speed):
        """Why a speed (rev/s) cannot be set, or None. Without max_speed_rev_s the drive refuses what it cannot do."""
        if not math.isfinite(speed) or speed < self.min_speed_rev_s:
            return f"below the lowest allowed speed {self.min_speed_rev_s:g} rev/s (min_speed_rev_s)"
        if speed > self.max_speed_rev_s:
            return f"above the highest allowed speed {self.max_speed_rev_s:g} rev/s (max_speed_rev_s)"
        return None


def parse_options(options):
    """Options from the module's [module.options]; ValueError names the first problem. Unknown keys are errors."""
    _require(options.get("disable_after_move", True) is True,
             "disable_after_move was removed: the motor is always disabled at rest; delete the line")
    _require("power_on_speed_rev_s" not in options,
             "power_on_speed_rev_s was removed: a power cycle is now told by the counts back at 0; delete the line")
    options = {key: value for key, value in options.items() if key != "disable_after_move"}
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
    for key in ("cm_per_turn", "speed_rev_s", "poll_s", "timeout_s", "stall_s", "max_move_s", "mismatch_rev",
                "min_speed_rev_s", "max_speed_rev_s", "slip_rev"):
        if key in options:
            value = options[key]
            _require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"{key} must be a positive number")
    _require(options["stop_switch_mode"] in (1, 2, 3) and type(options["stop_switch_mode"]) is int,
             "stop_switch_mode must be 1, 2 or 3")
    _require(options.get("min_speed_rev_s", Options.min_speed_rev_s) <= options["speed_rev_s"],
             "min_speed_rev_s must not be above speed_rev_s")
    _require(options.get("max_speed_rev_s", math.inf) >= options["speed_rev_s"],
             "max_speed_rev_s must not be below speed_rev_s")
    if "port" in options:
        _require(type(options["port"]) is int and 0 < options["port"] < 65536, "port must be a TCP port number")
    if "reissue_max" in options:
        _require(type(options["reissue_max"]) is int and 0 <= options["reissue_max"] <= 10, "reissue_max must be 0..10")
    return Options(**{key: float(value) if type(value) is int and key not in ("stop_switch_mode", "port", "reissue_max") else value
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
    position_cm: float = math.nan  # encoder (IE); NaN: resolution not known yet
    drive_cm: float = math.nan  # the drive's own count (IP)
    alarm_code: int = 0
    moving: bool = False
    mismatch: bool = False
    target_cm: float = math.nan  # destination of the move under way; NaN with none
    stop_pending: bool = False
    slip: bool = False
    pos_lost: bool = False


@dataclass
class Move:
    target_cm: float
    started: float  # time.monotonic()
    progress_at: float  # time.monotonic() the encoder last moved
    progress_cm: float  # encoder position then
    still_since: float = math.nan  # time.monotonic() RS first showed no motion
    ending: str = ""  # why it is being stopped, once it is
    tries: int = 1  # feeds sent for this destination
    outage: bool = False  # the connection was lost during it: never re-issued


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
        self._stop_requested = False  # cleared only once the drive has answered the ST
        self._move_requested = None  # cm
        self._zero_requested = False
        self._clear_requested = False
        self._move = None  # the Move under way, worker thread only; kept through a lost connection
        self._connected = False  # read by the record callbacks
        self._moving = False
        self._mismatch = False
        self._slip = False  # the encoder fell behind the drive count during the last move (a warning)
        self._slip_polls = 0
        self._read_gap_s = 0.0  # time between the IE and IP replies of the last _positions()
        self._speed = self.config.speed_rev_s  # rev/s in use: the config's, or the last SPEED_SET (state file)
        self._speed_requested = None
        self._rest_cm = math.nan  # the drive count (IP) last seen at rest; NaN: never (state file)
        self._rest_encoder_cm = math.nan  # the encoder (IE) then
        self._restore = None  # (encoder cm, drive cm, why): a power cycle at rest, written back at set-up
        self._power_cycle_time, self._restored_cm = 0.0, math.nan  # the last restore (state file); 0: none
        self._move_target_cm = None  # destination of the move under way, kept for a restart (state file)
        self._disable_sent = -math.inf  # time.monotonic() of the last MD
        self._power_up_enabled = None  # the drive powers up with the motor on (PM 2 or 8); None: not known
        self._rest_disabled = None  # the motor was off when the IOC last saw it at rest; None: not known
        self._last_alarm = None  # AL code last logged
        self._check_counts = False  # after a connect: are the counts back at 0 (a power cycle)?
        self._pos_lost = False  # the drive was power-cycled: its position means nothing until Set zero
        self._setup_pending = True  # set up (resolution, DL, VE) once the motor is at rest after a connect
        self._configured = False  # Motor_Control's configure() has run in this IOC
        self._steps_per_rev = None  # from the drive at rest; kept (and saved) for a reconnect while it moves
        self._connects = 0
        self._stop_waited = False  # ERROR says a STOP waits for the drive: replaced once the STOP has gone out
        self._loss_error = None  # ERROR text of a plain connection loss (no move, no STOP): cleared by the reconnect
        self._call_started = None  # time.monotonic() of the drive call under way
        self._unresponsive = False
        self._threads = []
        self._outage = Outage(log, f"motor {self.config.probe} drive")
        self._rec = {}
        self._shown = {}  # record key -> (value, severity) last set: unchanged values are not posted again
        self._last_dmov = 0
        self._zero_time, self._zero_from = 0.0, math.nan  # the last Set zero (also in the state file)

    @property
    def _state_path(self):
        c = self.config
        return Path(c.state_dir) / f"{c.probe}_{c.side}_state.json"

    #===========================================================================================================================================
    # Records

    def create_records(self, builder):
        c = self.config
        writable = {"ASG": WRITE_ASG}
        r = self._rec
        # Written by clients. VAL is never set by the IOC: a set() would process it and start a move.
        r["val"] = builder.aOut("VAL", EGU="cm", PREC=3, initial_value=0.0, always_update=True,
                                validate=self._validate_move, on_update=self._on_move, DESC="destination; a write moves", **writable)
        r["stop"] = builder.boolOut("STOP", ZNAM="", ONAM="STOP", initial_value=0, always_update=True, on_update=self._on_stop,
                                    DESC="any write stops the motor", **writable)
        r["set_zero"] = builder.boolOut("SET_ZERO", ZNAM="", ONAM="ZERO", initial_value=0, always_update=True,
                                        validate=self._validate_zero, on_update=self._on_zero,
                                        DESC="1: this position becomes 0 (at rest)", **writable)
        r["speed_set"] = builder.aOut("SPEED_SET", EGU="rev/s", PREC=3, initial_value=c.speed_rev_s,
                                      validate=self._validate_speed, on_update=self._on_speed,
                                      DESC="speed for the next moves (at rest)", **writable)
        r["clear_alarm"] = builder.boolOut("CLEAR_ALARM", ZNAM="", ONAM="CLEAR", initial_value=0, always_update=True,
                                           validate=self._validate_connected, on_update=self._on_clear,
                                           DESC="1: clear the drive's alarm", **writable)
        # Set by the worker.
        r["rbv"] = builder.aIn("RBV", EGU="cm", PREC=3, DESC="position, encoder")
        r["drive_rbv"] = builder.aIn("DRIVE_RBV", EGU="cm", PREC=3, DESC="position, the drive's own count")
        r["pos_lost"] = builder.boolIn("POS_LOST", ZNAM="ok", ONAM="lost", OSV="MAJOR",
                                       DESC="drive power-cycled; Set zero first")
        r["power_cycled"] = builder.boolIn("POWER_CYCLED", ZNAM="no", ONAM="restored", OSV="MINOR",
                                           DESC="power-cycled at rest, position restored")
        r["power_cycle_time"] = builder.aIn("POWER_CYCLE_TIME", EGU="s", PREC=0, DESC="epoch s of that; 0: none")
        r["restored"] = builder.aIn("RESTORED", EGU="cm", PREC=3, DESC="position written back then")
        r["mismatch"] = builder.boolIn("POS_MISMATCH", ZNAM="ok", ONAM="mismatch", OSV="MINOR",
                                       DESC="encoder and drive count disagree")
        r["slip"] = builder.boolIn("SLIP", ZNAM="ok", ONAM="slip", OSV="MINOR",
                                   DESC="encoder fell behind during the last move")
        r["movn"] = builder.boolIn("MOVN", ZNAM="still", ONAM="moving", DESC="the motor is moving")
        r["target"] = builder.aIn("TARGET", EGU="cm", PREC=3, DESC="destination; at rest the drive's count")
        r["status"] = builder.stringIn("STATUS", DESC="drive status letters (RS)")
        r["enabled"] = builder.boolIn("ENABLED", ZNAM="disabled", ONAM="enabled", DESC="motor current on")
        r["alarm_code"] = builder.longIn("ALARM_CODE", DESC="drive alarm code (AL), bits")
        r["alarm"] = builder.stringIn("ALARM", DESC="drive alarm, in words")
        r["lim_cw"] = builder.boolIn("LIM_CW", ZNAM="off", ONAM="hit", OSV="MAJOR", DESC="CW limit switch alarm")
        r["lim_ccw"] = builder.boolIn("LIM_CCW", ZNAM="off", ONAM="hit", OSV="MAJOR", DESC="CCW limit switch alarm")
        r["stop_pending"] = builder.boolIn("STOP_PENDING", ZNAM="no", ONAM="pending", OSV="MAJOR",
                                           DESC="a STOP waits for the drive to answer")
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
        r["speed"] = builder.aIn("SPEED", initial_value=c.speed_rev_s, PREC=3, EGU="rev/s", DESC="speed in use (VE)")
        r["velo"] = builder.aIn("VELO", initial_value=c.speed_rev_s * c.cm_per_turn, PREC=4, EGU="cm/s",
                                DESC="speed in use, cm/s")
        builder.aIn("SPEED_DEFAULT", initial_value=c.speed_rev_s, PREC=3, EGU="rev/s", DESC="config speed_rev_s")
        builder.aIn("SPEED_MIN", initial_value=c.min_speed_rev_s, PREC=3, EGU="rev/s", DESC="lowest SPEED_SET")
        builder.aIn("SPEED_MAX", initial_value=c.max_speed_rev_s if math.isfinite(c.max_speed_rev_s) else math.nan,
                    PREC=3, EGU="rev/s", DESC="highest SPEED_SET; NaN: no limit")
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
        if self._setup_pending and not self._moving:
            self._refuse("VAL: refused, the drive is not set up yet; try again in a moment")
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
        if self._setup_pending:
            self._refuse("SET_ZERO: refused, the drive is not set up yet; try again in a moment")
            return False
        return True

    def _validate_speed(self, record, value):
        problem = self.config.speed_problem(value)
        if problem:
            self._refuse(f"SPEED_SET {value:g} rev/s: refused, {problem}")
            return False
        if not self._validate_connected(record, value):
            return False
        with self._lock:
            busy = self._moving or self._move_requested is not None or self._move is not None
        if busy:
            self._refuse("SPEED_SET: refused while the probe moves; set it at rest")
            return False
        if self._setup_pending:
            self._refuse("SPEED_SET: refused, the drive is not set up yet; try again in a moment")
            return False
        return True

    def _on_speed(self, value):
        with self._lock:
            self._speed_requested = float(value)
        self._wake.set()

    def _on_move(self, value):
        with self._lock:
            self._move_requested = float(value)
        self._wake.set()

    def _on_stop(self, value):
        """Never refused: with no connection the STOP waits (STOP_PENDING) and goes first when the drive answers."""
        with self._lock:
            self._stop_requested = True
            self._move_requested = None  # STOP also cancels a destination not yet sent
        if not self._available():
            self._show("stop_pending", 1, MAJOR_ALARM)
            self._error("STOP pending: the drive is not answering; it is sent the moment it does")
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
        self._loss_error, self._stop_waited = None, False  # anything newer stays until it is replaced
        self._rec["error"].set(fit_text(text, ERROR_TEXT_BYTES), severity=MINOR_ALARM, alarm=SOFT_ALARM)

    def _show(self, key, value, severity=0, alarm=None):
        """Set a record unless it already shows this value with this severity (no update posted for nothing)."""
        shown = (value, severity)
        last = self._shown.get(key)
        if last is not None and (last == shown or (_both_nan(last[0], value) and last[1] == severity)):
            return
        self._shown[key] = shown
        if severity:
            self._rec[key].set(value, severity=severity, alarm=alarm if alarm is not None else SOFT_ALARM)
        else:
            self._rec[key].set(value)

    #===========================================================================================================================================
    # Pipeline worker: publish one sample

    def analyze(self, sample):
        return sample

    def publish(self, s):
        bad = (0, None) if s.connected else (INVALID_ALARM, READ_ALARM)
        unknown = (INVALID_ALARM, READ_ALARM)
        position_sev = bad if not math.isnan(s.position_cm) else unknown
        if s.pos_lost and s.connected:
            position_sev = (INVALID_ALARM, SOFT_ALARM)  # a count since a power cycle: not where the probe is
        self._show("rbv", s.position_cm, *position_sev)
        self._show("drive_rbv", s.drive_cm, *position_sev)
        self._show("mismatch", int(s.mismatch), *((MINOR_ALARM, SOFT_ALARM) if s.mismatch else bad))
        self._show("slip", int(s.slip), *((MINOR_ALARM, SOFT_ALARM) if s.slip else bad))
        self._show("movn", int(s.moving), *bad)
        target = s.target_cm if not math.isnan(s.target_cm) else s.drive_cm
        self._show("target", target, *(position_sev if not math.isnan(target) else unknown))
        self._show("status", fit_text(s.letters, STRING_BYTES), *bad)
        self._show("enabled", int(s.connected and "D" not in s.letters), *bad)
        alarm = (MAJOR_ALARM, SOFT_ALARM) if s.alarm_code else bad
        self._show("alarm_code", s.alarm_code, *alarm)
        self._show("alarm", fit_text(alarm_text(s.alarm_code), STRING_BYTES), *alarm)
        self._show("lim_cw", int(bool(s.alarm_code & ALARM_CW_LIMIT)), *bad)
        self._show("lim_ccw", int(bool(s.alarm_code & ALARM_CCW_LIMIT)), *bad)
        self._show("stop_pending", int(s.stop_pending), *((MAJOR_ALARM, SOFT_ALARM) if s.stop_pending else (0, None)))
        if s.connected:
            self._last_dmov = int(not s.moving and math.isnan(s.target_cm))
        self._show("dmov", self._last_dmov, *bad)  # without a connection: the last known, INVALID

    #===========================================================================================================================================
    # Threads

    def start(self, host):
        self._submit = host.pipeline.submit
        Path(self.config.state_dir).mkdir(parents=True, exist_ok=True)
        self._rec["connected"].set(0)
        self._rec["pos_lost"].set(0)
        self._show("stop_pending", 0)
        state = self._load_state()
        self._steps_per_rev = state.get("steps_per_rev")
        self._zero_time = _finite(state.get("zero_time"), 0.0)  # the last Set zero, kept across IOC restarts
        self._zero_from = _finite(state.get("zero_from"), math.nan)
        self._rest_cm = _finite(state.get("rest_count_cm"), math.nan)
        self._rest_encoder_cm = _finite(state.get("rest_encoder_cm"), math.nan)
        self._power_cycle_time = _finite(state.get("power_cycle_time"), 0.0)
        self._restored_cm = _finite(state.get("restored_cm"), math.nan)
        self._show_power_cycle()
        self._move_target_cm = _finite(state.get("move_target_cm"), None)
        self._power_up_enabled = state.get("power_up_enabled") if type(state.get("power_up_enabled")) is bool else None
        self._rest_disabled = state.get("rest_disabled") if type(state.get("rest_disabled")) is bool else None
        speed = _finite(state.get("speed_rev_s"), math.nan)
        if not math.isnan(speed) and self.config.speed_problem(speed) is None:
            self._speed = speed  # the last SPEED_SET survives an IOC restart
        elif not math.isnan(speed):
            log.warning("motor %s: saved speed %g rev/s not usable (%s); using %g", self.config.probe, speed,
                        self.config.speed_problem(speed), self.config.speed_rev_s)
        self._show_speed(self._speed)
        self._rec["zero_time"].set(self._zero_time)
        self._rec["zero_from"].set(self._zero_from)
        if state.get("pos_lost"):
            self._lose_position("it was lost before this IOC started and no Set zero has been done since")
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
        if drive is not None and (self._move is not None or self._moving):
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
                    urgent = self._move is not None or self._stop_requested  # a move to follow or a STOP to send
                    wait = RECONNECT_DELAYS_S[0 if urgent else min(delay, len(RECONNECT_DELAYS_S) - 1)]
                    self._stop.wait(wait)
                    delay += 1
                    self._check_ceiling_offline()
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
        """Motor_Control with setup=False: RS and IFD only. The rest of its start-up waits until the motor is at rest."""
        c = self.config
        drive = None
        try:
            cache = str(Path(c.state_dir) / f"{c.probe}_{c.side}_address.tmp")
            drive = self._call(lambda: self._drive_class(server_ip_addr=c.address, cm_per_turn=c.cm_per_turn,
                                                         stop_switch_mode=c.stop_switch_mode, msipa_cache_fn=cache,
                                                         name=c.probe, keep_open=True, timeout_s=c.timeout_s,
                                                         setup=False))
        except Exception as e:
            if drive is not None:
                drive.close()
            self._outage.failed(e, "retrying", exc_info=not isinstance(e, (OSError, ValueError)))
            if self._connects == 0 and not self._stop_requested:  # later, ERROR keeps what the loss ended
                self._error(f"no connection to the drive: {type(e).__name__}: {e}")
            return False
        self._drive = drive
        self._connected = True
        self._setup_pending = True
        self._check_counts = True
        if self._move is not None:
            self._move.progress_at = time.monotonic()  # no progress could be seen while the link was down
        self._connects += 1
        self._rec["connected"].set(1)
        self._rec["reconnects"].set(self._connects - 1)
        if self._connects == 1 and not self._pos_lost and not self._stop_requested:
            self._rec["error"].set("")  # the start-up's "no connection"
        elif self._loss_error is not None:
            self._loss_error = None
            self._rec["error"].set("")  # a plain loss is over; a loss during a move or STOP stays until the next move
        self._outage.ended()
        log.info("motor %s: connected to the drive at %s:%d", c.probe, c.address, c.port)
        return True

    def _set_up(self):
        """At rest after a connect. The first time in this IOC, or after a power cycle: Motor_Control's configure()
        (equal resolutions, DL) without its alarm clear; otherwise only reads. VE is written if it is not the speed."""
        c, drive = self.config, self._drive
        speed = self._call(lambda: drive.motor_speed)
        configured = not self._configured
        if configured:
            self._call(drive.configure, False)
            steps = drive.resolution
            self._configured = True
        else:
            steps = self._call(drive.read_steps_per_rev)
        if not steps:
            raise DriveError("encoder and motor resolution (ER, EG) differ and could not be made equal")
        log.info("motor %s: resolution ER = EG = %d steps/rev (%s)", c.probe, steps,
                 "configure() ran" if configured else "read only")
        self._steps_per_rev = steps
        if self._restore is not None:
            self._restore_after_power_cycle()
        self._read_power_up_mode()
        if abs(speed - self._speed) > VE_STEP_REV_S:
            self._call(setattr, drive, "motor_speed", self._speed)
            log.info("motor %s: speed VE %g -> %g rev/s", c.probe, speed, self._speed)
            speed = self._speed
        self._show_speed(speed)
        self._steps_per_rev = steps
        self._setup_pending = False
        self._save_state()

    def _check_power_cycle(self, position, drive_count, letters, moving):
        """First reading after a connect. A power cycle always starts both counts again at 0 wherever the probe is, so
        only counts at 0 can be one: the drive count (IP) exactly 0 and the encoder within mismatch_rev of 0. On a drive
        that powers up with the motor on (PM 2 or 8, read at set-up; P29), the motor must be on too.
        Then it is a power cycle when the IOC last saw something other than 0 (state file, so also across restarts),
        or, at 0, when the motor is on at rest where the IOC had left it off.
        Counts anywhere else mean the drive kept them, also through a move by another program while the IOC was
        disconnected: never a power cycle, never a restore (J 12-14). Uses IE, IP and RS."""
        c = self.config
        target = self._move_target_cm  # a move under way (or one that ended while the link was down)
        expected = target if target is not None else self._rest_cm
        motor_on = "D" not in letters
        at_zero = drive_count == 0 and abs(position) <= c.mismatch_rev * c.cm_per_turn
        if not at_zero:
            if not math.isnan(expected) and target is None and abs(drive_count - expected) > c.mismatch_rev * c.cm_per_turn:
                log.warning("motor %s: the drive count is %s cm, not %s cm as the IOC left it: it moved while the IOC "
                            "was not connected (another program?); keeping the drive's counts", c.probe,
                            _cm(drive_count), _cm(expected))
            return
        if self._power_up_enabled and not motor_on:
            if not math.isnan(expected) and expected != 0:
                log.warning("motor %s: the counts are at 0 (the IOC left %s cm) but the motor is off, which a power cycle "
                            "of this drive never leaves: moved to 0 by another program?; keeping the drive's counts",
                            c.probe, _cm(expected))
            return
        why = None
        if not math.isnan(expected) and expected != 0:  # a move to 0 is no power cycle
            where = f"a move to {target:.3f} cm" if target is not None else f"{expected:.3f} cm"
            why = f"the counts are back at 0 after {where}"
        elif motor_on and not moving and target is None and self._rest_disabled and self._power_up_enabled:
            why = "the counts are at 0 and the motor is on at rest where the IOC had left it off, as this drive powers up (PM)"
        if not why:
            return
        self._configured = False  # set the drive up again (configure) at rest, as at the first connect
        if target is None and not self._pos_lost and not math.isnan(self._rest_cm):
            # It stood still when the power went: restored at set-up to where it stood (J 12-10).
            encoder = self._rest_encoder_cm if not math.isnan(self._rest_encoder_cm) else self._rest_cm
            self._restore = (encoder, self._rest_cm, why)
            log.warning("motor %s: the drive was power-cycled (%s); restoring %s cm at set-up", c.probe, why, _cm(encoder))
        elif target is not None:
            self._lose_position(f"{why}: the drive was power-cycled during the move to {target:.3f} cm, so where the "
                                "probe stopped is not known")
        else:
            self._lose_position(f"{why}: the drive was power-cycled")

    def _restore_after_power_cycle(self):
        """At set-up, after the resolution check: the position the drive had at rest goes back in, as Set zero writes 0
        (EP, then SP, each read back), and its alarm is cleared unless it is a limit switch (pressed now: it stays).
        A read-back that does not match: POS_LOST. Overrides "no connect clears an alarm" for this case only."""
        c, drive = self.config, self._drive
        encoder_cm, drive_cm, why = self._restore
        self._restore = None
        steps = lambda cm: int(round(cm / c.cm_per_turn * self._steps_per_rev))
        self._call(drive.send_text, f"EP{steps(encoder_cm)}")
        self._call(drive.send_text, f"SP{steps(drive_cm)}")
        position, drive_count = self._positions()
        if steps(position) != steps(encoder_cm) or steps(drive_count) != steps(drive_cm):
            self._lose_position(f"{why}: the drive was power-cycled and writing back {_cm(encoder_cm)} cm failed "
                                f"(encoder {_cm(position)} cm, drive {_cm(drive_count)} cm after it)")
            return
        letters = self._status_letters()
        alarm_code = self._alarm_code(letters)
        kept = alarm_code & (ALARM_CW_LIMIT | ALARM_CCW_LIMIT)
        if alarm_code and not kept:
            self._call(lambda: drive.clear_alarm)
        self._power_cycle_time, self._restored_cm = time.time(), encoder_cm
        self._show_power_cycle()
        self._rec["error"].set("")
        self._save_state()
        log.warning("motor %s: the drive was power-cycled (%s); restored encoder %s cm, drive count %s cm; alarm %s",
                    c.probe, why, _cm(position), _cm(drive_count),
                    "none" if not alarm_code else (f"{alarm_text(alarm_code)} kept (a limit switch is pressed)" if kept
                                                   else f"{alarm_text(alarm_code)} cleared"))

    def _show_power_cycle(self):
        """POWER_CYCLED until Set zero; the page shows when and which position was restored."""
        restored = self._power_cycle_time > 0
        self._rec["power_cycled"].set(int(restored), severity=MINOR_ALARM if restored else 0,
                                      alarm=SOFT_ALARM if restored else 0)
        self._rec["power_cycle_time"].set(self._power_cycle_time)
        self._rec["restored"].set(self._restored_cm)

    def _read_power_up_mode(self):
        """PM (Host Command Reference p202, read only, at rest): 2 and 8 power the drive up with the motor on, which
        the IOC never leaves on at rest, so a motor found on after a reconnect tells a power cycle even at count 0."""
        reply = self._call(self._drive.send_text, "PM")
        try:
            mode = int(reply.split("PM=", 1)[1].strip())
        except (AttributeError, IndexError, ValueError):
            mode = None
        enabled = None if mode is None else mode in (2, 8)
        if enabled != self._power_up_enabled:
            log.info("motor %s: power-up mode PM %s: %s", self.config.probe, mode if mode is not None else f"unread ({reply!r})",
                     {True: "motor on at power-up (a second power-cycle sign)", False: "motor off at power-up",
                      None: "not known"}[enabled])
            self._power_up_enabled = enabled
            self._save_state()

    def _lose_position(self, why):
        self._pos_lost = True
        self._rec["pos_lost"].set(1, severity=MAJOR_ALARM, alarm=SOFT_ALARM)
        text = f"position lost: {why}; check where the probe is, then Set zero"
        log.warning("motor %s: %s", self.config.probe, text)
        self._error(text)
        self._save_state()

    def _lost(self, error):
        """The connection failed. A move under way is kept and followed again after the reconnect (never re-sent), its
        max_move_s still runs, and a STOP not yet answered stays pending."""
        expected = isinstance(error, (OSError, DriveError, ValueError))
        self._outage.failed(error, "reconnecting", exc_info=not expected)
        text = f"{type(error).__name__}: {error}"
        with self._lock:
            self._move_requested = None  # never sent after a reconnect
            self._zero_requested = self._clear_requested = False
            stop = self._stop_requested
        move = self._move
        if move is not None:
            move.outage = True
            text = (f"connection to the drive lost during the move to {move.target_cm:.3f} cm; the drive may stop or "
                    f"finish the move on its own; STOP works again once it answers ({text})")
        if stop:
            text = f"STOP pending: the drive is not answering; it is sent the moment it does ({text})"
        plain = move is None and not stop
        if plain:
            text = f"connection to the drive lost ({text}); reconnecting"
        self._error(text)
        if plain:
            self._loss_error = text
        self._stop_waited = stop
        if self._drive is not None:
            self._drive.close()
        self._drive = None
        self._connected = False
        self._rec["connected"].set(0)
        self._submit(Sample(time.time(), connected=False, stop_pending=stop))

    def _check_ceiling_offline(self):
        move = self._move
        if move is not None and not move.ending and time.monotonic() - move.started > self.config.max_move_s:
            move.ending = "timed out"
            with self._lock:
                self._stop_requested = True  # goes out first when the drive answers
            self._error(f"move to {move.target_cm:.3f} cm passed {self.config.max_move_s:g} s with no connection; "
                        "STOP pending, sent the moment the drive answers")
            self._submit(Sample(time.time(), connected=False, stop_pending=True))

    def _load_state(self):
        try:
            return json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log.warning("motor %s: state file %s unreadable (%s); starting without it", self.config.probe,
                        self._state_path, e)
            return {}

    def _save_state(self):
        state = {"steps_per_rev": self._steps_per_rev, "pos_lost": self._pos_lost, "zero_time": self._zero_time,
                 "zero_from": None if math.isnan(self._zero_from) else self._zero_from, "speed_rev_s": self._speed,
                 "rest_count_cm": None if math.isnan(self._rest_cm) else self._rest_cm,
                 "rest_encoder_cm": None if math.isnan(self._rest_encoder_cm) else self._rest_encoder_cm,
                 "power_cycle_time": self._power_cycle_time,
                 "restored_cm": None if math.isnan(self._restored_cm) else self._restored_cm,
                 "move_target_cm": self._move_target_cm, "power_up_enabled": self._power_up_enabled,
                 "rest_disabled": self._rest_disabled}
        try:
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(self._state_path)
        except OSError as e:
            log.warning("motor %s: state file %s not written (%s)", self.config.probe, self._state_path, e)

    #===========================================================================================================================================
    # One poll cycle: only immediate commands (RS, IE, IP, AL, ST) while the motor may move; the drive queues the
    # others during a move and answers them with '*'.

    def _cycle(self):
        drive, c = self._drive, self.config
        if self._stop_requested:
            self._call(drive.stop_now)  # a reply that does not answer ST raises: the STOP stays pending
            with self._lock:
                self._stop_requested = False
            if self._move is not None and not self._move.ending:
                self._move.ending = "stopped by STOP"
            log.info("motor %s: STOP", c.probe)
            if self._stop_waited:
                self._error("connection to the drive was lost; the pending STOP went out once it answered")

        letters = self._status_letters()
        moving = bool(MOVING_LETTERS & set(letters))
        alarm_code = self._alarm_code(letters)
        position, drive_count = self._positions()
        self._moving = moving
        now = time.monotonic()
        if alarm_code != self._last_alarm:
            if alarm_code or self._last_alarm:  # any change, at rest too, so it can be found later
                log.warning("motor %s: drive alarm %s (AL %04X) at %s cm, %s", c.probe, alarm_text(alarm_code) or "cleared",
                            alarm_code, _cm(position), "moving" if moving else "at rest")
            self._last_alarm = alarm_code
        if self._check_counts and not math.isnan(position):  # before anything below can take the counts as news
            self._check_counts = False
            self._check_power_cycle(position, drive_count, letters, moving)

        move = self._move
        if move is not None:
            if moving:
                move.still_since = math.nan
                self._watchdog(move, position, now)
                self._check_slip(position, drive_count)
            elif math.isnan(move.still_since):
                move.still_since = now  # stands: judged SETTLE_S later, as Motor_Control.py waits
            elif now - move.still_since >= SETTLE_S:
                move = self._end_move(move, position, alarm_code)

        if not moving and move is None and self._setup_pending:
            self._set_up()
            position, drive_count = self._positions()

        if (not moving and move is None and not self._check_counts and self._restore is None
                and not self._setup_pending and not math.isnan(drive_count)
                and (drive_count != self._rest_cm or self._move_target_cm is not None
                     or self._rest_disabled != ("D" in letters))):
            # for the next connect's power-cycle check, and what a power cycle at rest is restored to
            self._rest_cm, self._rest_encoder_cm = drive_count, position
            self._move_target_cm, self._rest_disabled = None, "D" in letters
            self._save_state()

        with self._lock:
            waiting = self._move_requested is not None
        if not moving and move is None and not waiting and "D" not in letters and not self._setup_pending:
            # At rest the motor is always off (no holding current: less noise during data acquisition), whatever
            # left it on: a move that ended while the IOC was away, an IOC restart, another program.
            if now - self._disable_sent >= DISABLE_RETRY_S:
                log.info("motor %s: enabled at rest (status %s); disabling", c.probe, letters)
                self._disable()

        mismatch = (not moving and move is None and not math.isnan(position)
                    and abs(position - drive_count) > c.mismatch_rev * c.cm_per_turn)
        if mismatch and not self._mismatch:
            log.warning("motor %s: encoder %.4f cm and drive count %.4f cm disagree by more than %g rev", c.probe,
                        position, drive_count, c.mismatch_rev)
        self._mismatch = mismatch

        busy = moving or move is not None
        with self._lock:
            speed, self._speed_requested = self._speed_requested, None
        if speed is not None:
            if busy or self._setup_pending:
                self._error("SPEED_SET refused: the probe is moving or the drive is not set up yet")
                self._show_speed(self._speed)
            else:
                self._set_speed(speed)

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
            if self._pos_lost:
                self._error("move refused: the position is lost (POS_LOST); Set zero first")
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
                mismatch = self._mismatch = False
        if clear:
            self._call(lambda: drive.clear_alarm)
            log.info("motor %s: alarm cleared (was %s)", c.probe, alarm_text(alarm_code) or "none")

        target_cm = self._move.target_cm if self._move is not None else math.nan
        self._submit(Sample(time.time(), True, letters, position, drive_count, alarm_code, moving, mismatch, target_cm,
                            stop_pending=self._stop_requested, slip=self._slip, pos_lost=self._pos_lost))

    def _status_letters(self):
        reply = self._call(lambda: self._drive.motor_status)
        if not isinstance(reply, str) or "RS=" not in reply:
            raise DriveError(f"status reply {reply!r}")
        return reply.split("RS=", 1)[1].strip()

    def _positions(self):
        """(encoder, drive count) in cm from IE and IP, the immediate reads Motor_Control.set_zero uses: they answer
        while the motor moves. NaN until the resolution is known."""
        values, times = [], []
        for command in ("IE", "IP"):
            reply = self._call(self._drive.send_text, command)
            times.append(time.monotonic())
            try:
                steps = int(reply.split(f"{command}=", 1)[1].strip())
            except (AttributeError, IndexError, ValueError):
                raise DriveError(f"{command} reply {reply!r}") from None
            values.append(steps / self._steps_per_rev * self.config.cm_per_turn if self._steps_per_rev else math.nan)
        self._read_gap_s = times[1] - times[0]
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
    # Commands: the old 45-degree sequence (motion/position_manager.py move_45deg_probes): enable, move, wait until it
    # stands, check the position, move again up to reissue_max times, disable.

    def _watchdog(self, move, position, now):
        """motor_recovery.py's rule: stop a move that makes no encoder progress for stall_s, and any move at
        max_move_s. A slow move that keeps going is left to finish."""
        c = self.config
        if move.ending:
            return
        if not math.isnan(position) and abs(position - move.progress_cm) > PROGRESS_CM:
            move.progress_at, move.progress_cm = now, position
        if now - move.progress_at > c.stall_s:
            self._call(self._drive.stop_now)
            move.ending = "stalled"
        elif now - move.started > c.max_move_s:
            self._call(self._drive.stop_now)
            move.ending = "timed out"

    def _start_move(self, target, position):
        c, drive = self.config, self._drive
        self._move_target_cm = target  # saved before ME: a motor on at the next connect is then not a power cycle
        self._save_state()
        enabled = self._call(lambda: drive.enable)
        if enabled is False:
            raise DriveError("enable (ME) failed")
        self._call(setattr, drive, "motor_position", target)  # DI + FP
        now = time.monotonic()
        self._move = Move(target, started=now, progress_at=now, progress_cm=position)
        self._slip, self._slip_polls = False, 0
        self._rec["error"].set("")
        log.info("motor %s: move %s -> %.3f cm", c.probe, _cm(position), target)

    def _end_move(self, move, position, alarm_code):
        """The motor stands. A move that ended short with no reason (no STOP, limit, alarm, watchdog, lost
        connection) is sent again, as the old code did; otherwise the move is over. The Move still under way, or None."""
        c = self.config
        arrived = abs(position - move.target_cm) <= ARRIVED_CM
        if (not arrived and not move.ending and not alarm_code and not move.outage and not self._slip
                and move.tries <= c.reissue_max and not math.isnan(position)):
            log.info("motor %s: move to %.3f cm stood at %.4f cm; sending it again (%d of %d)", c.probe, move.target_cm,
                     position, move.tries, c.reissue_max)
            self._call(setattr, self._drive, "motor_position", move.target_cm)
            move.tries += 1
            now = time.monotonic()
            move.started = move.progress_at = now
            move.progress_cm, move.still_since = position, math.nan
            return move
        self._move = None
        self._disable()
        if move.ending == "timed out":
            self._error(f"move to {move.target_cm:.3f} cm passed {c.max_move_s:g} s at {_cm(position)} cm; stopped")
        elif move.ending == "stalled":
            self._error(f"move to {move.target_cm:.3f} cm made no progress for {c.stall_s:g} s at {_cm(position)} cm; stopped")
        elif move.ending == "stopped by STOP":
            log.info("motor %s: stopped at %s cm on the way to %.3f cm", c.probe, _cm(position), move.target_cm)
        elif move.ending == "new destination":
            pass
        elif not arrived:
            why = (alarm_text(alarm_code) or ("the connection was lost during it" if move.outage else "")
                   or ("the motor slipped (SLIP); not sent again, check where the probe is" if self._slip else "")
                   or f"still short after {move.tries} tries")
            self._error(f"move to {move.target_cm:.3f} cm ended at {_cm(position)} cm: {why}")
        elif move.outage:
            self._rec["error"].set("")  # it arrived while the connection was down; nothing went wrong
        log.info("motor %s: move to %.3f cm ended at %s cm%s", c.probe, move.target_cm, _cm(position),
                 f" ({move.ending})" if move.ending else "")
        return None

    def _disable(self):
        self._disable_sent = time.monotonic()
        self._call(lambda: self._drive.disable)

    def _check_slip(self, position, drive_count):
        """Warn (SLIP, never stop) when the encoder falls behind the drive count during a move: the motor may be
        slipping, e.g. at a speed it cannot hold. IE and IP are read one after the other, so the distance the motor
        covers between the two replies is allowed for. The person watching decides whether to STOP."""
        c = self.config
        if math.isnan(position):
            return
        allowed = c.slip_rev * c.cm_per_turn + self._speed * c.cm_per_turn * self._read_gap_s
        lag = abs(drive_count - position)
        self._slip_polls = self._slip_polls + 1 if lag > allowed else 0
        if self._slip_polls >= SLIP_POLLS and not self._slip:
            self._slip = True
            log.warning("motor %s: encoder %.4f cm is %.4f cm (%.3f rev) off the drive count %.4f cm during the move at "
                        "%g rev/s; the motor may be slipping", c.probe, position, lag, lag / c.cm_per_turn, drive_count,
                        self._speed)

    def _set_speed(self, speed):
        """At rest: VE, read back. A speed the drive does not take (out of its range) leaves the old one."""
        c, drive = self.config, self._drive
        before = self._speed
        self._call(setattr, drive, "motor_speed", speed)
        now = self._call(lambda: drive.motor_speed)
        if abs(now - speed) > VE_STEP_REV_S:
            self._error(f"SPEED_SET {speed:g} rev/s: the drive did not take it (out of its range?); it runs at {now:g} rev/s")
            if abs(now - before) > VE_STEP_REV_S:
                self._call(setattr, drive, "motor_speed", before)
                now = self._call(lambda: drive.motor_speed)
            self._show_speed(now)
            return
        self._speed = speed
        self._show_speed(now)
        self._save_state()
        log.info("motor %s: speed %g -> %g rev/s (%.4f cm/s)", c.probe, before, speed, speed * c.cm_per_turn)

    def _show_speed(self, speed):
        """SPEED and VELO show the speed in use; SPEED_SET shows it too (no processing: that would ask again)."""
        self._rec["speed"].set(speed)
        self._rec["velo"].set(speed * self.config.cm_per_turn)
        self._rec["speed_set"].set(self._speed, process=False)

    def _set_zero(self, before):
        drive = self._drive
        self._call(lambda: drive.set_zero)  # EP0, then SP0, with its own read-back prints
        position, drive_count = self._positions()
        if position != 0 or drive_count != 0:
            self._error(f"Set zero failed: encoder {position:.4f} cm, drive {drive_count:.4f} cm after it")
            return position, drive_count
        self._zero_time, self._zero_from = time.time(), before
        self._rec["zero_time"].set(self._zero_time)
        self._rec["zero_from"].set(self._zero_from)
        self._rec["error"].set("")
        self._slip = False
        self._power_cycle_time, self._restored_cm = 0.0, math.nan
        self._show_power_cycle()
        if self._pos_lost:
            self._pos_lost = False
            self._rec["pos_lost"].set(0)
        self._save_state()
        log.info("motor %s: Set zero at %.4f cm", self.config.probe, before)
        return position, drive_count


def _cm(value):
    """A position for a message, 3 decimals, never "-0.000"."""
    return "nan" if math.isnan(value) else f"{round(value, 3) + 0.0:.3f}"


def _finite(value, default):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else default


def _both_nan(a, b):
    return isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)


def _drive_class(port):
    """Motor_Control, or a subclass that only changes its TCP port (the fake drive in tests)."""
    if port == Motor_Control.MOTOR_SERVER_PORT:
        return Motor_Control
    return type("Motor_Control", (Motor_Control,), {"MOTOR_SERVER_PORT": port})
