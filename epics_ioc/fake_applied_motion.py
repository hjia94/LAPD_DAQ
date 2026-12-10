"""A fake Applied Motion stepper drive on a TCP port, for testing the motor IOC without hardware.

It answers the eSCL commands motion/Motor_Control_1D.py sends, framed the way that driver frames them:
b"\\x00\\x07" + command + b"\\r" in, the same header + reply + b"\\r" out. One command per connection (the driver's
default) and a connection kept open for every command (its keep_open mode) both work; `connections` counts them.

Immediate commands (RS, IE, IP, AL, IV, ST, SK, IF, AR) are answered at once. The others are buffered: while a move
runs the real drive queues them and answers '*'; this fake answers '*' and drops them (a client must not send them
then).

Motion is simulated in time: a feed (FP) moves the position at VE rev/s until it reaches the target, a limit
switch, or a stop (ST). A limit switch stops the move and raises the alarm bit the drive reports for it
(AL 0002 CCW, 0004 CW: Applied Motion Host Command Reference). Positive steps are the CW direction here.

    with FakeDrive(cw_limit_cm=10, ccw_limit_cm=-40) as drive:
        Motor_Control(server_ip_addr="127.0.0.1", ...)  # with MOTOR_SERVER_PORT = drive.port

Test hooks: drive.offline() drops every connection and refuses new ones (a drive that is off or unplugged),
drive.online() takes them again, drive.power_cycle() comes back with position 0 and the power-up speed, drive.stall = True accepts but never answers, drive.jam = True freezes a running move, drive.mismatch_steps puts the
encoder off the drive's count.
"""
import socket
import threading
import time

HEADER = b"\x00\x07"
STEPS_PER_REV = 20000
ALARM_CCW_LIMIT = 0x0002
ALARM_CW_LIMIT = 0x0004
ALARM_NO_MOVE = 0x1000  # a feed while the motor is disabled
IMMEDIATE = {"RS", "IE", "IP", "AL", "IV", "ST", "SK", "IF", "AR"}
POWER_ON_VELOCITY = 10.0  # VE after power-up (the old 45-degree code's hint, Motor_Control_1D.py)


class FakeDrive:
    def __init__(self, port=0, cm_per_turn=0.127, cw_limit_cm=None, ccw_limit_cm=None, speed_scale=1.0,
                 velocity=POWER_ON_VELOCITY):
        """Limits in cm (None: no switch). speed_scale > 1 runs moves faster than VE (shorter tests); < 1 slower.
        velocity: VE at start; the default is a drive just powered up, any other value one that has been set up."""
        self.cm_per_turn = cm_per_turn
        self.cw_limit = None if cw_limit_cm is None else self.cm_to_steps(cw_limit_cm)
        self.ccw_limit = None if ccw_limit_cm is None else self.cm_to_steps(ccw_limit_cm)
        self.speed_scale = speed_scale
        self.stall = False
        self.jam = False  # a running move stops advancing but the drive still reports motion (a stuck probe)
        self.mismatch_steps = 0
        self.power_up_mode = 2  # PM: 2 = SCL, motor on at power-up (as P29); 5 = motor off
        self.commands = []  # every command received, in order
        self.connections = 0  # connections accepted
        self._open = set()  # connections being served
        self.enabled = False
        self.velocity = velocity  # VE, rev/s
        self.alarm = 0
        self.stop_switch_mode = None
        self._lock = threading.Lock()
        self._position = 0.0  # steps, at _since
        self._since = time.monotonic()
        self._target = None  # steps, while a feed is running
        self._distance = 0
        self._requested_port = port
        self._server = None
        self._closing = False
        self._thread = None

    # -- unit helpers for tests ------------------------------------------------------------------------------------
    def cm_to_steps(self, cm):
        return int(round(cm / self.cm_per_turn * STEPS_PER_REV))

    def steps_to_cm(self, steps):
        return steps / STEPS_PER_REV * self.cm_per_turn

    @property
    def position_cm(self):
        with self._lock:
            return self.steps_to_cm(self._now_position())

    @property
    def moving(self):
        with self._lock:
            self._now_position()
            return self._target is not None

    def power_cycle(self):
        """Power off and on: connections drop, the motor stops where it is, and the drive comes back with its
        power-up state: position counts 0 (wherever the motor is), VE default, motor on if power_up_mode is 2 or 8
        (P29's drive powers up with the motor on), no alarm."""
        self.close()
        with self._lock:
            self._now_position()
            self._target, self._position, self._since = None, 0.0, time.monotonic()
        self.velocity, self.alarm, self.mismatch_steps = POWER_ON_VELOCITY, 0, 0
        self.enabled = self.power_up_mode in (2, 8)
        self.start()

    def place(self, cm):
        """Put the motor at `cm` with no move (as if moved by hand while off)."""
        with self._lock:
            self._position, self._since, self._target = float(self.cm_to_steps(cm)), time.monotonic(), None

    # -- server -------------------------------------------------------------------------------------------------------
    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def start(self):
        self._server = socket.create_server(("127.0.0.1", self._requested_port))
        self._requested_port = self._server.getsockname()[1]
        self._closing = False
        self._thread = threading.Thread(target=self._serve, args=(self._server,), name="fake-drive", daemon=True)
        self._thread.start()
        return self

    @property
    def port(self):
        return self._requested_port

    def offline(self):
        """Stop listening: connections are refused, like a drive whose port is closed."""
        self.close()

    def online(self):
        """Listen again on the same port, with the motor where it was."""
        self.start()

    def close(self):
        self._closing = True
        if self._server is not None:
            self._server.close()
            self._server = None
        for conn in list(self._open):
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None

    def _serve(self, server):
        server.settimeout(0.2)
        while not self._closing:
            try:
                conn, _ = server.accept()
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            self.connections += 1
            self._open.add(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            self._serve_connection(conn)
        finally:
            self._open.discard(conn)
            conn.close()

    def _serve_connection(self, conn):
        conn.settimeout(60)
        buffer = b""
        while not self._closing:
            try:
                data = conn.recv(1024)
            except OSError:
                return
            if not data:
                return
            buffer += data
            while b"\r" in buffer:
                frame, buffer = buffer.split(b"\r", 1)
                if frame.startswith(HEADER):
                    frame = frame[len(HEADER):]
                command = frame.decode("ascii", "replace")
                if self.stall:
                    time.sleep(30)
                    return
                reply = self.execute(command)
                try:
                    conn.sendall(HEADER + reply.encode("ascii") + b"\r")
                except OSError:
                    return

    # -- the drive ----------------------------------------------------------------------------------------------------
    def _now_position(self):
        """Advance the simulated move to now; called with the lock held."""
        now = time.monotonic()
        if self._target is not None and not self.jam:
            rate = self.velocity * STEPS_PER_REV * self.speed_scale
            direction = 1 if self._target > self._position else -1
            position = self._position + direction * rate * (now - self._since)
            if (position - self._target) * direction >= 0:
                position, self._target = float(self._target), None
            if self.cw_limit is not None and position >= self.cw_limit and direction > 0:
                position, self._target = float(self.cw_limit), None
                self.alarm |= ALARM_CW_LIMIT
            if self.ccw_limit is not None and position <= self.ccw_limit and direction < 0:
                position, self._target = float(self.ccw_limit), None
                self.alarm |= ALARM_CCW_LIMIT
            self._position = position
        self._since = now
        return int(round(self._position))

    def status_letters(self):
        with self._lock:
            self._now_position()
            moving = self._target is not None
        letters = ""
        if self.alarm:
            letters += "A"
        if not self.enabled:
            letters += "D"
        if moving:
            letters += "FM"
        elif self.enabled:
            letters += "P"
        if self.enabled and not self.alarm:
            letters += "R"
        return letters

    def execute(self, command):
        self.commands.append(command)
        name, arg = command[:2].upper(), command[2:]
        with self._lock:
            position = self._now_position()
            moving = self._target is not None
        if moving and name not in IMMEDIATE:
            return "*"
        if name == "RS":
            return "RS=" + self.status_letters()
        if name == "EP":
            if arg:
                return self._set_position(int(arg))
            return f"EP={position + self.mismatch_steps}"
        if name == "SP":
            if arg:
                return self._set_position(int(arg))
            return f"SP={position}"
        if name == "IE":
            return f"IE={position + self.mismatch_steps}"
        if name == "IP":
            return f"IP={position}"
        if name in ("ER", "EG"):
            return "%" if arg else f"{name}={STEPS_PER_REV}"
        if name == "PM":
            return f"PM={self.power_up_mode}"
        if name == "VE":
            if arg:
                self.velocity = float(arg)
                return "%"
            return f"VE={self.velocity:.4f}"
        if name == "IV":
            return f"IV={self.velocity * 60 if self.moving else 0:.2f}"
        if name == "AL":
            return f"AL={self.alarm:04X}"
        if name == "AR":
            self.alarm = 0
            return "%"
        if name == "ME":
            self.enabled = True
            return "%"
        if name == "MD":
            with self._lock:
                self._now_position()
                self._target = None  # disabling stops the motor
            self.enabled = False
            return "%"
        if name == "DI":
            self._distance = int(arg)
            return "%"
        if name == "FP":
            return self._feed()
        if name in ("ST", "SK"):
            with self._lock:
                self._now_position()
                self._target = None
            return "%"
        if name == "DL":
            self.stop_switch_mode = arg
            return "%"
        if command.upper() == "IFD" or name in ("AC", "DE", "RE"):
            return "%"
        return "?"

    def _set_position(self, steps):
        with self._lock:
            self._now_position()
            if self._target is not None:
                return "?"  # not while moving
            self._position = float(steps)
            self.mismatch_steps = 0
        return "%"

    def _feed(self):
        with self._lock:
            position = self._now_position()
            if not self.enabled:
                self.alarm |= ALARM_NO_MOVE
                return "%"
            target = self._distance
            if target > position and self.cw_limit is not None and position >= self.cw_limit:
                self.alarm |= ALARM_CW_LIMIT
                return "%"
            if target < position and self.ccw_limit is not None and position <= self.ccw_limit:
                self.alarm |= ALARM_CCW_LIMIT
                return "%"
            self._target = target if target != position else None
        return "%"
