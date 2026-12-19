"""Tests of the motor IOC (epics_ioc/motor_ioc.py) against the fake drive (epics_ioc/fake_applied_motion.py).

No hardware. They need the diag_ioc package (bapsf_epics_core) and are skipped without it; the IOC tests also need
softioc and pyepics. Each IOC test starts `python -m diag_ioc` in a subprocess with a private, loopback-only EPICS
environment, the fake drive in this process, and reads and writes the PVs over CA.

    python -m unittest tests.test_motor_ioc
"""
import json
import socket
import sys
import time
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPICS_IOC = ROOT / "epics_ioc"
sys.path.insert(0, str(EPICS_IOC))

try:
    from diag_ioc.host import parse_config
except ImportError:
    raise unittest.SkipTest("needs the diag_ioc package (bapsf_epics_core)") from None
from diag_ioc.testing import IocProcess, epics_client, have, pva_available, read_pv, wait_for  # noqa: E402

from fake_applied_motion import FakeDrive  # noqa: E402

from epics_ioc.motor_ioc import MotorModule, alarm_text, parse_options  # noqa: E402

DEPLOY = EPICS_IOC / "deploy"
P = "TEST:PROBE:P29:WEST45"
FAST = 10  # the fake drive runs moves 10x faster than VE, so a 10 cm move takes about 2 s


def options(**overrides):
    values = dict(probe="P29", side="WEST45", address="127.0.0.1", cm_per_turn=0.127, stop_switch_mode=2,
                  speed_rev_s=4, state_dir="/tmp")
    values.update(overrides)
    return values


class OptionsTests(unittest.TestCase):
    def test_the_example_is_a_valid_host_config_with_a_placeholder(self):
        data = tomllib.loads((DEPLOY / "motor.toml.example").read_text(encoding="utf-8"))
        config = parse_config(data)
        self.assertTrue((DEPLOY / config.ioc.acf).is_file())
        (module,) = config.modules
        self.assertEqual((module.factory, module.listen, module.timing_log), ("epics_ioc.motor_ioc:MotorModule", None, False))
        with self.assertRaisesRegex(ValueError, "address: the placeholder '<P29 drive address>'"):
            MotorModule(module.name, module.options)
        module.options["address"] = "192.0.2.1"
        parsed = MotorModule(module.name, module.options).config
        self.assertEqual((parsed.cm_per_turn, parsed.stop_switch_mode, parsed.speed_rev_s), (0.127, 2, 4.0))
        self.assertAlmostEqual(parsed.speed_cm_s, 0.508)

    def test_bad_options_are_named(self):
        for bad, message in [
            (dict(stop_switch_mode=4), "stop_switch_mode must be 1, 2 or 3"),
            (dict(speed_rev_s=0), "speed_rev_s must be a positive number"),
            (dict(side="west45"), "side must be upper-case"),
            (dict(typo=1), "unknown keys"),
            (dict(stall_s=0), "stall_s must be a positive number"),
            (dict(power_on_speed_rev_s=10), "power_on_speed_rev_s was removed"),
            (dict(disable_after_move=False), "disable_after_move was removed"),
            (dict(max_speed_rev_s=3), "max_speed_rev_s must not be below speed_rev_s"),
            (dict(min_speed_rev_s=5), "min_speed_rev_s must not be above speed_rev_s"),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                parse_options(options(**bad))
        with self.assertRaisesRegex(ValueError, r"missing keys \['cm_per_turn'\]"):
            parse_options({k: v for k, v in options().items() if k != "cm_per_turn"})

    def test_alarm_text(self):
        self.assertEqual(alarm_text(0), "")
        self.assertEqual(alarm_text(0x0004), "CW limit")
        self.assertEqual(alarm_text(0x1002), "CCW limit, no move")


@unittest.skipUnless(have("softioc", "epics"), "needs softioc and pyepics")
class IocTests(unittest.TestCase):
    """One fake drive and one IOC per test."""

    drive_kwargs = dict(speed_scale=FAST, cw_limit_cm=30, ccw_limit_cm=-40, velocity=4.0)  # set up, not power-cycled
    extra_options = ""
    writers = None  # HAG hosts in the test ACF; None: this host
    saved_state = None  # the IOC's state file before it starts; None: none

    def setUp(self):
        self.epics = epics_client()
        self.drive = FakeDrive(**self.drive_kwargs).start()
        self.addCleanup(self.drive.close)
        self.state = self.enterContext(_TempDir())
        if self.saved_state is not None:
            (Path(self.state) / "P29_WEST45_state.json").write_text(json.dumps(self.saved_state), encoding="utf-8")
        self.ioc = IocProcess(self.config_text(), f"{P}:RBV", python_path=[ROOT])
        writers = self.writers if self.writers is not None else [socket.gethostname(), "localhost"]
        (self.ioc.dir / "motor.acf").write_text(_acf(writers), encoding="utf-8")
        self.enterContext(self.ioc)
        self.wait_value("CONNECTED", 1)

    def config_text(self):
        return f"""
[ioc]
name = "{P}:IOC"
acf = "motor.acf"

[[module]]
name = "motor"
factory = "epics_ioc.motor_ioc:MotorModule"
prefix = "{P}"
stale_seconds = 3
timing_log = false

[module.options]
probe = "P29"
side = "WEST45"
address = "127.0.0.1"
port = {self.drive.port}
cm_per_turn = 0.127
stop_switch_mode = 2
speed_rev_s = 4
state_dir = "{self.state}"
timeout_s = 1.0
max_speed_rev_s = 15
{self.extra_options}
"""

    # -- helpers ------------------------------------------------------------------------------------------------------
    def get(self, name, as_string=False):
        return read_pv(f"{P}:{name}", as_string=as_string, ioc=self.ioc)["value"]

    def put(self, name, value):
        """True if the IOC took the write."""
        pv = self.epics.get_pv(f"{P}:{name}", connect=True, timeout=5)
        return pv.put(value, wait=True, timeout=5) == 1

    def wait_value(self, name, expected, timeout=15, tol=None):
        def check():
            value = self.get(name)
            return abs(value - expected) <= tol if tol is not None else value == expected
        try:
            wait_for(check, timeout, f"{name} = {expected}")
        except AssertionError as e:
            raise AssertionError(f"{e}; last {name} = {self.get(name)}\n{self.ioc.log()}") from None

    def move(self, cm):
        """Write VAL and wait until the drive got the feed (FP), so a DMOV read after it is this move's."""
        feeds = len(self.sent("FP"))
        self.assertTrue(self.put("VAL", cm))
        try:
            wait_for(lambda: len(self.sent("FP")) > feeds, 5, f"the move to {cm}")
        except AssertionError as e:
            raise AssertionError(f"{e}; ERROR {self.get('ERROR', as_string=True)!r}\n{self.ioc.log()}") from None

    def refused(self, name, value, text):
        """Write `name` and check the IOC refused it: ERROR says why. (A refused CA put still completes.)"""
        self.put(name, value)
        self.wait_value_text("ERROR", text)

    def wait_value_text(self, name, text, timeout=5):
        try:
            wait_for(lambda: text in self.get(name, as_string=True), timeout, f"{text!r} in {name}")
        except AssertionError as e:
            raise AssertionError(f"{e}; {name} = {self.get(name, as_string=True)!r}") from None

    def sent(self, *names):
        return [c for c in self.drive.commands if c[:2] in names]

    # -- tests --------------------------------------------------------------------------------------------------------
    def test_start_reads_only_and_sets_the_drive_up_like_motor_control(self):
        self.assertEqual(self.get("DMOV"), 1)
        self.assertEqual(self.get("RBV"), 0)
        self.assertEqual(self.get("PROBE", as_string=True), "P29")
        self.assertEqual(self.get("SIDE", as_string=True), "WEST45")
        self.assertEqual(self.get("STOP_SWITCH_MODE"), 2)
        self.assertEqual(self.drive.stop_switch_mode, "2")  # DL2, sent by Motor_Control's start-up
        self.assertEqual(self.drive.velocity, 4.0)
        self.assertFalse(self.drive.enabled)
        self.assertEqual(self.sent("ME", "FP", "DI", "EP0", "SP0"), [])  # no enable, move or zeroing at start

    def test_one_connection_stays_open(self):
        self.drive.place(1.0)
        self.move(2.0)
        self.wait_value("DMOV", 1)
        self.assertGreater(len(self.sent("RS")), 5)
        self.assertEqual(self.drive.connections, 1)

    def test_a_move_arrives_then_the_motor_is_disabled(self):
        self.drive.place(1.0)
        self.move(6.0)
        self.wait_value("DMOV", 0, timeout=5)
        self.assertEqual(self.get("TARGET"), 6.0)
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 6.0, places=3)
        self.assertAlmostEqual(self.get("TARGET"), 6.0, places=3)  # at rest: the drive's own count
        self.assertFalse(self.drive.enabled)
        self.assertEqual(self.sent("ME", "FP", "MD"), ["ME", "FP", "MD"])
        self.assertEqual(self.get("ERROR", as_string=True), "")

    def test_stop_from_any_client_stops_the_move(self):
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        time.sleep(0.5)
        self.assertTrue(self.put("STOP", 1))
        self.wait_value("DMOV", 1, timeout=5)
        stopped_at = self.get("RBV")
        self.assertLess(stopped_at, 20)
        time.sleep(0.5)
        self.assertEqual(self.get("RBV"), stopped_at)
        self.assertFalse(self.drive.moving)
        self.assertIn("ST", self.sent("ST"))

    def test_a_new_destination_while_moving_stops_then_moves_there(self):
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        time.sleep(0.3)
        self.move(-2.0)
        self.wait_value("TARGET", -2.0, timeout=5)
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), -2.0, places=3)
        feeds = [c for c in self.drive.commands if c[:2] in ("FP", "ST")]
        self.assertEqual(feeds, ["FP", "ST", "FP"])

    def test_set_zero_at_rest_and_refused_while_moving(self):
        self.drive.place(3.0)
        self.wait_value("RBV", 3.0, tol=1e-3)
        self.assertTrue(self.put("SET_ZERO", 1))
        self.wait_value("RBV", 0)
        self.assertAlmostEqual(self.get("ZERO_FROM"), 3.0, places=3)
        self.assertGreater(self.get("ZERO_TIME"), 0)
        self.assertEqual(self.get("DRIVE_RBV"), 0)
        saved = json.loads((Path(self.state) / "P29_WEST45_state.json").read_text())  # kept for an IOC restart
        self.assertAlmostEqual(saved["zero_from"], 3.0, places=3)
        self.assertEqual(saved["zero_time"], self.get("ZERO_TIME"))

        self.move(10.0)
        self.wait_value("MOVN", 1, timeout=5)
        self.refused("SET_ZERO", 1, "SET_ZERO: refused")
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 10.0, places=3)  # not zeroed on the way

    def test_a_limit_switch_stops_the_move_and_clear_alarm_lets_it_back(self):
        self.drive.place(28.0)
        self.move(35.0)
        self.wait_value("LIM_CW", 1)
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 30.0, places=2)
        self.assertEqual(self.get("ALARM", as_string=True), "CW limit")
        self.assertIn("CW limit", self.get("ERROR", as_string=True))
        self.assertTrue(self.put("CLEAR_ALARM", 1))
        self.wait_value("ALARM_CODE", 0)
        self.move(25.0)
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 25.0, places=3)

    def test_a_lost_drive_refuses_moves_and_the_move_is_followed_not_resent_after_it_returns(self):
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        self.drive.offline()
        self.wait_value("CONNECTED", 0)
        self.wait_value_text("ERROR", "may stop or finish the move")
        self.refused("VAL", 1.0, "VAL: refused, the drive is not connected")
        feeds = len(self.sent("FP"))
        self.drive.online()
        self.wait_value("CONNECTED", 1, timeout=20)
        self.assertEqual(self.get("RECONNECTS"), 1)
        self.wait_value("DMOV", 1, timeout=15)
        self.assertEqual(len(self.sent("FP")), feeds)
        self.assertFalse(self.drive.enabled)  # disabled once it stood, as after any move
        self.assertEqual(self.get("POS_LOST"), 0)  # a lost network keeps the counts: no power cycle

    def test_a_stop_while_the_drive_is_unreachable_waits_and_goes_first(self):
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        self.drive.offline()
        self.wait_value("CONNECTED", 0)
        self.assertTrue(self.put("STOP", 1))
        self.wait_value("STOP_PENDING", 1, timeout=5)
        commands = len(self.drive.commands)
        self.drive.online()
        self.wait_value("STOP_PENDING", 0, timeout=20)
        after = [c for c in self.drive.commands[commands:] if c[:2] not in ("RS", "IF")]
        self.assertEqual(after[0], "ST")  # before any read of the new connection but its RS + IFD
        self.wait_value("DMOV", 1)
        self.assertLess(self.get("RBV"), 24.0)

    def test_a_drive_that_stops_answering_is_not_connected(self):
        self.drive.stall = True  # accepts connections, never replies
        self.wait_value("CONNECTED", 0)
        self.wait_value_text("ERROR", "connection to the drive lost")
        self.drive.stall = False
        wait_for(lambda: self.get("ERROR", as_string=True) == "", 20, "ERROR cleared")  # a plain loss is over
        self.drive.stall = True
        self.wait_value("CONNECTED", 0)
        self.refused("VAL", 1.0, "VAL: refused, the drive is not connected")
        self.drive.stall = False
        self.wait_value("CONNECTED", 1, timeout=20)
        self.assertEqual(self.sent("FP"), [])
        self.assertIn("VAL: refused", self.get("ERROR", as_string=True))  # anything newer than the loss stays

    def saved(self, key, value, tol=None):
        state = Path(self.state) / "P29_WEST45_state.json"

        def check():
            saved = json.loads(state.read_text()).get(key) if state.exists() else None
            return saved == value if tol is None or saved is None else abs(saved - value) <= tol
        wait_for(check, 10, f"{key} = {value} saved")

    def test_a_power_cycle_at_rest_is_restored(self):
        self.drive.place(5.0)
        self.wait_value("RBV", 5.0, tol=1e-3)
        self.saved("rest_count_cm", 5.0, tol=1e-3)
        self.drive.power_cycle()
        self.drive.alarm = 0x0040  # came back with an alarm that is not a limit switch
        self.wait_value("RECONNECTS", 1, timeout=20)
        self.wait_value("POWER_CYCLED", 1, timeout=10)
        self.assertAlmostEqual(self.get("RBV"), 5.0, places=3)  # written back
        self.assertAlmostEqual(self.get("RESTORED"), 5.0, places=3)
        self.assertEqual(self.get("POS_LOST"), 0)
        self.wait_value("ALARM_CODE", 0)  # cleared
        self.assertEqual(self.drive.velocity, 4.0)  # speed set again
        self.move(6.0)  # moves work at once
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 6.0, places=3)
        self.assertTrue(self.put("SET_ZERO", 1))
        self.wait_value("POWER_CYCLED", 0)  # the note goes with Set zero

    def test_a_power_cycle_during_a_move_loses_the_position_until_set_zero(self):
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        self.drive.power_cycle()
        self.wait_value("RECONNECTS", 1, timeout=20)
        self.wait_value("POS_LOST", 1, timeout=5)
        self.assertEqual(self.get("POWER_CYCLED"), 0)
        self.assertEqual(read_pv(f"{P}:RBV")["severity"], 3)  # INVALID: a count since the power cycle
        self.assertIn("during the move", self.get("ERROR", as_string=True))
        self.refused("VAL", 1.0, "POS_LOST")
        self.wait_value("DMOV", 1)
        self.assertTrue(self.put("SET_ZERO", 1))
        self.wait_value("POS_LOST", 0)
        self.move(1.0)
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 1.0, places=3)

    def test_speed_set_at_rest_is_kept_and_refused_below_the_lowest_or_while_moving(self):
        self.assertEqual((self.get("SPEED"), self.get("SPEED_SET")), (4.0, 4.0))
        self.assertTrue(self.put("SPEED_SET", 2.5))
        self.wait_value("SPEED", 2.5, tol=1e-3)
        self.assertAlmostEqual(self.get("VELO"), 2.5 * 0.127, places=4)
        self.assertEqual(self.drive.velocity, 2.5)
        saved = json.loads((Path(self.state) / "P29_WEST45_state.json").read_text())  # kept for an IOC restart
        self.assertEqual(saved["speed_rev_s"], 2.5)
        self.refused("SPEED_SET", 0.1, "lowest allowed speed")
        self.refused("SPEED_SET", 16.0, "highest allowed speed")
        self.assertEqual(self.drive.velocity, 2.5)
        self.move(25.0)
        self.wait_value("MOVN", 1, timeout=5)
        self.refused("SPEED_SET", 3.0, "SPEED_SET: refused while the probe moves")
        self.wait_value("DMOV", 1)
        self.assertEqual(self.drive.velocity, 2.5)

    def test_a_move_by_another_program_while_disconnected_is_not_a_power_cycle(self):
        """J 12-14: the old Motor_Control_1D run against the drive moved it and the IOC reconnected. Only counts at 0
        with the motor on (PM 2) can be a power cycle; anything else keeps the drive's counts, never restores."""
        self.drive.place(5.0)
        self.saved("rest_count_cm", 5.0, tol=1e-3)
        self.saved("power_up_enabled", True)
        for where, motor_on in ((3.0, True), (0.0, False)):  # left on somewhere else; moved to 0 and switched off
            with self.subTest(where=where, motor_on=motor_on):
                self.drive.offline()
                self.wait_value("CONNECTED", 0)
                self.drive.place(where)
                self.drive.enabled = motor_on
                self.drive.online()
                self.wait_value("CONNECTED", 1, timeout=20)
                self.wait_value("RBV", where, tol=1e-3)
                self.wait_value("ENABLED", 0, timeout=10)  # switched off at rest as always
                self.saved("rest_count_cm", where, tol=1e-3)  # the drive's counts kept and taken as the new rest
                self.assertEqual((self.get("POWER_CYCLED"), self.get("POS_LOST")), (0, 0))
                self.assertEqual([c for c in self.sent("EP", "SP") if len(c) > 2], [])  # no position written back

    def test_a_power_cycle_at_count_0_is_told_by_the_motor_on_and_a_pressed_limit_stays(self):
        self.saved("rest_disabled", True)
        self.saved("power_up_enabled", True)
        self.assertEqual(self.get("DRIVE_RBV"), 0)
        self.drive.power_cycle()  # PM 2: comes back with the motor on, counts 0 as before
        self.drive.alarm = 0x0002  # CCW limit switch pressed
        self.wait_value("RECONNECTS", 1, timeout=20)
        self.wait_value("POWER_CYCLED", 1, timeout=10)
        self.assertEqual(self.get("POS_LOST"), 0)
        self.assertEqual(self.get("ALARM_CODE"), 2)  # a pressed limit switch is not cleared
        self.wait_value("ENABLED", 0, timeout=10)  # and switched off

    def test_a_motor_found_enabled_at_rest_is_disabled(self):
        self.wait_value("ENABLED", 0)
        self.drive.enabled = True  # e.g. left on by another program, or a move that ended while the IOC was away
        self.wait_value("ENABLED", 1, timeout=5)
        self.wait_value("ENABLED", 0, timeout=10)
        self.assertFalse(self.drive.enabled)

    def test_encoder_and_drive_disagree_is_a_warning(self):
        self.drive.mismatch_steps = 2000  # 0.1 rev
        self.wait_value("POS_MISMATCH", 1)
        self.move(1.0)  # warned about, not refused (as acquisition/motor_recovery.py)
        self.wait_value("DMOV", 1)

    def test_only_command_records_are_writable(self):
        for name in ("VAL", "STOP", "SET_ZERO", "CLEAR_ALARM", "SPEED_SET"):
            self.assertTrue(self.epics.get_pv(f"{P}:{name}", connect=True, timeout=5).write_access, name)
        for name in ("RBV", "DMOV", "TARGET", "CONNECTED", "ERROR", "SPEED", "SLIP"):
            self.assertFalse(self.epics.get_pv(f"{P}:{name}", connect=True, timeout=5).write_access, name)

    @unittest.skipUnless(pva_available(), "needs p4p and kernel IPv6")
    def test_pva_reads_and_moves(self):
        from p4p.client.thread import Context
        with Context("pva") as ctx:
            self.assertEqual(ctx.get(f"{P}:DMOV"), 1)
            ctx.put(f"{P}:VAL", 2.0, wait=True)
        wait_for(lambda: self.sent("FP"), 5, "the move")
        self.wait_value("DMOV", 1)
        self.assertAlmostEqual(self.get("RBV"), 2.0, places=3)


class WatchdogTests(IocTests):
    """A move whose encoder stops making progress is stopped by the watchdog; a slow one that keeps going is not."""
    drive_kwargs = dict(speed_scale=0.1, velocity=4.0)  # 10x slower than VE: 1 cm takes about 20 s
    extra_options = "stall_s = 2.0"

    def test_a_slow_move_that_keeps_going_is_left_alone_and_a_stuck_one_is_stopped(self):
        self.move(1.0)
        time.sleep(4)  # longer than stall_s: still progressing, so not stopped
        self.assertEqual(self.get("DMOV"), 0)
        self.assertEqual(self.sent("ST"), [])
        self.assertEqual(self.get("SLIP"), 0)
        self.drive.mismatch_steps = -4000  # the encoder falls 0.2 rev behind: warned about, the move goes on
        self.wait_value("SLIP", 1)
        self.assertEqual(self.get("DMOV"), 0)
        self.assertEqual(self.sent("ST"), [])
        self.drive.jam = True
        self.wait_value("DMOV", 1, timeout=10)
        self.wait_value_text("ERROR", "made no progress for 2 s")
        self.assertEqual(len(self.sent("ST")), 1)
        self.assertFalse(self.drive.enabled)


for _name in [n for n in vars(IocTests) if n.startswith("test_")]:
    setattr(WatchdogTests, _name, None)  # run only its own test


class PoweredUpAtStartTests(IocTests):
    """Counts at 0 where the IOC's state file says the drive stood elsewhere: power-cycled while the IOC was down,
    restored at start."""
    drive_kwargs = dict(speed_scale=FAST)  # counts 0: just powered up
    saved_state = {"steps_per_rev": 20000, "rest_count_cm": 5.0, "rest_encoder_cm": 5.0}

    def test_restored_at_start(self):
        self.wait_value("POWER_CYCLED", 1)
        self.assertAlmostEqual(self.get("RBV"), 5.0, places=3)
        self.assertEqual(self.get("POS_LOST"), 0)


for _name in [n for n in vars(IocTests) if n.startswith("test_")]:
    setattr(PoweredUpAtStartTests, _name, None)


class AccessTests(IocTests):
    """A host not listed in the ACF cannot write, not even the commands."""
    writers = ["some-other-host"]

    def test_an_unlisted_host_cannot_move(self):
        for name in ("VAL", "STOP", "SET_ZERO", "CLEAR_ALARM", "SPEED_SET"):
            self.assertFalse(self.epics.get_pv(f"{P}:{name}", connect=True, timeout=5).write_access, name)


for _name in [n for n in vars(IocTests) if n.startswith("test_")]:
    setattr(AccessTests, _name, None)


def _acf(hosts):
    listed = ",\n".join(f'\t"{h}"' for h in hosts)
    text = (DEPLOY / "motor.acf").read_text(encoding="utf-8")
    start = text.index("HAG(MOTOR_WRITERS) {")
    end = text.index("}", start)
    return text[:start] + "HAG(MOTOR_WRITERS) {\n" + listed + "\n" + text[end:]


class _TempDir:
    def __enter__(self):
        import tempfile
        self._dir = tempfile.TemporaryDirectory()
        return self._dir.name

    def __exit__(self, *exc):
        self._dir.cleanup()



if __name__ == "__main__":
    unittest.main()
