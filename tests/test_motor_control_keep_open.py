"""Tests of motion/Motor_Control_1D.py against the fake drive (epics_ioc/fake_applied_motion.py): the default
connection per command, and the keep_open mode the EPICS motor IOC uses. No hardware, no EPICS.

    python -m unittest tests.test_motor_control_keep_open
"""
import io
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "epics_ioc"))

from fake_applied_motion import FakeDrive  # noqa: E402

from motion.Motor_Control_1D import Motor_Control  # noqa: E402


class MotorControlTests(unittest.TestCase):
    def setUp(self):
        self.drive = FakeDrive().start()
        self.addCleanup(self.drive.close)
        self.cache = tempfile.NamedTemporaryFile(delete=False)
        self.addCleanup(Path(self.cache.name).unlink)
        self.cls = type("Motor_Control", (Motor_Control,), {"MOTOR_SERVER_PORT": self.drive.port})

    def make(self, **kwargs):
        with redirect_stdout(io.StringIO()):  # Motor_Control prints its start-up
            mc = self.cls(server_ip_addr="127.0.0.1", cm_per_turn=0.127, stop_switch_mode=2,
                          msipa_cache_fn=self.cache.name, name="P29", **kwargs)
        self.addCleanup(mc.close)
        return mc

    def test_default_opens_a_connection_per_command(self):
        mc = self.make()
        before = self.drive.connections
        for _ in range(5):
            mc.motor_status
        self.assertEqual(self.drive.connections - before, 5)
        self.assertIsNone(mc._sock)

    def test_keep_open_uses_one_connection_for_everything(self):
        mc = self.make(keep_open=True)
        mc.motor_speed = 4
        mc.enable
        mc.motor_position = 1.0
        for _ in range(20):
            self.assertIn("RS=", mc.motor_status)
        mc.clear_alarm  # sent with receive=False: its reply is still read
        self.assertIn("RS=", mc.motor_status)  # ... so this is RS's reply, not AR's
        self.assertEqual(mc.send_text("EP"), "\x00\x07*\r")  # buffered: queued while the motor moves
        self.assertEqual(mc.send_text("IE")[:5], "\x00\x07IE=")  # immediate: answered while it moves
        self.assertEqual(self.drive.connections, 1)
        self.assertEqual(self.drive.stop_switch_mode, "2")
        mc.close()
        self.assertIsNone(mc._sock)

    def test_keep_open_raises_on_a_lost_drive_then_reconnects(self):
        mc = self.make(keep_open=True)
        self.drive.offline()
        started = time.monotonic()
        with self.assertRaises(OSError):  # no retry loop: the caller decides
            mc.motor_status
        with self.assertRaises(OSError):
            mc.motor_status  # refused
        self.assertLess(time.monotonic() - started, 2)
        self.assertIsNone(mc._sock)
        self.drive.online()
        self.assertIn("RS=", mc.motor_status)
        self.assertEqual(self.drive.connections, 2)

    def test_keep_open_times_out_on_a_silent_drive(self):
        mc = self.make(keep_open=True, timeout_s=0.5)
        self.drive.stall = True
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            mc.motor_status
        self.assertLess(time.monotonic() - started, 2)
        self.assertIsNone(mc._sock)
        self.drive.stall = False
        self.assertIn("RS=", mc.motor_status)

    def test_keep_open_refuses_a_reply_to_another_command(self):
        mc = self.make(keep_open=True)
        original = self.drive.execute
        self.drive.execute = lambda command: "RS=R" if command == "SP" else original(command)  # a misrouted reply
        with self.assertRaisesRegex(ConnectionError, "does not answer 'SP'"):
            mc.send_text("SP")
        self.assertIsNone(mc._sock)

    def test_keep_open_connect_fails_when_the_first_status_times_out(self):
        self.drive.stall = True
        with self.assertRaises(TimeoutError):
            self.make(keep_open=True, timeout_s=0.5, setup=False)


if __name__ == "__main__":
    unittest.main()
