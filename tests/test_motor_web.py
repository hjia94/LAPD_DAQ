"""Tests of the motor page server (epics_ioc/motor_web.py).

Command handling and the page's rules run without EPICS. PageTests start the fake drive and the motor IOC as
tests.test_motor_ioc does, then the page server in this process (Starlette's TestClient), and drive the motor through
the page's WebSocket, the way a browser would. Skipped without diag_ioc, softioc, pyepics or fastapi.

    python -m unittest tests.test_motor_web
"""
import asyncio
import json
import time
import unittest

from tests import test_motor_ioc as ioc_tests
from tests.test_motor_ioc import DEPLOY, P, have

from epics_ioc import motor_web

def drives():
    return {"P29:WEST45": motor_web.Drive("P29:WEST45", "P29", "WEST45", P)}


class FakeChannels:
    def __init__(self, ok=True):
        self.puts, self.ok = [], ok

    async def put(self, key, suffix, value):
        self.puts.append((key, suffix, value))
        return self.ok


def command(hub, channels, limiter, **fields):
    return asyncio.run(motor_web.handle_command(json.dumps(fields), "10.0.0.5", hub, channels, limiter))


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.hub = motor_web.Hub(drives(), clock=lambda: 1000.0)
        self.hub.linked["P29:WEST45"] = True
        for suffix, value in (("DMOV", 1), ("MOVN", 0), ("RBV", 2.5), ("TARGET", 2.5)):
            self.hub.values["P29:WEST45"][suffix] = {"v": value, "sev": 0}
        self.channels = FakeChannels()
        self.limiter = motor_web.RateLimiter(motor_web.COMMAND_RATE_PER_S, motor_web.COMMAND_BURST)

    def send(self, **fields):
        return command(self.hub, self.channels, self.limiter, drive="P29:WEST45", id=7, **fields)

    def moving(self):
        self.hub.values["P29:WEST45"]["DMOV"]["v"] = 0
        self.hub.values["P29:WEST45"]["TARGET"]["v"] = 4.0

    def test_a_move_at_rest_is_put_and_recorded_with_the_sender(self):
        self.assertEqual(self.send(cmd="move", value=3.25), {"kind": "result", "id": 7, "ok": True, "message": "sent"})
        self.assertEqual(self.channels.puts, [("P29:WEST45", "VAL", 3.25)])
        self.assertEqual(self.hub.last_command["P29:WEST45"],
                         {"what": "move to 3.250 cm", "by": "10.0.0.5", "at": 1000.0, "ok": True})

    def test_a_move_while_moving_needs_a_confirmation(self):
        self.moving()
        reply = self.send(cmd="move", value=1)
        self.assertEqual(reply["kind"], "confirm")
        self.assertIn("moving to 4.000 cm", reply["message"])
        self.assertEqual(self.channels.puts, [])
        self.assertTrue(self.send(cmd="move", value=1, confirm=True)["ok"])
        self.assertEqual(self.channels.puts, [("P29:WEST45", "VAL", 1.0)])

    def test_stop_while_moving_needs_no_confirmation(self):
        self.moving()
        self.assertTrue(self.send(cmd="stop")["ok"])
        self.assertEqual(self.channels.puts, [("P29:WEST45", "STOP", 1)])

    def test_set_zero_and_speed_are_refused_while_moving(self):
        self.assertTrue(self.send(cmd="speed", value=2.5)["ok"])
        self.assertEqual(self.channels.puts, [("P29:WEST45", "SPEED_SET", 2.5)])
        self.moving()
        self.assertIn("refused while the probe moves", self.send(cmd="zero")["message"])
        self.assertIn("only be changed at rest", self.send(cmd="speed", value=3)["message"])
        self.assertEqual(len(self.channels.puts), 1)

    def test_bad_commands_are_answered_not_raised(self):
        for fields, text in [(dict(cmd="jump"), "unknown drive or command"), (dict(cmd="move", value="far"), "must be a number"),
                             (dict(cmd="move", value=float("nan")), "must be a number")]:
            with self.subTest(fields=fields):
                self.assertIn(text, self.send(**fields)["message"])
        self.assertEqual(asyncio.run(motor_web.handle_command("[", "a", self.hub, self.channels, self.limiter))["message"],
                         "not a command")
        self.assertEqual(self.channels.puts, [])

    def test_nothing_is_sent_while_the_ioc_is_unreachable(self):
        self.hub.linked["P29:WEST45"] = False
        self.assertEqual(self.send(cmd="stop")["message"], "the IOC cannot be reached")
        self.assertEqual(self.channels.puts, [])

    def test_the_rate_limit_never_holds_back_stop(self):
        replies = [self.send(cmd="clear")["ok"] for _ in range(motor_web.COMMAND_BURST + 3)]
        self.assertEqual(replies.count(False), 3)
        self.assertTrue(self.send(cmd="stop")["ok"])

    def test_a_write_the_ioc_did_not_take_is_shown_as_not_taken(self):
        self.channels.ok = False
        self.assertFalse(self.send(cmd="clear")["ok"])
        self.assertFalse(self.hub.last_command["P29:WEST45"]["ok"])


class ConfigTests(unittest.TestCase):
    def test_the_ioc_example_config_names_the_drive(self):
        loaded = motor_web.load_drives([DEPLOY / "motor.toml.example"])
        self.assertEqual(list(loaded), ["P29:WEST45"])
        self.assertEqual(loaded["P29:WEST45"].prefix, "LAPD:PROBE:P29:WEST45")

    def test_same_origin(self):
        self.assertTrue(motor_web.same_origin({"host": "lab:8443", "origin": "https://lab:8443"}))
        self.assertTrue(motor_web.same_origin({"host": "lab"}))
        self.assertFalse(motor_web.same_origin({"host": "lab", "origin": "https://elsewhere.example"}))


@unittest.skipUnless(have("softioc", "epics", "fastapi", "httpx"), "needs softioc, pyepics, fastapi and httpx")
class PageTests(ioc_tests.IocTests):
    """The fake drive, the IOC, and the page server; a 'browser' is a WebSocket of Starlette's TestClient."""

    def setUp(self):
        super().setUp()
        from starlette.testclient import TestClient

        self.client = self.enterContext(TestClient(motor_web.create_app(drives())))

    def socket(self, headers=None):
        ws = self.enterContext(self.client.websocket_connect("/ws", headers=dict(headers or {})))
        ws.replies = []
        return ws

    def status(self, ws, check=lambda d: True, timeout=15):
        """The first status of P29:WEST45 for which check(drive) is true; replies met on the way go to ws.replies."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = ws.receive_json()
            if frame["kind"] != "status":
                ws.replies.append(frame)
                continue
            drive = frame["drives"]["P29:WEST45"]
            if check(drive):
                return drive
        raise AssertionError(f"no status matched in {timeout} s; last {drive}\n{self.ioc.log()}")

    def reply(self, ws, timeout=10):
        deadline = time.monotonic() + timeout
        while not ws.replies and time.monotonic() < deadline:
            frame = ws.receive_json()
            if frame["kind"] != "status":
                ws.replies.append(frame)
        return ws.replies.pop(0)

    def send(self, ws, cmd, **fields):
        ws.send_json({"id": 1, "drive": "P29:WEST45", "cmd": cmd, **fields})
        return self.reply(ws)

    def test_the_page_info_lists_the_drive(self):
        info = self.client.get("/api/info").json()
        self.assertEqual(info["drives"], [{"key": "P29:WEST45", "probe": "P29", "side": "WEST45", "prefix": P}])
        self.assertIn("STOP", self.client.get("/").text)

    def test_a_page_sees_the_drive_and_moves_it(self):
        ws = self.socket()
        drive = self.status(ws, lambda d: d["linked"] and d["pv"].get("CONNECTED", {}).get("v") == 1)
        self.assertEqual(drive["pv"]["RBV"]["v"], 0.0)
        self.assertEqual(self.send(ws, "move", value=2.0)["ok"], True)
        self.status(ws, lambda d: d["pv"]["DMOV"]["v"] == 1 and abs(d["pv"]["RBV"]["v"] - 2.0) < 1e-3)
        self.assertAlmostEqual(self.drive.position_cm, 2.0, places=3)
        self.assertEqual(self.status(ws)["last_command"]["what"], "move to 2.000 cm")

    def test_a_second_page_is_asked_before_changing_the_destination_and_stop_works_from_any_page(self):
        first, second = self.socket(), self.socket()
        self.status(first, lambda d: d["pv"].get("CONNECTED", {}).get("v") == 1)
        self.assertTrue(self.send(first, "move", value=20.0)["ok"])
        self.status(second, lambda d: d["pv"]["DMOV"]["v"] == 0)
        confirm = self.send(second, "move", value=-1.0)
        self.assertEqual(confirm["kind"], "confirm")
        self.assertIn("Change its destination to -1.000 cm?", confirm["message"])
        self.assertTrue(self.send(second, "move", value=25.0, confirm=True)["ok"])
        self.status(second, lambda d: d["pv"]["TARGET"]["v"] == 25.0 and d["pv"]["DMOV"]["v"] == 0)
        self.assertTrue(self.send(first, "stop")["ok"])
        drive = self.status(first, lambda d: d["pv"]["DMOV"]["v"] == 1)
        self.assertLess(drive["pv"]["RBV"]["v"], 25.0 - 1e-3)
        self.assertEqual(self.status(second)["last_command"]["what"], "STOP")

    def test_set_zero_and_speed_from_the_page(self):
        ws = self.socket()
        self.status(ws, lambda d: d["pv"].get("CONNECTED", {}).get("v") == 1)
        self.assertTrue(self.send(ws, "move", value=1.0)["ok"])
        self.status(ws, lambda d: d["pv"]["DMOV"]["v"] == 1 and abs(d["pv"]["RBV"]["v"] - 1.0) < 1e-3)
        self.assertTrue(self.send(ws, "zero")["ok"])
        drive = self.status(ws, lambda d: d["pv"]["RBV"]["v"] == 0.0)
        self.assertAlmostEqual(drive["pv"]["ZERO_FROM"]["v"], 1.0, places=3)
        self.assertTrue(self.send(ws, "speed", value=2.5)["ok"])
        self.status(ws, lambda d: d["pv"]["SPEED"]["v"] == 2.5)

    def test_viewer_limits_and_other_sites_are_refused(self):
        from starlette.websockets import WebSocketDisconnect

        open_ = [self.socket() for _ in range(motor_web.MAX_VIEWERS_PER_ADDRESS)]
        self.status(open_[0])
        with self.assertRaises(WebSocketDisconnect) as refused:
            self.socket().receive_json()
        self.assertEqual(refused.exception.code, motor_web.TRY_AGAIN_LATER)
        with self.assertRaises(WebSocketDisconnect) as foreign:
            self.socket(headers={"origin": "https://elsewhere.example"}).receive_json()
        self.assertEqual(foreign.exception.code, motor_web.POLICY_VIOLATION)


for _name in [n for n in vars(ioc_tests.IocTests) if n.startswith("test_")]:
    setattr(PageTests, _name, None)


if __name__ == "__main__":
    unittest.main()
