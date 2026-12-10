# epics_ioc: LAPD_DAQ devices served over EPICS

Step 3 of the README's EPICS migration path: a device moves behind an EPICS IOC, and programs (the motor web page,
Phoebus, acquisition scripts) control it through PVs instead of talking to the hardware.

The IOC host is `diag_ioc` from [bapsf_epics_core](https://github.com/BaPSF/bapsf_epics_core) (pythonSoftIOC, CA and
PVA). It is the same host the interferometer and pressure IOCs use. This folder holds the device modules it runs.

| File | What |
| --- | --- |
| `motor_ioc.py` | One 1D probe drive (Applied Motion stepper), driven by `motion/Motor_Control_1D.py` in its `keep_open` mode |
| `fake_applied_motion.py` | A fake drive on a TCP port, for tests and for trying the IOC without hardware |
| `deploy/motor.toml.example` | IOC config, with the P29 (WEST45) drive filled in except its address |
| `deploy/motor.acf` | Access security: what may be written, and from which hosts |

## Install

Use its own Python environment. Don't share one with `bapsf_interferometer`: both it and bapsf_epics_core provide a
`diag_ioc` package.

```
python3 -m venv ~/motor-venv
~/motor-venv/bin/pip install "bapsf-epics-core[ioc,clients] @ git+https://github.com/BaPSF/bapsf_epics_core.git@<tag>" \
    -c <bapsf_epics_core>/constraints.txt
~/motor-venv/bin/pip install -e <LAPD_DAQ checkout>
```

`Motor_Control` is imported through the `motion` package, which also loads numpy, h5py, scipy and matplotlib. Set
`MPLBACKEND=Agg` on a machine with no display.

## Run

```
cp epics_ioc/deploy/motor.toml.example /etc/diag-ioc/motor.toml   # fill in every <...>
cp epics_ioc/deploy/motor.acf /etc/diag-ioc/                       # list the hosts that may write
MPLBACKEND=Agg PYTHONPATH=<LAPD_DAQ checkout> ~/motor-venv/bin/python -m diag_ioc --config /etc/diag-ioc/motor.toml
```

The IOC refuses to start while a `<...>` placeholder is left. `--interactive` opens the IOC shell.

## Motor PVs

The prefix comes from the config. The example uses `LAPD:PROBE:<port>:<side>`, so P29 on WEST45 is
`LAPD:PROBE:P29:WEST45`. The names follow the EPICS motor record where one fits.

Written by clients (access file group `MOTOR`):

| PV | |
| --- | --- |
| `VAL` | destination in cm; every write starts a move. Refused while the drive is not connected, or `POS_LOST` or `POS_MISMATCH` is set |
| `STOP` | any write stops the motor at once, and cancels a destination not yet sent |
| `SET_ZERO` | write 1: the present position becomes 0 (encoder and drive count), and `POS_LOST` clears. Refused while the probe moves |
| `CLEAR_ALARM` | write 1: clear the drive's alarm, e.g. after a limit switch |

Read only:

| PV | |
| --- | --- |
| `RBV` | position in cm, from the encoder (EP) |
| `DRIVE_RBV` | position in cm, from the drive's own step count (SP) |
| `DMOV` | 1 when no move is under way (set last in each update) |
| `MOVN` | 1 while the motor moves |
| `TARGET` | destination of the move under way; NaN with none |
| `POS_LOST` | the drive was power-cycled and its position count restarted at 0 (MAJOR). Moves are refused until Set zero |
| `POS_MISMATCH` | encoder and drive count disagree by more than `mismatch_cm` at rest (MAJOR) |
| `STATUS` | the drive's status letters (RS): A alarm, D disabled, F/M moving, P in position, R ready |
| `ENABLED` | motor current on |
| `ALARM_CODE`, `ALARM` | the drive's alarm code (AL) and its bits in words (MAJOR while set) |
| `LIM_CW`, `LIM_CCW` | a limit switch alarm (MAJOR) |
| `CONNECTED` | the drive answers (MAJOR when not) |
| `ERROR` | the last refused or failed command, in words |
| `RECONNECTS` | connections regained since the IOC started |
| `ZERO_TIME`, `ZERO_FROM` | when the last Set zero ran (epoch s) and the position just before it |
| `PROBE`, `SIDE`, `CM_PER_TURN`, `SPEED`, `VELO`, `STOP_SWITCH_MODE` | fixed, from the config |

The host adds `STAT:STALE`, `STAT:AGE_S`, ... (bapsf_epics_core README) and `<ioc name>:HEARTBEAT`.

A refused write still completes over CA. `ERROR` says why it was refused, and the IOC log names it.

## How it behaves

- The IOC is the drive's only client. It holds one TCP connection to the drive (`Motor_Control(keep_open=True)`), and
  every program that wants the motor connects to the IOC over EPICS instead. While the IOC runs, don't run a script
  that talks to the drive directly: its commands would mix with the IOC's.
- One worker thread makes every call to the drive. It reads status, position and alarm every `poll_s` (0.2 s).
- A move enables the motor, sends the destination, waits until it stands, then disables it again, as the old
  45-degree code did (`disable_after_move`).
- A new `VAL` while moving: STOP, wait until it stands, then move to the new destination. The motor page asks before
  sending one.
- A move is never sent twice. A lost connection ends the move with the reason in `ERROR`, and nothing is resent after
  the reconnect. The drive itself finishes a move it already has.
- Watchdog: a move that takes longer than distance / speed x `move_time_factor` + `move_margin_s` is stopped.
- No soft limits. The hardware limit switches stop the motor (`stop_switch_mode`, DL).
- At start the IOC only reads: no enable, no move, no zeroing. `Motor_Control`'s own start-up sends what it always
  sends: decimal replies (IFD), equal encoder and motor resolution (ER/EG), the stop switch mode (DL), and an alarm
  clear when the alarm is not a limit switch. The IOC then sets the speed (VE).
- At IOC exit a move under way is stopped.
- A power-cycled drive forgets its position: its count starts again at 0 wherever the probe is. At every connect
  (IOC start and every reconnect) the IOC reads the drive's speed (VE) before setting it. The power-up value
  (`power_on_speed_rev_s`, 10 rev/s) means the drive was power-cycled: `POS_LOST` is set and moves are refused until
  someone checks where the probe is and presses Set zero. A drive that lost only its network keeps its position.
- If the network goes while the probe moves, the drive finishes that move on its own; the IOC can't stop it until
  the link is back.

### The drive connection

`Motor_Control`'s default opens a new connection for every command, and retries a refused or timed-out connect without
end. Fine for a script, not for a program that polls all day (about 15 connections a second). Its `keep_open=True`
mode, used only by this IOC, keeps one connection open:

- every connect and every reply is bounded by `timeout_s`;
- any failure closes the connection and raises; there is no retry inside the driver. The IOC then reports
  `CONNECTED` 0 and reconnects every 1, 2, 5, then 10 s;
- every reply is read, also for commands sent with `receive=False`, so replies never get out of step.

Every other script keeps the default and works as before.

If a call still hangs, after 3 x `timeout_s` `CONNECTED` goes to 0 and new commands are refused. A STOP waits for that
call to end.

## Tests

`tests/test_motor_ioc.py` (the IOC against the fake drive) and `tests/test_motor_control_keep_open.py` (the driver's
two connection modes) are described in docs/tests.md. Nothing here has run against a real drive yet.
