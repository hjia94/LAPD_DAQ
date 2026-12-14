# epics_ioc: LAPD_DAQ devices served over EPICS

Step 3 of the README's EPICS migration path: a device moves behind an EPICS IOC, and programs (the motor web page,
Phoebus, acquisition scripts) control it through PVs instead of talking to the hardware.

The IOC host is `diag_ioc` from [bapsf_epics_core](https://github.com/BaPSF/bapsf_epics_core) (pythonSoftIOC, CA and
PVA). It is the same host the interferometer and pressure IOCs use. This folder holds the device modules it runs.

| File | What |
| --- | --- |
| `motor_ioc.py` | One 1D probe drive (Applied Motion stepper), driven by `motion/Motor_Control_1D.py` in its `keep_open` mode |
| `motor_web.py`, `motor_web_static/` | The browser page: watch the probe, move it, STOP, Set zero, Clear alarm |
| `fake_applied_motion.py` | A fake drive on a TCP port, for tests and for trying the IOC without hardware |
| `deploy/motor.toml.example` | IOC config, with the P29 (WEST45) drive filled in except its address |
| `deploy/motor.acf` | Access security: what may be written, and from which hosts |
| `deploy/systemd/`, `deploy/nginx/` | The IOC and the page as services, the page behind nginx (Run as services) |

## Install

Use its own Python environment. Don't share one with `bapsf_interferometer`: both it and bapsf_epics_core provide a
`diag_ioc` package.

```
python3 -m venv ~/motor-venv
~/motor-venv/bin/pip install "bapsf-epics-core[ioc,clients] @ git+https://github.com/BaPSF/bapsf_epics_core.git@<tag>" \
    -c <bapsf_epics_core>/constraints.txt
~/motor-venv/bin/pip install -e <LAPD_DAQ checkout>
```

For the page, also `pip install -e "<LAPD_DAQ checkout>[motor-web]"` in the same environment.

`Motor_Control` is imported through the `motion` package, which also loads numpy, h5py, scipy and matplotlib. Set
`MPLBACKEND=Agg` on a machine with no display.

## Run

```
cp epics_ioc/deploy/motor.toml.example /etc/diag-ioc/motor.toml   # fill in every <...>
cp epics_ioc/deploy/motor.acf /etc/diag-ioc/                       # list the hosts that may write
MPLBACKEND=Agg PYTHONPATH=<LAPD_DAQ checkout> ~/motor-venv/bin/python -m diag_ioc --config /etc/diag-ioc/motor.toml
```

The IOC refuses to start while a `<...>` placeholder is left. `--interactive` opens the IOC shell.

The page reads the same config file, for the drive's port, side and PV prefix (repeat `--config` for more drives):

```
MPLBACKEND=Agg ~/motor-venv/bin/python -m epics_ioc.motor_web --config /etc/diag-ioc/motor.toml
```

It serves `127.0.0.1:8082` (`MOTOR_WEB_HOST`, `MOTOR_WEB_PORT`); the lab reaches it through nginx, which must pass the
`Host` header on (the page refuses a WebSocket whose `Origin` is another site). The page's host must be in the IOC's
access file, as every writer.

## Run as services

On the motor VM the IOC and the page run under systemd, started at boot, and nginx serves the page at
`http://<Windows PC address>/diagnostic/probes/`, as the interferometer page is served at `/diagnostic/interferometer/`.

| File | Installed as |
| --- | --- |
| `deploy/systemd/motor-ioc.service` | `/etc/systemd/system/motor-ioc.service` |
| `deploy/systemd/motor-web.service` | `/etc/systemd/system/motor-web.service` |
| `deploy/nginx/diagnostic.nginx.example` | `/etc/nginx/sites-available/diagnostic`, with the VM's NAT address filled in |
| `deploy/nginx/nginx.site.conf` | `/etc/systemd/system/nginx.service.d/site.conf` |

The filled-in copies (`motor.toml`, `motor.acf`, the nginx site) stay on the VM and are never committed.

As root on the VM:

```
useradd --system --home-dir /var/lib/diag-ioc --no-create-home --shell /usr/sbin/nologin diag-ioc   # if not there yet
git clone https://github.com/hjia94/LAPD_DAQ.git /opt/LAPD_DAQ    # root-owned; the services only read it
python3 -m venv /opt/LAPD_DAQ/.venv
/opt/LAPD_DAQ/.venv/bin/pip install "<bapsf_epics_core checkout>[ioc,clients]" -c <bapsf_epics_core checkout>/constraints.txt
/opt/LAPD_DAQ/.venv/bin/pip install -e "/opt/LAPD_DAQ[motor-web]"
install -d /etc/diag-ioc                         # motor.toml and motor.acf as in Run; state_dir under /var/lib/diag-ioc
/opt/LAPD_DAQ/.venv/bin/python -m epics_ioc.motor_web --set-passphrase   # asks twice
chown root:diag-ioc /etc/diag-ioc/motor-web.passphrase && chmod 0640 /etc/diag-ioc/motor-web.passphrase
cp /opt/LAPD_DAQ/epics_ioc/deploy/systemd/motor-*.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now motor-ioc motor-web

systemctl mask nginx                             # before apt, so Debian's default site never starts on 0.0.0.0:80
apt install nginx && dpkg -l nginx               # the state must read ii
rm /etc/nginx/sites-enabled/default
install -m 0644 <the VM's copy of diagnostic.nginx.example> /etc/nginx/sites-available/diagnostic
ln -s /etc/nginx/sites-available/diagnostic /etc/nginx/sites-enabled/diagnostic
install -D -m 0644 /opt/LAPD_DAQ/epics_ioc/deploy/nginx/nginx.site.conf /etc/systemd/system/nginx.service.d/site.conf
nginx -t
systemctl unmask nginx && systemctl daemon-reload && systemctl enable --now nginx
```

- bapsf_epics_core is installed from its checkout without `-e`: the services cannot read home directories.
- Only one IOC may talk to the drive. Stop an IOC started by hand before `motor-ioc` starts, and copy its `state_dir`
  files into the new `state_dir` (owned by diag-ioc) so the saved position state carries over.
- The page listens on 127.0.0.1 only: no `MOTOR_WEB_HOST` anywhere. nginx listens on the VM's NAT address only, never
  on the drive network.
- On Windows, a VirtualBox NAT port forward sends the PC's port 80 to the VM's port 80, and a Windows firewall rule
  lets the viewers in. Any outside port works: nginx passes the browser's `Host`, port included (`$http_host`), and
  the page compares it with the WebSocket's `Origin`.
- Logs: `journalctl -u motor-ioc`, `journalctl -u motor-web`.
- A new passphrase later: run `--set-passphrase` again (it keeps the file's owner and mode). No restart.

## Motor PVs

The prefix comes from the config. The example uses `LAPD:PROBE:<port>:<side>`, so P29 on WEST45 is
`LAPD:PROBE:P29:WEST45`. The names follow the EPICS motor record where one fits.

Written by clients (access file group `MOTOR`):

| PV | |
| --- | --- |
| `VAL` | destination in cm; every write starts a move. Refused while the drive is not connected or not set up yet, or `POS_LOST` is set |
| `STOP` | any write stops the motor at once, and cancels a destination not yet sent. Never refused: without a connection it waits (`STOP_PENDING`) and goes first when the drive answers |
| `SET_ZERO` | write 1: the present position becomes 0 (encoder and drive count), and `POS_LOST` clears. Refused while the probe moves |
| `CLEAR_ALARM` | write 1: clear the drive's alarm, e.g. after a limit switch |
| `SPEED_SET` | speed in rev/s for the next moves (VE), set at rest and kept in `state_dir` across IOC restarts. Refused while the probe moves, below `min_speed_rev_s` (0.5) and above `max_speed_rev_s` (none by default; 15 for P29). A speed the drive does not take leaves the old one, and `ERROR` says so |

Read only:

| PV | |
| --- | --- |
| `RBV` | position in cm, from the encoder (IE). INVALID while `POS_LOST` (as are `DRIVE_RBV` and `TARGET`) |
| `DRIVE_RBV` | position in cm, from the drive's own step count (IP) |
| `DMOV` | 1 when no move is under way (set last in each update) |
| `MOVN` | 1 while the motor moves |
| `TARGET` | destination of the move under way; at rest the drive's own count |
| `STOP_PENDING` | a STOP waits for the drive to answer (MAJOR) |
| `POS_LOST` | the position is not known (MAJOR): the drive was power-cycled during a move, or its position could not be written back, or it was lost before this IOC started. Moves are refused until Set zero |
| `POWER_CYCLED`, `POWER_CYCLE_TIME`, `RESTORED` | the drive was power-cycled at rest and the IOC wrote back its last position (`RESTORED`, cm) at `POWER_CYCLE_TIME` (epoch s). MINOR, a note: moves work; cleared by Set zero |
| `POS_MISMATCH` | encoder and drive count disagree by more than `mismatch_rev` (0.01 rev) at rest: a warning (MINOR), as `acquisition/motor_recovery.py` warns; moves are still allowed |
| `STATUS` | the drive's status letters (RS): A alarm, D disabled, F/M moving, P in position, R ready |
| `ENABLED` | motor current on |
| `ALARM_CODE`, `ALARM` | the drive's alarm code (AL) and its bits in words (MAJOR while set) |
| `LIM_CW`, `LIM_CCW` | a limit switch alarm (MAJOR) |
| `CONNECTED` | the drive answers (MAJOR when not) |
| `ERROR` | the last refused or failed command, or a lost connection, in words |
| `RECONNECTS` | connections regained since the IOC started |
| `ZERO_TIME`, `ZERO_FROM` | when the last Set zero ran (epoch s) and the position just before it; kept in `state_dir` across IOC restarts |
| `SPEED`, `VELO` | the speed in use, rev/s (read back from the drive) and cm/s |
| `SLIP` | the encoder fell behind the drive count by more than `slip_rev` (0.1 rev) during the last move: a warning (MINOR), the move goes on. Clears at the next move or Set zero |
| `PROBE`, `SIDE`, `CM_PER_TURN`, `SPEED_DEFAULT` (`speed_rev_s`), `SPEED_MIN` (`min_speed_rev_s`), `SPEED_MAX` (`max_speed_rev_s`, NaN: none), `STOP_SWITCH_MODE` | fixed, from the config |

The host adds `STAT:STALE`, `STAT:AGE_S`, ... (bapsf_epics_core README) and `<ioc name>:HEARTBEAT`.

A refused write still completes over CA. `ERROR` says why it was refused, and the IOC log names it.

`ERROR` keeps its text until something replaces it, so it can be old: its time stamp says when it was set (the page
shows it). A lost connection with no move and no STOP involved is cleared when the drive is back. A loss during a move
stays until the move ends (cleared if it arrived) or the next move; a STOP that waited for the drive is replaced by
"the pending STOP went out" once it has.

## How it behaves

- The IOC is the drive's only client. It holds one TCP connection to the drive (`Motor_Control(keep_open=True)`), and
  every program that wants the motor connects to the IOC over EPICS instead. While the IOC runs, don't run a script
  that talks to the drive directly: the drive accepts a second connection and then sends replies to the wrong client.
- One worker thread makes every call to the drive. Every `poll_s` (0.2 s) it reads status (RS), encoder (IE), drive
  count (IP) and, with an alarm, the alarm code (AL). These are the drive's immediate commands: they answer while the
  motor moves. The others (EP, SP, VE, ER, ...) are queued by the drive during a move and answered with `*`, so the
  IOC sends them only while the motor stands.
- A move is the old 45-degree sequence (`position_manager.move_45deg_probes`): enable, send the destination, follow it
  until it stands, compare the position with the destination (to 0.005 cm, the old `round(position, 2)` check), send it
  again up to `reissue_max` (3) times if it stood short for no reason, then disable. It is never
  sent again after a STOP, a limit switch, an alarm, the watchdog or a lost connection.
- A new `VAL` while moving: STOP, wait until it stands, then move to the new destination. The motor page asks before
  sending one.
- STOP goes first in every cycle and stays pending until the drive has answered it. If the drive is not answering,
  `STOP_PENDING` shows it, and it goes out first when the drive is back.
- Watchdog, `acquisition/motor_recovery.py`'s rule rather than a time estimate (a clock limit stranded probes
  mid-travel there): a move whose encoder makes no progress for `stall_s` (10 s) is stopped, and any move at
  `max_move_s` (300 s, `Motor_Control.py`'s 5 min). A slow move that keeps going is left to finish. Without a
  connection only `max_move_s` runs; past it a STOP is pending.
- The motor counts as standing once RS shows no motion for 0.2 s, as `Motor_Control.py` waits before reading.
- A lost connection does not end the move. The drive may stop or finish it on its own; the IOC reconnects (every 1 s
  while a move or a STOP is pending), follows the move again, and disables the motor once it stands. Nothing is resent.
- No soft limits. The hardware limit switches stop the motor (`stop_switch_mode`, DL).
- At every connect the IOC sends only RS and IFD (decimal replies); the connect fails if either fails. The rest waits
  until the motor stands. The first time in this IOC, and after a power cycle, `Motor_Control.configure()` runs (equal
  encoder and motor resolution ER/EG, the stop switch mode DL) without its alarm clear; otherwise the IOC only reads
  ER/EG. VE is written when it is not the speed in use (`SPEED_SET`'s last value, else `speed_rev_s`). No connect
  clears an alarm (that is Clear alarm's job), except the restore after a power cycle at rest, below.
- At start the IOC does not enable, move or zero the motor (it disables one found enabled). At IOC exit a move under
  way is stopped.
- The motor is always off at rest: no holding current, so less motor noise during data acquisition. Every move ends
  with MD (disable), whatever ended it, and an enabled motor found at rest (a move that ended while the IOC was away,
  an IOC restart, another program) is disabled within a poll (MD again at most every 5 s if it stays on).
- A power-cycled drive forgets its position: both counts start again at 0 wherever the probe is; a drive that lost only
  its network keeps them. The IOC saves the drive count it last saw at rest (and the destination of a move under way)
  in `state_dir`, and whether it had left the motor off. The first reading after every connect, also after an IOC
  restart, checks for one. A power cycle always puts both counts at 0, so only counts at 0 can be one: the drive
  count (IP) exactly 0 and the encoder within `mismatch_rev` of 0. On a drive that powers up with the motor on, the
  motor must be on too: the IOC reads the drive's power-up mode (PM, Host Command Reference p202, read only) at every
  set-up, and 2 or 8 power up with the motor on (P29 does). With that, it is a power cycle when
  - the IOC had saved something other than 0, or
  - at 0 (parked at 0, just after Set zero), the motor is on at rest with no move under way where the IOC had left it
    off.
- Counts anywhere else, or at 0 with the motor off on such a drive, mean the drive kept its counts: never a power
  cycle and never a restore, the drive's counts are taken as they are (J 12-14). This covers a move made by another
  program (e.g. the old `Motor_Control_1D`) while the IOC was disconnected: running one while the IOC holds the drive
  makes the drive send replies to the wrong client, so the IOC drops and reconnects. Counts that changed while the IOC
  was away get a warning line in the IOC log. Left open: such a move that ends exactly at 0 with the motor left on
  still looks like a power cycle.
- A power cycle found when the drive had been at rest (J 12-10) is undone at set-up, so moves work again at once:
  - after the resolution check (ER = EG, `configure()`), the encoder and drive count saved at rest are written back
    (EP, then SP, each read back), as Set zero writes 0;
  - the drive's alarm is cleared (AR), unless it is a limit switch: right after power-up that means the switch is
    pressed, and it stays;
  - `POWER_CYCLED`, `POWER_CYCLE_TIME` and `RESTORED` tell the page, which shows a note naming the time and the
    restored position. A probe moved by hand while the drive was off cannot be seen: the note says to check it and Set
    zero if it may have moved. Each page can close the note; Set zero clears it.
- A power cycle during a move (the destination saved, where the probe stopped unknown), a write-back whose read-back
  does not match, or a position already lost: `POS_LOST`, and moves are refused until someone checks where the probe
  is and presses Set zero. While it is set, `RBV`, `DRIVE_RBV` and `TARGET` are INVALID: the number is a count since
  the power cycle, not where the probe is. `POS_LOST` is saved too, so an IOC restart keeps it. The old hint "VE back at 10 rev/s" was dropped
  because VE is saved in the drive (manual p264) and its power-up value is whatever was last saved.
- The IOC log has a line for every change of the drive's alarm (at rest too, e.g. a limit switch input that trips
  while nothing moves), the resolution check at every set-up (ER = EG, and whether `configure()` ran), and the
  power-up mode when it changes.

### Speed and slipping

- The speed is changed only at rest: VE is a buffered command, so the drive would queue it mid-move.
- A stepper pushed too fast can slip: the drive's count goes on, the probe does not. During a move the IOC compares
  the encoder (IE) with the drive count (IP) every poll; more than `slip_rev` apart on two polls in a row (the distance
  covered between the two reads is allowed for) sets `SLIP`. It only warns: the person watching decides whether to
  STOP. At rest the same comparison is `POS_MISMATCH`.
- After a slip, trust the encoder (`RBV`, the position the page shows), check where the probe really is, and Set zero
  if needed. A move that slipped is not sent again (a short move otherwise is, up to `reissue_max` times): `ERROR`
  says it slipped. Not yet seen on P29.
- A slow speed makes long moves long: a move still running at `max_move_s` (300 s) is stopped. At P29's 0.127 cm per
  turn, 1 rev/s covers 38 cm in 300 s.

### The drive connection

`Motor_Control`'s default opens a new connection for every command, and retries a refused or timed-out connect without
end. Fine for a script, not for a program that polls all day. Its `keep_open=True` mode, used only by this IOC, keeps
one connection open:

- every connect and every reply is bounded by `timeout_s`;
- any failure closes the connection and raises; there is no retry inside the driver. A late reply to a command that
  timed out can't be taken for the next one's;
- every reply must answer its command (`IP=` for IP, or the `%`/`*` acknowledgement, or `?` refusal); anything else
  is a failure, and nothing is done with it;
- every reply is read, also for commands sent with `receive=False`, so replies never get out of step.

Every other script keeps the default and works as before.

If a call still hangs, after 3 x `timeout_s` `CONNECTED` goes to 0 and new commands are refused.

## The page

- The page talks only to the IOC, over CA. It never opens the drive, so the IOC's checks apply to it as to any client.
- One shared passphrase guards the page. Without it a browser gets only the passphrase box: no position, no status, no
  commands. Typed once, it holds for 7 days in that browser (a cookie, not the address), until the passphrase changes,
  or until the page restarts.
- The passphrase file (`MOTOR_WEB_PASSPHRASE_FILE`, default `/etc/diag-ioc/motor-web.passphrase`) holds only its scrypt
  hash and stays on the host. `python -m epics_ioc.motor_web --set-passphrase` (as root) asks for a new one twice and
  replaces the file; within 2 s every open page goes back to the box. No file, or one the page cannot read: nobody gets
  in, and the page's log says why.
- Wrong passphrases: 5 a minute per address, each logged with the address. A login form from another site is refused.
- Plain http: the passphrase crosses the network readable. Use one that is used nowhere else.
- A page first chooses the probe port and side (P29, WEST45). The browser remembers the choice.
- It shows the position, whether it moves and where to, the motor and limit state, the IOC's `ERROR` text with the
  time it was set, and the last command from any page with the address it came from.
- Go to takes a position in cm. The ± button changes its sign (phone number pads may have no minus key).
- Jog moves by the chosen step from `TARGET`: the destination while moving, the drive's count at rest (not the encoder,
  whose last digit wanders), rounded to 0.001 cm.
- STOP (or Esc) works from every open page, whoever started the move. It is never rate-limited and never waits behind
  another command.
- A move sent while the probe moves asks first: "The probe is moving to X cm. Change its destination to Y cm?".
- Set zero asks first and is refused while the probe moves. Clear alarm shows only when there is an alarm.
- Speed: a rev/s box with Set (at rest only); below it the speed in use in rev/s and cm/s, the default, the lowest
  and the highest.
- High contrast for reading on a phone: black on white (white on black in dark mode), 2 px borders, bold text,
  warnings black on yellow, errors white on dark red, disabled buttons grey with a dashed border. While the position
  is lost the number is grey and says it is not where the probe is.
- A slip during a move shows a warning the page can close; the move goes on, and STOP is the person's call. The
  encoder/drive mismatch warning at rest names the speed when it is not the default.
- After a power cycle at rest: a note with the time and the position written back, closable; moves work.
- Moves are off while the position is lost (power cycle during a move), until Set zero. Encoder and drive count disagreeing is a
  warning only.
- A STOP sent while the drive is not answering shows "STOP pending" on every page until it has gone out.
- At most 20 pages, 3 per address, as on the interferometer page.

## Tests

`tests/test_motor_ioc.py` (the IOC against the fake drive), `tests/test_motor_web.py` (the page server against the IOC
and the fake drive) and `tests/test_motor_control_keep_open.py` (the driver's two connection modes) are described in
docs/tests.md. They only show that nothing broke: the fake drive is not the real one. What counts is the P29 drive.
