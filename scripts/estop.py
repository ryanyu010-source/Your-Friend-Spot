"""estop: a keyboard e-stop for Spot that can't be quit by stray keys.

    python3 scripts/estop.py 192.168.80.3
    python3 scripts/estop.py 192.168.80.3 -t 10      # allow 10 s of lost check-ins (flaky Wi-Fi)
"""
import argparse
import curses
import signal
import sys
import time

STARTUP_IGNORE_SEC = 1.0
QUIT_CONFIRM_SEC = 3.0
LOOP_SEC = 0.2
ENDPOINT_NAME = "estop.py"


ARROWS = {258: "Down arrow", 259: "Up arrow", 260: "Left arrow", 261: "Right arrow"}


def key_name(c):
    if c == 3:
        return "Ctrl-C"
    if c == ord(" "):
        return "SPACE"
    if c in ARROWS:
        return f"{ARROWS[c]} (or a trackpad/mouse scroll)"
    if 32 < c < 127:
        return repr(chr(c))
    return f"code {c}"


def summarize_estops(estop_states, own_name):
    """(overall, lines) from the robot's e-stop list."""
    overall, lines = "NOT STOPPED", []
    for s in estop_states:
        state = s.State.Name(s.state).replace("STATE_", "").replace("_", " ")
        kind = s.Type.Name(s.type).replace("TYPE_", "").lower()
        if state == "ESTOPPED":
            overall = "STOPPED"
        elif state != "NOT ESTOPPED" and overall != "STOPPED":
            overall = "UNKNOWN"
        who = "this program" if s.name == own_name else s.name or "(no name)"
        detail = f" - {s.state_description}" if s.state_description else ""
        lines.append((state == "ESTOPPED", f"{who} [{kind}]: {state}{detail}"))
    return overall, lines


class Keys:
    """Turns raw key codes into actions."""

    def __init__(self, started_at):
        self.started_at = started_at
        self.quit_armed_at = None
        self.last = None

    def feed(self, c, now):
        if c == -1:
            return None
        self.last = (c, now)
        if now - self.started_at < STARTUP_IGNORE_SEC:
            return None
        if c == ord(" "):
            return "stop"
        if c == ord("r"):
            return "release"
        if c == ord("s"):
            return "settle"
        if c in (ord("q"), 3):
            return self.quit_request(now)
        return None

    def quit_request(self, now):
        if self.quit_armed_at is not None and now - self.quit_armed_at <= QUIT_CONFIRM_SEC:
            return "quit"
        self.quit_armed_at = now
        return "confirm_quit"


def main():
    import bosdyn.client.util
    from bosdyn.client.estop import EndpointUnknownError, EstopClient, EstopEndpoint, EstopKeepAlive
    from bosdyn.client.robot_state import RobotStateClient

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bosdyn.client.util.add_base_arguments(p)
    p.add_argument("-t", "--timeout", type=float, default=5.0, help="seconds without a check-in before Spot stops")
    o = p.parse_args()

    sdk = bosdyn.client.create_standard_sdk("estop")
    robot = sdk.create_robot(o.hostname)
    bosdyn.client.util.authenticate(robot)
    estop_client = robot.ensure_client(EstopClient.default_service_name)
    state_client = robot.ensure_client(RobotStateClient.default_service_name)

    endpoint = EstopEndpoint(estop_client, ENDPOINT_NAME, o.timeout)
    endpoint.force_simple_setup()
    keep_alive = EstopKeepAlive(endpoint)
    keep_alive.allow()

    reason = "unknown"
    stdscr = curses.initscr()
    try:
        curses.noecho()
        curses.cbreak()
        stdscr.keypad(True)
        stdscr.nodelay(True)
        curses.flushinp()
        keys = Keys(time.time())


        pending = []
        signal.signal(signal.SIGINT, lambda sig, frame: pending.append(3))

        green = red = yellow = curses.A_BOLD
        if curses.has_colors():
            curses.start_color()
            curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)
            curses.init_pair(2, curses.COLOR_YELLOW, curses.COLOR_BLACK)
            curses.init_pair(3, curses.COLOR_RED, curses.COLOR_BLACK)
            green, yellow, red = curses.color_pair(1), curses.color_pair(2), curses.color_pair(3)

        note, note_until = "", 0.0
        while True:
            now = time.time()
            c = pending.pop(0) if pending else stdscr.getch()
            if now - keys.started_at < STARTUP_IGNORE_SEC:
                curses.flushinp()
            action = keys.feed(c, now)
            try:
                if action == "stop":
                    keep_alive.stop()
                elif action == "release":
                    keep_alive.allow()
                elif action == "settle":
                    keep_alive.settle_then_cut()
                elif action == "confirm_quit":
                    note, note_until = "Press q again within 3 s to quit (Spot will stop).", now + QUIT_CONFIRM_SEC
                elif action == "quit":
                    reason = f"you pressed {key_name(c)} twice to quit"
                    break
            except EndpointUnknownError:
                reason = "another e-stop (tablet or another program) took over this robot's e-stop"
                break

            state, estop_lines = summarize_estops(state_client.get_robot_state().estop_states, ENDPOINT_NAME)
            status = ""
            while not keep_alive.status_queue.empty():
                status = keep_alive.status_queue.get()[1].strip() or status

            stdscr.erase()
            stdscr.addstr(0, 0, f"Spot e-stop ({o.hostname}, timeout {o.timeout:.0f} s)")
            stdscr.addstr(2, 0, "[SPACE] e-stop now   [r] release   [s] settle then cut   [q q] quit", yellow)
            stdscr.addstr(4, 0, "Robot: ")
            stdscr.addstr(4, 7, state, green if state == "NOT STOPPED" else red)
            row = 5
            for stopped, line in estop_lines:
                stdscr.addstr(row, 2, line[:curses.COLS - 3], red if stopped else green)
                row += 1
            row += 1
            if keys.last:
                ignored = " (ignored: startup)" if keys.last[1] - keys.started_at < STARTUP_IGNORE_SEC else ""
                stdscr.addstr(row, 0, f"Last key: {key_name(keys.last[0])}{ignored}"[:curses.COLS - 1])
            if status:
                stdscr.addstr(row + 1, 0, f"Check-in: {status}"[:curses.COLS - 1], red)
            if now < note_until:
                stdscr.addstr(row + 3, 0, note, yellow)
            stdscr.refresh()
            time.sleep(LOOP_SEC)
    except Exception as e:  # noqa: BLE001
        reason = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        try:
            keep_alive.shutdown()
        finally:
            stdscr.keypad(False)
            curses.nocbreak()
            curses.echo()
            curses.endwin()
            print(f"E-stop exited: {reason}. Spot will stop (no e-stop is checking in).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
