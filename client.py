"""USB client and Raylib 2D visualizer for the RP2040 Furuta pendulum."""

from __future__ import annotations

import argparse
import glob
import math
import os
import select
import struct
import termios
import time
import tty
from dataclasses import dataclass
from enum import IntEnum, IntFlag

# Protocol (must match firmware.c)
CMD_MAGIC, STATE_MAGIC = 0xAA55, 0x55AA
CMD_STRUCT = struct.Struct("<HBBf")
STATE_STRUCT = struct.Struct("<HBBIffffffIHBB")
STATE_MAGIC_BYTES = struct.pack("<H", STATE_MAGIC)


class Cmd(IntEnum):
    NONE, DISABLE, ACCEL, HOME, ZERO_PEND = range(5)


class Mode(IntEnum):
    DISABLED, ACTIVE, HOMING, FAULT = range(4)


class Fault(IntFlag):
    NONE = 0
    STALL = 1 << 0
    TMC_UART = 1 << 1
    TMC_DRV = 1 << 2
    AS5600_I2C = 1 << 3
    AS5600_MAG = 1 << 4
    WATCHDOG = 1 << 5
    SOFT_LIMIT = 1 << 6


DRV_FLAG_BITS = ((0, "OTPW"), (1, "OT"), (2, "S2GA"), (3, "S2GB"), (4, "S2VSA"), (5, "S2VSB"), (6, "OLA"), (7, "OLB"))


@dataclass(slots=True)
class State:
    mode: Mode
    homed: bool
    timestamp_us: int
    motor_pos: float
    motor_vel: float
    pend_pos: float
    pend_vel: float
    limit_min: float
    limit_max: float
    drv_status: int
    sg_result: int
    as5600_status: int
    faults: Fault

    @property
    def magnet_status(self) -> str:
        s = self.as5600_status
        return "NO MAGNET" if not (s & 32) else "TOO WEAK" if (s & 16) else "TOO STRONG" if (s & 8) else "OK"

    @property
    def drv_flags(self) -> list[str]:
        return [name for bit, name in DRV_FLAG_BITS if self.drv_status & (1 << bit)]

    @property
    def fault_names(self) -> list[str]:
        return [f.name for f in Fault if f and (self.faults & f)]


class FurutaRobot:
    def __init__(self, port: str | None = None, timeout: float = 0.05) -> None:
        self.port = port or self.find_port()
        self._timeout = timeout
        self._fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self._fd)
        attrs = termios.tcgetattr(self._fd)
        attrs[2] |= termios.CLOCAL | termios.CREAD
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        termios.tcflush(self._fd, termios.TCIOFLUSH)

    @classmethod
    def find_port(cls) -> str:
        ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
        for path in ports:
            try:
                with cls(port=path, timeout=0.05) as probe:
                    probe.send()
                    return path
            except Exception:
                continue
        raise RuntimeError(f"Furuta RP2040 not found. Ports seen: {ports}")

    def send(self, cmd: Cmd = Cmd.NONE, accel: float = 0.0) -> State:
        os.write(self._fd, CMD_STRUCT.pack(CMD_MAGIC, int(cmd), 0, float(accel)))
        buf = bytearray()
        deadline = time.monotonic() + self._timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0 or not select.select([self._fd], [], [], rem)[0]:
                raise TimeoutError(f"Timeout waiting for reply on {self.port}")
            buf.extend(os.read(self._fd, 256))
            idx = buf.find(STATE_MAGIC_BYTES)
            if idx != -1 and len(buf) - idx >= STATE_STRUCT.size:
                u = STATE_STRUCT.unpack_from(buf, idx)
                return State(Mode(u[1]), bool(u[2]), u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], Fault(u[13]))

    def step(self, accel: float) -> State:  return self.send(Cmd.ACCEL, accel)
    def disable(self) -> State:             return self.send(Cmd.DISABLE)
    def home(self) -> State:                return self.send(Cmd.HOME)
    def zero_pendulum(self) -> State:       return self.send(Cmd.ZERO_PEND)

    def close(self) -> None:
        if self._fd >= 0:
            try: self.disable()
            except Exception: pass
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> FurutaRobot: return self
    def __exit__(self, *_: object) -> None: self.close()


def draw_panels(
    motor_pos: float,
    motor_vel: float,
    pend_pos: float,
    pend_vel: float,
    limits: tuple[float, float] | None = None,
    *,
    pend_color: object | None = None,
    accel_arrow: float = 0.0,
    hud_height: int = 160,
) -> None:
    """Draw background, arm (top-down), pendulum panels, and bottom HUD card."""
    import pyray as rl

    bg, panel, grid = rl.Color(18, 20, 26, 255), rl.Color(28, 32, 42, 255), rl.Color(55, 62, 78, 255)
    text, muted = rl.Color(230, 235, 245, 255), rl.Color(145, 155, 175, 255)
    accent, pend = rl.Color(86, 182, 245, 255), pend_color or rl.Color(250, 179, 71, 255)
    green, red = rl.Color(80, 215, 130, 255), rl.Color(240, 85, 85, 255)

    rl.clear_background(bg)
    for rect in (rl.Rectangle(20, 20, 430, 325), rl.Rectangle(470, 20, 430, 325), rl.Rectangle(20, 360, 880, hud_height)):
        rl.draw_rectangle_rounded(rect, 0.06, 8, panel)

    # Left panel: top-down arm
    cx, cy, r = 235, 190, 110
    rl.draw_text("Arm (Top-Down)", 36, 30, 20, text)
    rl.draw_circle_lines(cx, cy, r, grid)
    rl.draw_line(cx, cy - r - 8, cx, cy + r + 8, grid)
    rl.draw_line(cx - r - 8, cy, cx + r + 8, cy, grid)
    if limits is not None:
        for lim in limits:
            rl.draw_line_ex(rl.Vector2(cx, cy), rl.Vector2(cx + (r + 12) * math.sin(lim), cy - (r + 12) * math.cos(lim)), 2, red)
    ax, ay = cx + r * math.sin(motor_pos), cy - r * math.cos(motor_pos)
    rl.draw_line_ex(rl.Vector2(cx, cy), rl.Vector2(ax, ay), 6, accent)
    rl.draw_circle(cx, cy, 8, text)
    rl.draw_circle(int(ax), int(ay), 9, accent)
    if abs(accel_arrow) > 0.1:
        sgn, alen = (1 if accel_arrow > 0 else -1), min(55.0, abs(accel_arrow) * 2.5)
        rl.draw_line_ex(rl.Vector2(ax, ay), rl.Vector2(ax + math.cos(motor_pos) * sgn * alen, ay + math.sin(motor_pos) * sgn * alen), 3, green)
    rl.draw_text(f"pos={math.degrees(motor_pos):+6.1f} deg   vel={motor_vel:+5.2f} rad/s", 36, 318, 16, muted)

    # Right panel: pendulum (0 = down, +-pi = up)
    px, py = 685, 190
    rl.draw_text("Pendulum", 486, 30, 20, text)
    rl.draw_circle_lines(px, py, r, grid)
    rl.draw_line(px, py - r - 8, px, py + r + 8, grid)
    rl.draw_line(px - r - 8, py, px + r + 8, py, grid)
    rl.draw_circle_lines(px, py - r, 5, green)
    bx, by = px + r * math.sin(pend_pos), py + r * math.cos(pend_pos)
    rl.draw_line_ex(rl.Vector2(px, py), rl.Vector2(bx, by), 5, pend)
    rl.draw_circle(px, py, 7, text)
    rl.draw_circle(int(bx), int(by), 11, pend)
    rl.draw_text(f"pos={math.degrees(pend_pos):+6.1f} deg   vel={pend_vel:+6.2f} rad/s", 486, 318, 16, muted)


def run_visualizer(port: str | None = None) -> None:
    import pyray as rl

    BG = rl.Color(18, 20, 26, 255)
    TEXT, MUTED, ACCENT = rl.Color(230, 235, 245, 255), rl.Color(145, 155, 175, 255), rl.Color(86, 182, 245, 255)
    GREEN, YELLOW, RED = rl.Color(80, 215, 130, 255), rl.Color(245, 205, 75, 255), rl.Color(240, 85, 85, 255)
    MODE_COL = {Mode.DISABLED: ACCENT, Mode.ACTIVE: GREEN, Mode.HOMING: YELLOW, Mode.FAULT: RED}

    robot = FurutaRobot(port=port)
    print(f"Connected to Furuta robot on {robot.port}")

    rl.set_trace_log_level(rl.LOG_WARNING)
    rl.init_window(920, 540, f"Furuta Pendulum - {robot.port}")
    rl.set_target_fps(60)

    accel_mag, active, rtt_ms = 12.0, False, 0.0
    state = robot.send()

    try:
        while not rl.window_should_close() and not rl.is_key_pressed(rl.KEY_Q):
            if rl.is_key_pressed(rl.KEY_SPACE): active = False; state = robot.disable()
            if rl.is_key_pressed(rl.KEY_H):     active = False; state = robot.home()
            if rl.is_key_pressed(rl.KEY_Z):     state = robot.zero_pendulum()
            if rl.is_key_pressed(rl.KEY_MINUS): accel_mag = max(2.0, accel_mag - 2.0)
            if rl.is_key_pressed(rl.KEY_EQUAL): accel_mag = min(60.0, accel_mag + 2.0)

            left, right, brake = rl.is_key_down(rl.KEY_A), rl.is_key_down(rl.KEY_D), rl.is_key_down(rl.KEY_S)
            if (left or right or brake) and state.mode == Mode.DISABLED:
                active = True

            cmd_accel = (
                -accel_mag if (left and not right)
                else +accel_mag if (right and not left)
                else max(-40.0, min(40.0, -12.0 * state.motor_vel)) if brake
                else 0.0
            )

            t0 = time.perf_counter()
            if active and state.mode not in (Mode.HOMING, Mode.FAULT):
                state = robot.step(cmd_accel)
                if state.mode == Mode.FAULT:
                    active = False
            else:
                state = robot.send()
            rtt_ms = 0.8 * rtt_ms + 0.2 * (time.perf_counter() - t0) * 1000.0

            # Draw
            rl.begin_drawing()
            draw_panels(
                state.motor_pos, state.motor_vel, state.pend_pos, state.pend_vel,
                (state.limit_min, state.limit_max) if state.homed else None,
                accel_arrow=cmd_accel if state.mode == Mode.ACTIVE else 0.0,
            )

            # Bottom HUD
            rl.draw_rectangle_rounded(rl.Rectangle(36, 374, 114, 26), 0.25, 6, MODE_COL[state.mode])
            rl.draw_text(state.mode.name, 48, 379, 16, BG)
            rl.draw_text("HOMED" if state.homed else "UNHOMED", 166, 379, 16, GREEN if state.homed else YELLOW)
            rl.draw_text(f"accel={cmd_accel:+5.1f} (mag={accel_mag:.0f}) rad/s2   RTT={rtt_ms:4.1f} ms", 265, 379, 16, TEXT)

            # StallGuard bar (active during StealthChop homing; SpreadCycle used in ACTIVE)
            bx0, by0, bw, bh = 36, 414, 340, 16
            rl.draw_rectangle(bx0, by0, bw, bh, BG)
            rl.draw_rectangle(bx0, by0, int(bw * min(1.0, state.sg_result / 510.0)), bh, RED if state.sg_result < 120 else GREEN)
            tx = bx0 + int(bw * (120 / 510.0))
            rl.draw_line_ex(rl.Vector2(tx, by0 - 3), rl.Vector2(tx, by0 + bh + 3), 2, YELLOW)
            rl.draw_text(f"SG={state.sg_result:3d}/510  (homing thr=60)", 390, 414, 15, TEXT)

            # Diagnostics & help
            drv = ",".join(state.drv_flags) or "OK"
            cs, stealth = (state.drv_status >> 16) & 0x1F, int(bool(state.drv_status & (1 << 30)))
            rl.draw_text(f"TMC2209: CS={cs:2d} Stealth={stealth} DRV={drv}  |  AS5600: {state.magnet_status}", 36, 444, 15, MUTED)
            faults = ",".join(state.fault_names) or "NONE"
            if state.mode == Mode.FAULT:
                faults += "  (Space to clear)"
            rl.draw_text(f"FAULTS: {faults}", 36, 468, 15, RED if state.fault_names else GREEN)
            rl.draw_text("[A/D] Accel  [S] Brake  [Space] Disable/Clear  [H] Home  [Z] Zero  [-/=] Mag  [Q] Quit", 36, 496, 14, MUTED)
            rl.end_drawing()
    finally:
        robot.close()
        rl.close_window()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Furuta pendulum USB client & Raylib 2D visualizer")
    p.add_argument("--port", default=None)
    run_visualizer(port=p.parse_args().port)
