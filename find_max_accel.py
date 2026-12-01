"""Find the highest no-slip arm acceleration for the Furuta pendulum (the only calibration needed).

Usage:
  uv run find_max_accel.py
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from client import FurutaRobot, Mode, State

ENDSTOP_MARGIN = 0.12  # must match firmware.c ENDSTOP_MARGIN


def wait_for_home(robot: FurutaRobot) -> tuple[State, float]:
    """Run StallGuard homing; return (final_state, neg_endstop_in_old_frame)."""
    s = robot.home()
    neg_stop, saw_neg_seek = s.motor_pos, False
    t0 = time.monotonic()
    while time.monotonic() - t0 < 15.0:
        s = robot.send()
        if s.mode == Mode.HOMING:
            if s.motor_vel < -0.5:
                saw_neg_seek = True
            if saw_neg_seek and s.motor_vel <= 0.2:
                neg_stop = min(neg_stop, s.motor_pos)
            elif saw_neg_seek and s.motor_vel > 0.5:
                saw_neg_seek = False
        elif s.mode == Mode.DISABLED and s.homed:
            return s, neg_stop
        elif s.mode == Mode.FAULT:
            raise RuntimeError(f"Homing faulted: {s.fault_names}")
        time.sleep(0.01)
    raise TimeoutError("Homing timed out")


def drive_to(robot: FurutaRobot, target_pos: float, max_a: float = 15.0, tol: float = 0.02, timeout: float = 3.0) -> State:
    """Smoothly bring arm to target_pos at zero velocity."""
    t0 = time.monotonic()
    s = robot.send()
    while time.monotonic() - t0 < timeout:
        err = target_pos - s.motor_pos
        if abs(err) < tol and abs(s.motor_vel) < 0.1:
            return robot.disable()
        v_des = math.copysign(min(4.0, math.sqrt(2.0 * max_a * abs(err))), err)
        u = max(-max_a, min(max_a, 15.0 * (v_des - s.motor_vel)))
        s = robot.step(u)
        time.sleep(0.01)
    return robot.disable()


def find_max_accel(robot: FurutaRobot, limit_max: float) -> float:
    """Escalate triangle acceleration bursts until endstop drift indicates a skipped step."""
    print("\n=== Finding max no-slip acceleration ===")
    phys_min = -(limit_max + ENDSTOP_MARGIN)
    candidates = [40.0, 80.0, 120.0, 160.0, 200.0, 250.0, 300.0]
    last_good, dt = 40.0, 0.01

    for a in candidates:
        T = min(math.sqrt(0.55 * limit_max / a), 22.0 / a, 0.20)
        steps_T = max(3, int(round(T / dt)))
        seq = ([+a] * steps_T) + ([-a] * (2 * steps_T)) + ([+a] * steps_T)

        t_next = time.perf_counter()
        for u in seq:
            s = robot.step(u)
            if s.mode == Mode.FAULT:
                break
            t_next += dt
            rem = t_next - time.perf_counter()
            if rem > 0:
                time.sleep(rem)

        drive_to(robot, 0.0, max_a=20.0)
        s_home, neg_stop = wait_for_home(robot)
        slip = abs(neg_stop - phys_min)
        phys_min = -(s_home.limit_max + ENDSTOP_MARGIN)
        print(f"  a = {a:5.1f} rad/s^2  (T={steps_T*dt:.2f}s, v_peak={a*steps_T*dt:4.1f} rad/s)  -> endstop drift = {math.degrees(slip):5.2f} deg")
        if slip > 0.12:  # > 6.9 deg (above StallGuard homing jitter; catches real stepper slip)
            print(f"  -> Step skip detected at {a:.1f} rad/s^2! Stopping escalation.")
            break
        last_good = a

    safe_accel = round(0.70 * last_good, 1)
    print(f"  Calibrated safe max_accel = {safe_accel:.1f} rad/s^2 (70% of {last_good:.1f})")
    return safe_accel


def load_limits(path: str | Path = "limits.json") -> dict[str, float]:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    return {"max_accel": 210.0, "limit_min": -1.27, "limit_max": 1.27}


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate max no-slip arm acceleration")
    p.add_argument("--port", default=None)
    p.add_argument("--out", default="limits.json")
    args = p.parse_args()

    with FurutaRobot(port=args.port) as robot:
        print(f"Connected to {robot.port}. Homing...")
        s, _ = wait_for_home(robot)
        limit_min, limit_max = round(s.limit_min, 4), round(s.limit_max, 4)
        print(f"Homed! Soft limits: [{limit_min:+.3f}, {limit_max:+.3f}] rad (±{math.degrees(limit_max):.1f} deg)")
        max_accel = find_max_accel(robot, limit_max)

    out = {"max_accel": max_accel, "limit_min": limit_min, "limit_max": limit_max}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {args.out}: {out}")


if __name__ == "__main__":
    main()
