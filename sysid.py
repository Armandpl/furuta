"""System identification & max-accel calibration for the Furuta pendulum (pure NumPy + MCAP).

Usage:
  uv run sysid.py                    # home -> max_accel -> excitation -> fit -> sysid.mcap + params.json
  uv run sysid.py --skip-accel       # skip max_accel test, only run excitation + fit
  uv run sysid.py --fit-only         # refit params.json from sysid.mcap offline
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import time

import numpy as np

from client import FurutaRobot, Mode, State
from sim import FurutaParams, McapLog, read_mcap, step as sim_step, wrap_pi

ENDSTOP_MARGIN = 0.12  # must match firmware.c ENDSTOP_MARGIN


def wait_for_home(robot: FurutaRobot) -> tuple[State, float]:
    """Run StallGuard homing; return (final_state, neg_endstop_in_old_frame)."""
    s = robot.home()
    neg_stop = s.motor_pos
    saw_neg_seek = False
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


def calibrate_max_accel(robot: FurutaRobot, limit_max: float) -> float:
    """Find highest no-slip acceleration via triangle bursts + endstop repeatability check."""
    print("\n=== Step 1: Calibrating max no-slip acceleration ===")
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
            print(f"  -> Slip detected at {a:.1f} rad/s^2! Stopping escalation.")
            break
        last_good = a

    safe_accel = round(0.70 * last_good, 1)
    print(f"  Calibrated safe max_accel = {safe_accel:.1f} rad/s^2 (70% of {last_good:.1f})")
    return safe_accel


def collect_excitation(robot: FurutaRobot, limit_max: float, max_accel: float, dt: float = 0.01) -> dict[str, np.ndarray]:
    """Run multi-sine arm excitation (10s) + free pendulum decay (4s) at 100 Hz."""
    print("\n=== Step 2: Collecting system ID excitation data (14s) ===")
    drive_to(robot, 0.0, max_a=15.0)
    print("  Letting pendulum settle for 2.0s before zeroing...")
    time.sleep(2.0)
    robot.zero_pendulum()

    amp = 0.55 * limit_max
    freqs = np.array([0.55, 1.15, 1.85, 2.55])
    weights = np.array([0.40, 0.30, 0.20, 0.10])
    u_lim = 0.65 * max_accel

    n_excite, n_decay = int(10.0 / dt), int(4.0 / dt)
    n_total = n_excite + n_decay

    t_ns = np.zeros(n_total, dtype=np.int64)
    states = np.zeros((n_total, 4))
    accels = np.zeros(n_total)

    base_ns = time.time_ns()
    t_next = time.perf_counter()
    s = robot.send()
    ts0 = s.timestamp_us

    for k in range(n_total):
        t = k * dt
        if k < n_excite:
            env = min(1.0, t / 1.0, (10.0 - t) / 1.0)
            w = 2.0 * np.pi * freqs
            th_ref = env * amp * float(np.sum(weights * np.sin(w * t)))
            thd_ref = env * amp * float(np.sum(weights * w * np.cos(w * t)))
            thdd_ref = -env * amp * float(np.sum(weights * (w * w) * np.sin(w * t)))
            u = thdd_ref + 25.0 * (th_ref - s.motor_pos) + 8.0 * (thd_ref - s.motor_vel)
        else:
            u = 20.0 * (0.0 - s.motor_pos) + 8.0 * (0.0 - s.motor_vel)

        u = float(np.clip(u, -u_lim, u_lim))
        s = robot.step(u)
        dt_us = (s.timestamp_us - ts0) & 0xFFFFFFFF
        t_ns[k] = base_ns + dt_us * 1000
        states[k] = [s.motor_pos, s.motor_vel, s.pend_pos, s.pend_vel]
        accels[k] = u

        t_next += dt
        rem = t_next - time.perf_counter()
        if rem > 0:
            time.sleep(rem)

    robot.disable()
    print(f"  Recorded {n_total} samples (peak pendulum swing = {math.degrees(float(np.max(np.abs(states[:, 2])))):.1f} deg)")
    return {"t_ns": t_ns, "states": states, "accels": accels}


def load_mcap_dataset(path: str) -> dict[str, np.ndarray]:
    msgs = read_mcap(path, topic="/state")
    t_ns = np.array([ts for ts, _ in msgs], dtype=np.int64)
    states = np.array([[m["motor_pos"], m["motor_vel"], m["pend_pos"], m["pend_vel"]] for _, m in msgs])
    accels = np.array([m["accel"] for _, m in msgs])
    return {"t_ns": t_ns, "states": states, "accels": accels}


def save_sysid_mcap(path: str, data: dict[str, np.ndarray], fitted: FurutaParams) -> None:
    """Write /state and 1s rolling open-loop prediction /sysid/pred to an MCAP file for Foxglove."""
    t_ns, states, accels = data["t_ns"], data["states"], data["accels"]
    t = (t_ns - t_ns[0]) * 1e-9
    al_arr = states[:, 2]
    ald_clean = np.gradient(np.unwrap(al_arr), t)

    win = max(1, int(round(1.0 / float(np.median(np.diff(t))))))
    pred_al = np.zeros(len(t))
    x = np.array([states[0, 0], states[0, 1], al_arr[0], ald_clean[0]])
    for k in range(len(t)):
        if k % win == 0:
            x = np.array([states[k, 0], states[k, 1], al_arr[k], ald_clean[k]])
        pred_al[k] = x[2]
        if k + 1 < len(t):
            x[0], x[1] = states[k, 0], states[k, 1]
            x = sim_step(x, accels[k], fitted, float(t[k + 1] - t[k]), substeps=4)

    errs = wrap_pi(pred_al - al_arr)
    rmse_deg = math.degrees(float(np.sqrt(np.mean(errs * errs))))
    print(f"  1.0s open-loop rollout angle RMSE: {rmse_deg:.2f} deg")

    with McapLog(path) as log:
        for k in range(len(t)):
            ts = int(t_ns[k])
            th, thd, al, ald = states[k]
            log.write("/state", {
                "motor_pos": float(th), "motor_vel": float(thd),
                "pend_pos": float(al), "pend_vel": float(ald),
                "motor_deg": math.degrees(th), "pend_deg": math.degrees(al),
                "accel": float(accels[k]),
            }, ts)
            log.write("/sysid/pred", {
                "pend_pos": float(pred_al[k]),
                "pend_deg": math.degrees(pred_al[k]),
                "err_deg": math.degrees(float(errs[k])),
            }, ts)
    print(f"  Saved Foxglove log to {path} (topics: /state, /sysid/pred)")


def fit_params(data: dict[str, np.ndarray], base: FurutaParams) -> FurutaParams:
    """Fit [omega0_sq, gamma, kappa, d_visc] via integral least squares (pure NumPy)."""
    print("\n=== Step 3: Fitting physics parameters (integral least squares) ===")
    t = (data["t_ns"] - data["t_ns"][0]) * 1e-9
    states, accels = data["states"], data["accels"]

    al = states[:, 2]
    ald = np.gradient(np.unwrap(al), t)
    thd = states[:, 1]

    # Integral least squares over W-step windows (avoids differentiating noisy alpha_dot)
    W = 5
    sa, ca = np.sin(al), np.cos(al)
    phi = np.column_stack([-sa, (thd * thd) * sa * ca, -ca * accels, -ald])
    cum = np.vstack([np.zeros((1, 4)), np.cumsum(0.5 * (phi[:-1] + phi[1:]) * np.diff(t)[:, None], axis=0)])
    v, *_ = np.linalg.lstsq(cum[W:] - cum[:-W], ald[W:] - ald[:-W], rcond=None)

    fitted = replace(
        base,
        omega0_sq=float(max(5.0, v[0])),
        gamma=float(np.clip(v[1], 0.2, 1.5)),
        kappa=float(v[2]),
        d_visc=float(max(0.0, v[3])),
    )
    print(f"  Fitted: omega0_sq={fitted.omega0_sq:.2f}, gamma={fitted.gamma:.3f}, "
          f"kappa={fitted.kappa:+.3f}, d_visc={fitted.d_visc:.3f}")
    return fitted


def main() -> None:
    p = argparse.ArgumentParser(description="Furuta pendulum calibration & system ID (MCAP)")
    p.add_argument("--port", default=None)
    p.add_argument("--log", default="sysid.mcap", help="MCAP log path")
    p.add_argument("--skip-accel", action="store_true", help="Skip max_accel slip calibration")
    p.add_argument("--fit-only", action="store_true", help="Refit params.json from existing MCAP offline")
    args = p.parse_args()

    params = FurutaParams.load()
    if args.fit_only:
        data = load_mcap_dataset(args.log)
        fitted = fit_params(data, params)
        fitted.save("params.json")
        save_sysid_mcap(args.log, data, fitted)
        return

    with FurutaRobot(port=args.port) as robot:
        print(f"Connected to {robot.port}. Homing...")
        s, _ = wait_for_home(robot)
        params.limit_min, params.limit_max = round(s.limit_min, 4), round(s.limit_max, 4)
        print(f"Homed! Soft limits: [{params.limit_min:+.3f}, {params.limit_max:+.3f}] rad (±{math.degrees(params.limit_max):.1f} deg)")
        if not args.skip_accel:
            params.max_accel = calibrate_max_accel(robot, params.limit_max)
        data = collect_excitation(robot, params.limit_max, params.max_accel)

    fitted = fit_params(data, params)
    fitted.save("params.json")
    save_sysid_mcap(args.log, data, fitted)
    print("\nSaved params.json — ready for `uv run mpc.py --sim` and `uv run mpc.py`!")


if __name__ == "__main__":
    main()
