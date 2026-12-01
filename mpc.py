"""Pure single-mode NumPy MPPI controller (swing-up AND upright balance) + Foxglove MCAP logging.

Usage:
  uv run mpc.py --sim          # test swing-up + balance in Raylib simulator (logs mpc.mcap)
  uv run mpc.py                # run on the real Furuta robot (logs mpc.mcap)
  uv run mpc.py --no-log       # disable MCAP logging
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from client import FurutaRobot, Mode, draw_panels
from sim import FurutaParams, McapLog, correct_pend, step as sim_step, wrap_pi


class FurutaMPC:
    """Pure single-mode textbook MPPI: one Gaussian proposal, one cost function, zero mode switches."""

    def __init__(
        self,
        params: FurutaParams,
        dt: float = 0.015,
        horizon: int = 40,
        n_samples: int = 512,
        sigma_frac: float = 0.55,
        rho: float = 0.65,
        seed: int = 0,
    ) -> None:
        self.p = params
        self.dt = dt
        self.H = horizon
        self.N = n_samples
        self.sigma = sigma_frac * params.max_accel
        self.rho = rho
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros(horizon)

    def reset(self) -> None:
        self.U[:] = 0.0

    def act(self, state: np.ndarray) -> float:
        """Return arm angular acceleration (rad/s^2) for state [theta, theta_dot, alpha, alpha_dot]."""
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0.0

        # Single correlated Gaussian proposal
        raw = self.rng.normal(0.0, self.sigma, size=(self.N, self.H))
        eps = np.empty_like(raw)
        eps[:, 0] = raw[:, 0]
        b = math.sqrt(1.0 - self.rho * self.rho)
        for t in range(1, self.H):
            eps[:, t] = self.rho * eps[:, t - 1] + b * raw[:, t]
        U_cand = np.clip(self.U[None, :] + eps, -self.p.max_accel, self.p.max_accel)
        U_cand[0] = self.U

        # Vectorized rollout scored purely by cost (maximize -cos(alpha))
        x = np.broadcast_to(state, (self.N, 4)).copy()
        cost = np.zeros(self.N)
        lim = 0.85 * self.p.limit_max
        for t in range(self.H):
            u_t = U_cand[:, t]
            x = sim_step(x, u_t, self.p, self.dt, substeps=2)
            th, thd, al = x[:, 0], x[:, 1], x[:, 2]
            lp = np.maximum(0.0, np.abs(th) - lim)
            cost += (
                120.0 * (1.0 + np.cos(al))
                + 4.0 * (th * th)
                + 0.15 * (thd * thd)
                + 1500.0 * (lp * lp)
                + 0.001 * (u_t * u_t)
            )
        cost += 400.0 * (1.0 + np.cos(x[:, 2])) + 8.0 * (x[:, 3] ** 2) + 25.0 * (x[:, 0] ** 2)

        # Scale-free softmax weighting
        c0 = cost - np.min(cost)
        lam = max(2.0, 0.10 * float(np.median(c0)))
        w = np.exp(-c0 / lam)
        w /= np.sum(w)
        self.U = np.clip(w @ U_cand, -self.p.max_accel, self.p.max_accel)
        return float(self.U[0])


def run_viz(params: FurutaParams, use_sim: bool, port: str | None, log_path: str | None) -> None:
    import pyray as rl

    BG = rl.Color(18, 20, 26, 255)
    TEXT, MUTED, ACCENT = rl.Color(230, 235, 245, 255), rl.Color(145, 155, 175, 255), rl.Color(86, 182, 245, 255)
    GREEN, YELLOW, RED = rl.Color(80, 215, 130, 255), rl.Color(245, 205, 75, 255), rl.Color(240, 85, 85, 255)

    dt = 0.015  # ~67 Hz MPPI loop
    mpc = FurutaMPC(params, dt=dt)
    robot = None if use_sim else FurutaRobot(port=port)
    mcap_log = McapLog(log_path) if log_path else None
    sim_state = np.array([0.0, 0.0, 0.05, 0.0])

    title = "Furuta MPPI [SIM]" if use_sim else f"Furuta MPPI [ROBOT {robot.port}]"
    rl.set_trace_log_level(rl.LOG_WARNING)
    rl.init_window(920, 520, title)
    rl.set_target_fps(int(round(1.0 / dt)))

    mpc_enabled = use_sim  # auto-start in sim; require Enter on real robot for safety
    cmd_u, solve_ms = 0.0, 5.5
    fault_str, homed, mode_str = "NONE", use_sim, "MPPI"

    try:
        while not rl.window_should_close() and not rl.is_key_pressed(rl.KEY_Q):
            if rl.is_key_pressed(rl.KEY_ENTER):
                mpc_enabled = not mpc_enabled
                mpc.reset()
                if not mpc_enabled and robot is not None:
                    robot.disable()
            if rl.is_key_pressed(rl.KEY_SPACE):
                mpc_enabled = False
                mpc.reset()
                if robot is not None:
                    robot.disable()
            if use_sim and rl.is_key_pressed(rl.KEY_R):
                sim_state = np.array([0.0, 0.0, 0.05, 0.0])
                mpc.reset()
            if use_sim and rl.is_key_pressed(rl.KEY_K):
                sim_state[3] += 3.5
            if robot is not None and rl.is_key_pressed(rl.KEY_H):
                mpc_enabled = False
                robot.home()
            if robot is not None and rl.is_key_pressed(rl.KEY_Z):
                robot.zero_pendulum()

            t0 = time.perf_counter()
            if use_sim:
                cmd_u = mpc.act(sim_state) if mpc_enabled else 0.0
                solve_ms = 0.8 * solve_ms + 0.2 * (time.perf_counter() - t0) * 1000.0
                sim_state = sim_step(sim_state, cmd_u, params, dt, substeps=4)
                x = sim_state
                mode_str = "MPPI" if mpc_enabled else "IDLE"
            else:
                s = robot.send()
                homed = s.homed
                fault_str = ",".join(s.fault_names) or "NONE"
                mode_str = s.mode.name
                al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                x = np.array([s.motor_pos, s.motor_vel, al_c, ald_c])
                if mpc_enabled and s.homed and s.mode not in (Mode.HOMING, Mode.FAULT):
                    delay_s = min(0.012, solve_ms * 1e-3)
                    x_pred = sim_step(x, cmd_u, params, delay_s, substeps=2)
                    cmd_u = mpc.act(x_pred)
                    solve_ms = 0.8 * solve_ms + 0.2 * (time.perf_counter() - t0) * 1000.0
                    s = robot.step(cmd_u)
                    al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                    x = np.array([s.motor_pos, s.motor_vel, al_c, ald_c])
                    mode_str = "MPPI"
                    if s.mode == Mode.FAULT:
                        mpc_enabled = False
                else:
                    cmd_u = 0.0
                    if mpc_enabled and not s.homed:
                        mpc_enabled = False

            up_err_deg = abs(math.degrees(float(wrap_pi(x[2] - math.pi))))
            if mcap_log is not None:
                ts = time.time_ns()
                mcap_log.write("/state", {
                    "motor_pos": float(x[0]), "motor_vel": float(x[1]),
                    "pend_pos": float(x[2]), "pend_vel": float(x[3]),
                    "motor_deg": math.degrees(x[0]), "pend_deg": math.degrees(x[2]),
                    "accel": float(cmd_u),
                }, ts)
                mcap_log.write("/mpc", {
                    "u": float(cmd_u), "solve_ms": float(solve_ms), "upright_err_deg": float(up_err_deg),
                }, ts)

            # Draw
            balanced = mpc_enabled and up_err_deg < 10.0
            rl.begin_drawing()
            draw_panels(
                x[0], x[1], x[2], x[3],
                (params.limit_min, params.limit_max),
                pend_color=GREEN if balanced else None,
                hud_height=140,
            )

            badge_col = GREEN if balanced else (YELLOW if mpc_enabled else ACCENT)
            rl.draw_rectangle_rounded(rl.Rectangle(36, 376, 130, 28), 0.25, 6, badge_col)
            rl.draw_text(mode_str, 48, 382, 16, BG)
            rl.draw_text(
                f"u={cmd_u:+6.1f}/{params.max_accel:.0f} rad/s2   solve={solve_ms:4.1f} ms   up_err={up_err_deg:5.1f} deg",
                180, 382, 16, TEXT,
            )
            if use_sim:
                rl.draw_text("[Enter] Toggle MPPI   [K] Kick pendulum   [R] Reset   [Q] Quit", 36, 424, 15, MUTED)
            else:
                rl.draw_text(f"HOMED={homed}   FAULTS: {fault_str}", 36, 420, 15, RED if fault_str != "NONE" else GREEN)
                rl.draw_text("[H] Home   [Z] Zero Pend   [Enter] Start/Stop MPPI   [Space] Disable   [Q] Quit", 36, 454, 15, MUTED)
            rl.end_drawing()
    finally:
        if mcap_log is not None:
            mcap_log.close()
            print(f"Saved Foxglove log to {log_path}")
        if robot is not None:
            robot.close()
        rl.close_window()


def main() -> None:
    p = argparse.ArgumentParser(description="Furuta pendulum pure single-mode NumPy MPPI controller")
    p.add_argument("--sim", action="store_true", help="Run in offline simulator instead of real robot")
    p.add_argument("--port", default=None)
    p.add_argument("--params", default="params.json")
    p.add_argument("--log", default="mpc.mcap", help="MCAP output path")
    p.add_argument("--no-log", action="store_true", help="Disable MCAP logging")
    args = p.parse_args()
    run_viz(FurutaParams.load(args.params), use_sim=args.sim, port=args.port, log_path=None if args.no_log else args.log)


if __name__ == "__main__":
    main()
