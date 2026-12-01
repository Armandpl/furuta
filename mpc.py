"""Pure single-mode NumPy 5-state lag-aware box-iLQR controller + Foxglove MCAP logging.

Usage:
  uv run mpc.py --sim          # test swing-up + balance in Raylib simulator (logs mpc.mcap)
  uv run mpc.py                # run on the real Furuta robot (logs mpc.mcap)
  uv run mpc.py --bench        # headless 5-trial live benchmark on the real robot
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
    """5-state lag-aware box-iLQR: x = [theta, theta_dot, alpha, alpha_dot, a_eff].

    Single smooth cost (1 + cos(alpha) + rate penalty (u - a_eff)^2), closed-loop warm start, zero mode switches.
    """

    def __init__(
        self,
        params: FurutaParams,
        dt: float = 0.012,
        horizon: int = 60,
        max_iters: int = 5,
        tau_lag: float = 0.006,
        w_al: float = 250.0,
        w_ald: float = 0.25,
        w_th: float = 8.0,
        w_thd: float = 0.60,
        w_u: float = 2.0e-3,
        w_du: float = 4.5e-3,
        w_lim: float = 2500.0,
        w_term: float = 6.0,
    ) -> None:
        self.p = params
        self.dt = dt
        self.H = horizon
        self.max_iters = max_iters
        self.beta = 1.0 - math.exp(-dt / tau_lag) if tau_lag > 1e-5 else 1.0
        self.w_al, self.w_ald = w_al, w_ald
        self.w_th, self.w_thd = w_th, w_thd
        self.w_u, self.w_du, self.w_lim, self.w_term = w_u, w_du, w_lim, w_term
        self.lim = 0.85 * params.limit_max
        self.U = np.zeros(horizon)
        self.X = np.zeros((horizon + 1, 5))
        self.K = np.zeros((horizon, 5))
        self.a_eff = 0.0
        self._warm = False

    def reset(self) -> None:
        self.U[:] = 0.0
        self.X[:] = 0.0
        self.K[:] = 0.0
        self.a_eff = 0.0
        self._warm = False

    def _rollout(
        self,
        x0: np.ndarray,
        U_ref: np.ndarray,
        X_ref: np.ndarray | None = None,
        k_ff: np.ndarray | None = None,
        K_fb: np.ndarray | None = None,
        alpha_ls: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        p, h, H, beta = self.p, self.dt, self.H, self.beta
        w0, gam, kap, dv, u_max = p.omega0_sq, p.gamma, p.kappa, p.d_visc, p.max_accel
        hh, pi, two_pi = 0.5 * h, math.pi, 2.0 * math.pi
        sin, cos = math.sin, math.cos

        u_list = U_ref.tolist()
        k_list = k_ff.tolist() if k_ff is not None else None
        fb = K_fb is not None and X_ref is not None
        x_list = X_ref.tolist() if fb else None
        K_list = K_fb.tolist() if fb else None

        th, thd, al, ald, ae = float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]), float(x0[4])
        X_out = [[th, thd, al, ald, ae]]
        U_out = [0.0] * H

        for t in range(H):
            u = u_list[t]
            if k_list is not None:
                u += alpha_ls * k_list[t]
            if fb:
                xr, Kt = x_list[t], K_list[t]
                d2 = ((al - xr[2] + pi) % two_pi) - pi
                u += Kt[0] * (th - xr[0]) + Kt[1] * (thd - xr[1]) + Kt[2] * d2 + Kt[3] * (ald - xr[3]) + Kt[4] * (ae - xr[4])
            if u > u_max:
                u = u_max
            elif u < -u_max:
                u = -u_max
            U_out[t] = u

            ae_next = ae + beta * (u - ae)
            a_mid = 0.5 * (ae + ae_next)

            sa, ca = sin(al), cos(al)
            aldd1 = -w0 * sa + gam * thd * thd * sa * ca - kap * ca * ae - dv * ald
            thd_m = thd + hh * a_mid
            al_m = al + hh * ald
            ald_m = ald + hh * aldd1
            sam, cam = sin(al_m), cos(al_m)
            aldd2 = -w0 * sam + gam * thd_m * thd_m * sam * cam - kap * cam * a_mid - dv * ald_m

            th += h * thd_m
            thd += h * a_mid
            al += h * ald_m
            ald += h * aldd2
            ae = ae_next
            X_out.append([th, thd, al, ald, ae])
        return np.array(X_out, dtype=np.float64), np.array(U_out, dtype=np.float64)

    def _jacobians(self, X: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, h, H, beta = self.p, self.dt, self.H, self.beta
        thd, al, ald, ae = X[:H, 1], X[:H, 2], X[:H, 3], X[:H, 4]
        a_mid = ae + 0.5 * beta * (U - ae)
        dam_dae, dam_du = 1.0 - 0.5 * beta, 0.5 * beta

        sa, ca = np.sin(al), np.cos(al)
        aldd1 = -p.omega0_sq * sa + p.gamma * thd * thd * sa * ca - p.kappa * ca * ae - p.d_visc * ald
        c2a = ca * ca - sa * sa
        d1_thd = 2.0 * p.gamma * thd * sa * ca
        d1_al = -p.omega0_sq * ca + p.gamma * thd * thd * c2a + p.kappa * sa * ae
        d1_ald = -p.d_visc
        d1_ae = -p.kappa * ca

        thd_m = thd + 0.5 * h * a_mid
        al_m = al + 0.5 * h * ald
        ald_m = ald + 0.5 * h * aldd1

        sam, cam = np.sin(al_m), np.cos(al_m)
        c2am = cam * cam - sam * sam
        d2_thdm = 2.0 * p.gamma * thd_m * sam * cam
        d2_alm = -p.omega0_sq * cam + p.gamma * thd_m * thd_m * c2am + p.kappa * sam * a_mid
        d2_aldm = -p.d_visc
        d2_amid = -p.kappa * cam

        hh = 0.5 * h * h
        A = np.zeros((H, 5, 5))
        A[:, 0, 0] = 1.0
        A[:, 0, 1] = h
        A[:, 0, 4] = hh * dam_dae
        A[:, 1, 1] = 1.0
        A[:, 1, 4] = h * dam_dae
        A[:, 2, 1] = hh * d1_thd
        A[:, 2, 2] = 1.0 + hh * d1_al
        A[:, 2, 3] = h + hh * d1_ald
        A[:, 2, 4] = hh * d1_ae
        A[:, 3, 1] = h * (d2_thdm + d2_aldm * 0.5 * h * d1_thd)
        A[:, 3, 2] = h * (d2_alm + d2_aldm * 0.5 * h * d1_al)
        A[:, 3, 3] = 1.0 + h * (d2_alm * 0.5 * h + d2_aldm * (1.0 + 0.5 * h * d1_ald))
        A[:, 3, 4] = h * (d2_thdm * 0.5 * h * dam_dae + d2_aldm * 0.5 * h * d1_ae + d2_amid * dam_dae)
        A[:, 4, 4] = 1.0 - beta

        B = np.zeros((H, 5))
        B[:, 0] = hh * dam_du
        B[:, 1] = h * dam_du
        B[:, 3] = h * (d2_thdm * 0.5 * h * dam_du + d2_amid * dam_du)
        B[:, 4] = beta
        return A, B

    def _cost(self, X: np.ndarray, U: np.ndarray) -> float:
        p = self.p
        th, thd, al, ald, ae = X[:-1, 0], X[:-1, 1], X[:-1, 2], X[:-1, 3], X[:-1, 4]
        s_stop = th + thd * np.abs(thd) / (2.0 * p.brake_accel)
        lp = np.maximum(0.0, np.abs(s_stop) - self.lim)
        lp_th = np.maximum(0.0, np.abs(th) - self.lim)
        du = U - ae
        stage = (
            self.w_al * (1.0 + np.cos(al))
            + 0.5 * self.w_th * th * th
            + 0.5 * self.w_thd * thd * thd
            + 0.5 * self.w_ald * ald * ald
            + 0.5 * self.w_lim * (lp * lp + lp_th * lp_th)
            + 0.5 * self.w_u * U * U
            + 0.5 * self.w_du * du * du
        )
        thT, thdT, alT, aldT, aeT = X[-1]
        sT = thT + thdT * abs(thdT) / (2.0 * p.brake_accel)
        lpT = max(0.0, abs(sT) - self.lim)
        term = self.w_term * (
            self.w_al * (1.0 + math.cos(alT))
            + 0.5 * (self.w_th * 3.0) * thT * thT
            + 0.5 * (self.w_thd * 2.0) * thdT * thdT
            + 0.5 * (self.w_ald * 15.0) * aldT * aldT
            + 0.5 * self.w_lim * lpT * lpT
            + 0.5 * self.w_u * aeT * aeT
        )
        return (float(np.sum(stage)) + term) * self.dt

    def _cost_derivs(self, X: np.ndarray, U: np.ndarray):
        p, dt, H = self.p, self.dt, self.H
        th, thd, al, ald, ae = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]

        lx = np.zeros((H + 1, 5))
        lxx = np.zeros((H + 1, 5, 5))
        lux = np.zeros((H, 5))

        du = U - ae[:H]
        lx[:H, 0] = self.w_th * th[:H]
        lx[:H, 1] = self.w_thd * thd[:H]
        lx[:H, 2] = -self.w_al * np.sin(al[:H])
        lx[:H, 3] = self.w_ald * ald[:H]
        lx[:H, 4] = -self.w_du * du

        lxx[:H, 0, 0] = self.w_th
        lxx[:H, 1, 1] = self.w_thd
        lxx[:H, 2, 2] = self.w_al * np.maximum(0.15, -np.cos(al[:H]))
        lxx[:H, 3, 3] = self.w_ald
        lxx[:H, 4, 4] = self.w_du
        lux[:, 4] = -self.w_du

        s_stop = th[:H] + thd[:H] * np.abs(thd[:H]) / (2.0 * p.brake_accel)
        ex = np.maximum(0.0, np.abs(s_stop) - self.lim)
        act = ex > 0.0
        if np.any(act):
            sgn = np.sign(s_stop[act])
            ds = np.abs(thd[:H][act]) / p.brake_accel
            g = self.w_lim * ex[act] * sgn
            lx[:H, 0][act] += g
            lx[:H, 1][act] += g * ds
            lxx[:H, 0, 0][act] += self.w_lim
            lxx[:H, 0, 1][act] += self.w_lim * ds
            lxx[:H, 1, 0][act] += self.w_lim * ds
            lxx[:H, 1, 1][act] += self.w_lim * ds * ds

        ex_th = np.maximum(0.0, np.abs(th[:H]) - self.lim)
        act_th = ex_th > 0.0
        if np.any(act_th):
            lx[:H, 0][act_th] += self.w_lim * ex_th[act_th] * np.sign(th[:H][act_th])
            lxx[:H, 0, 0][act_th] += self.w_lim

        wt = self.w_term
        lx[H, 0] = wt * (self.w_th * 3.0) * th[H]
        lx[H, 1] = wt * (self.w_thd * 2.0) * thd[H]
        lx[H, 2] = -wt * self.w_al * math.sin(al[H])
        lx[H, 3] = wt * (self.w_ald * 15.0) * ald[H]
        lx[H, 4] = wt * self.w_u * ae[H]

        lxx[H, 0, 0] = wt * (self.w_th * 3.0)
        lxx[H, 1, 1] = wt * (self.w_thd * 2.0)
        lxx[H, 2, 2] = wt * self.w_al * max(0.15, -math.cos(al[H]))
        lxx[H, 3, 3] = wt * (self.w_ald * 15.0)
        lxx[H, 4, 4] = wt * self.w_u

        sT = th[H] + thd[H] * abs(thd[H]) / (2.0 * p.brake_accel)
        exT = max(0.0, abs(sT) - self.lim)
        if exT > 0.0:
            sgnT = 1.0 if sT >= 0.0 else -1.0
            dsT = abs(thd[H]) / p.brake_accel
            gT = wt * self.w_lim * exT * sgnT
            lx[H, 0] += gT
            lx[H, 1] += gT * dsT
            lxx[H, 0, 0] += wt * self.w_lim
            lxx[H, 0, 1] += wt * self.w_lim * dsT
            lxx[H, 1, 0] += wt * self.w_lim * dsT
            lxx[H, 1, 1] += wt * self.w_lim * dsT * dsT

        lx *= dt; lxx *= dt; lux *= dt
        lu = ((self.w_u * U) + (self.w_du * du)) * dt
        luu = (self.w_u + self.w_du) * dt
        return lx, lxx, lu, luu, lux

    def act(self, state: np.ndarray) -> float:
        """Return arm angular acceleration (rad/s^2) for state [theta, theta_dot, alpha, alpha_dot]."""
        x0 = np.array([state[0], state[1], state[2], state[3], self.a_eff], dtype=np.float64)
        u_max, H = self.p.max_accel, self.H

        if self._warm:
            U_s = np.empty(H); U_s[:-1] = self.U[1:]; U_s[-1] = 0.0
            X_s = np.empty((H + 1, 5)); X_s[:-1] = self.X[1:]; X_s[-1] = self.X[-1]
            K_s = np.empty((H, 5)); K_s[:-1] = self.K[1:]; K_s[-1] = self.K[-1]
            X, U = self._rollout(x0, U_s, X_ref=X_s, K_fb=K_s)
            J = self._cost(X, U)
            X_ol, U_ol = self._rollout(x0, U_s)
            J_ol = self._cost(X_ol, U_ol)
            if J_ol < J:
                X, U, J = X_ol, U_ol, J_ol
        else:
            U = np.zeros(H)
            X, U = self._rollout(x0, U)
            J = self._cost(X, U)

        # Break exact dead-bottom saddle point (sin(0) == 0 -> zero gradient)
        if np.max(np.abs(U)) < 2.0 and abs(math.sin(x0[2])) < 0.08 and math.cos(x0[2]) > 0.0 and abs(x0[3]) < 0.5:
            n1 = max(8, int(0.12 / self.dt))
            U = np.zeros(H)
            U[:n1] = 0.25 * u_max
            U[n1:2 * n1 + 4] = -0.25 * u_max
            X, U = self._rollout(x0, U)
            J = self._cost(X, U)

        mu = 1e-4
        k_ff = np.empty(H)
        K_fb = np.empty((H, 5))
        n_iters = self.max_iters if self._warm else max(12, self.max_iters)

        for _ in range(n_iters):
            A, B = self._jacobians(X, U)
            lx, lxx, lu, luu, lux = self._cost_derivs(X, U)

            Vx, Vxx = lx[H].copy(), lxx[H].copy()
            ok, max_k = True, 0.0

            for t in range(H - 1, -1, -1):
                At, Bt = A[t], B[t]
                Vxx_r = Vxx.copy()
                Vxx_r[0, 0] += mu; Vxx_r[1, 1] += mu; Vxx_r[2, 2] += mu; Vxx_r[3, 3] += mu; Vxx_r[4, 4] += mu

                AV = At.T @ Vxx
                Qx = lx[t] + At.T @ Vx
                Qu = float(lu[t] + Bt @ Vx)
                Qxx = lxx[t] + AV @ At
                Vxx_r_B = Vxx_r @ Bt
                Qux = lux[t] + Vxx_r_B @ At
                Quu = float(luu + Bt @ Vxx_r_B)

                if Quu <= 1e-9:
                    ok = False
                    break

                ut = float(U[t])
                if (ut >= u_max - 1e-6 and Qu < 0.0) or (ut <= -u_max + 1e-6 and Qu > 0.0):
                    kt, Kt = 0.0, np.zeros(5)
                    Vx, Vxx = Qx, Qxx
                else:
                    inv = -1.0 / Quu
                    kt = inv * Qu
                    Kt = inv * Qux
                    Vx = Qx + kt * Qux
                    M = Qxx + np.outer(Kt, Qux)
                    Vxx = 0.5 * (M + M.T)
                    if abs(kt) > max_k:
                        max_k = abs(kt)

                k_ff[t] = kt
                K_fb[t] = Kt

            if not ok:
                mu = min(1e6, mu * 10.0)
                continue
            if max_k < 5e-2:
                self.K = K_fb.copy()
                break

            accepted = False
            for alpha_ls in (1.0, 0.35, 0.1):
                X_new, U_new = self._rollout(x0, U, X_ref=X, k_ff=k_ff, K_fb=K_fb, alpha_ls=alpha_ls)
                J_new = self._cost(X_new, U_new)
                if J_new < J - 1e-9:
                    imp = J - J_new
                    X, U, J = X_new, U_new, J_new
                    self.K = K_fb.copy()
                    mu = max(1e-6, mu * 0.3)
                    accepted = True
                    break
            if not accepted:
                mu = min(1e6, mu * 10.0)
                if mu >= 1e4:
                    break
            elif imp < 1e-3:
                break

        self.X, self.U, self._warm = X, U, True
        u0 = float(U[0])
        self.a_eff += self.beta * (u0 - self.a_eff)
        return u0


def run_bench(params: FurutaParams, port: str | None, log_path: str | None, trials: int = 5, duration: float = 6.0) -> None:
    """Run headless swing-up + balance benchmark trials on the real robot."""
    from sysid import drive_to, wait_for_home

    dt = 0.012  # ~83 Hz lag-aware box-iLQR loop
    mpc = FurutaMPC(params, dt=dt)
    mcap_log = McapLog(log_path) if log_path else None

    try:
        with FurutaRobot(port=port) as robot:
            s, _ = wait_for_home(robot)
            print(f"Connected to {robot.port}, homed: limits=[{s.limit_min:+.3f}, {s.limit_max:+.3f}] rad (±{math.degrees(s.limit_max):.1f} deg)")
            if s.limit_max < 0.8:
                raise RuntimeError(f"Homing span too small ({s.limit_max:.3f} rad)")
            mpc.lim = 0.85 * min(params.limit_max, s.limit_max)

            caught_times = []
            for trial in range(1, trials + 1):
                drive_to(robot, 0.0, max_a=20.0)
                time.sleep(2.2)
                if trial == 1:
                    robot.zero_pendulum()
                mpc.reset()
                cmd_u, solve_ms = 0.0, 2.0
                t_caught, streak, errs, arms, us, solves = None, 0, [], [], [], []
                t_next = time.perf_counter()

                for k in range(int(duration / dt)):
                    s = robot.send()
                    t0 = time.perf_counter()
                    al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                    x = np.array([s.motor_pos, s.motor_vel, al_c, ald_c])
                    x_pred = sim_step(x, mpc.a_eff, params, min(0.008, (solve_ms + 0.4) * 1e-3), substeps=2)
                    cmd_u = mpc.act(x_pred)
                    ms = (time.perf_counter() - t0) * 1000.0
                    solve_ms = 0.8 * solve_ms + 0.2 * ms
                    s = robot.step(cmd_u)
                    if s.mode == Mode.FAULT:
                        print(f"  Trial {trial}: FAULT {s.fault_names}")
                        break

                    al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                    up_err = abs(math.degrees(float(wrap_pi(al_c - math.pi))))
                    errs.append(up_err); arms.append(math.degrees(s.motor_pos)); us.append(cmd_u); solves.append(ms)
                    if up_err < 10.0:
                        streak += 1
                        if streak >= 25 and t_caught is None:
                            t_caught = (k - 24) * dt
                    else:
                        streak = 0

                    if mcap_log is not None:
                        ts = time.time_ns()
                        mcap_log.write("/state", {
                            "motor_pos": s.motor_pos, "motor_vel": s.motor_vel,
                            "pend_pos": al_c, "pend_vel": ald_c,
                            "motor_deg": math.degrees(s.motor_pos), "pend_deg": math.degrees(al_c),
                            "accel": cmd_u,
                        }, ts)
                        mcap_log.write("/mpc", {"u": cmd_u, "solve_ms": ms, "upright_err_deg": up_err}, ts)

                    t_next += dt
                    rem = t_next - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)

                robot.disable()
                errs_a, us_a = np.array(errs), np.array(us)
                caught_times.append(t_caught)
                tc = f"{t_caught:4.2f}s" if t_caught is not None else " MISS"
                bal_du = float(np.std(np.diff(us_a[-125:]))) if len(us_a) > 125 else float("nan")
                print(
                    f"  Trial {trial}/{trials}: caught={tc} | time<5deg={np.sum(errs_a < 5) * dt:4.2f}s/{duration:.1f}s "
                    f"| end_err={np.mean(errs_a[-125:]):4.2f} deg | max|arm|={np.max(np.abs(arms)):4.1f} "
                    f"| bal_du={bal_du:4.1f} | solve med={np.median(solves):.2f}ms p95={np.percentile(solves, 95):.2f}ms"
                )
            ok = [t for t in caught_times if t is not None]
            print(f"Summary: {len(ok)}/{trials} caught, avg={np.mean(ok) if ok else -1:.2f}s, times={[round(t, 2) if t is not None else None for t in caught_times]}")
    finally:
        if mcap_log is not None:
            mcap_log.close()
            print(f"Saved Foxglove log to {log_path}")


def run_viz(params: FurutaParams, use_sim: bool, port: str | None, log_path: str | None) -> None:
    import pyray as rl

    BG = rl.Color(18, 20, 26, 255)
    TEXT, MUTED, ACCENT = rl.Color(230, 235, 245, 255), rl.Color(145, 155, 175, 255), rl.Color(86, 182, 245, 255)
    GREEN, YELLOW, RED = rl.Color(80, 215, 130, 255), rl.Color(245, 205, 75, 255), rl.Color(240, 85, 85, 255)

    dt = 0.012  # ~83 Hz lag-aware box-iLQR loop
    mpc = FurutaMPC(params, dt=dt)
    robot = None if use_sim else FurutaRobot(port=port)
    mcap_log = McapLog(log_path) if log_path else None
    sim_state = np.array([0.0, 0.0, 0.05, 0.0])

    title = "Furuta iLQR [SIM]" if use_sim else f"Furuta iLQR [ROBOT {robot.port}]"
    rl.set_trace_log_level(rl.LOG_WARNING)
    rl.init_window(920, 520, title)
    rl.set_target_fps(int(round(1.0 / dt)))

    mpc_enabled = use_sim  # auto-start in sim; require Enter on real robot for safety
    cmd_u, solve_ms = 0.0, 2.0
    fault_str, homed, mode_str = "NONE", use_sim, "iLQR"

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
                sim_state[3] += 4.0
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
                mode_str = "iLQR" if mpc_enabled else "IDLE"
            else:
                s = robot.send()
                homed = s.homed
                fault_str = ",".join(s.fault_names) or "NONE"
                mode_str = s.mode.name
                al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                x = np.array([s.motor_pos, s.motor_vel, al_c, ald_c])
                if mpc_enabled and s.homed and s.mode not in (Mode.HOMING, Mode.FAULT):
                    t0 = time.perf_counter()
                    mpc.lim = 0.85 * min(params.limit_max, s.limit_max)
                    x_pred = sim_step(x, mpc.a_eff, params, min(0.008, (solve_ms + 0.4) * 1e-3), substeps=2)
                    cmd_u = mpc.act(x_pred)
                    solve_ms = 0.8 * solve_ms + 0.2 * (time.perf_counter() - t0) * 1000.0
                    s = robot.step(cmd_u)
                    al_c, ald_c = correct_pend(s.pend_pos, s.pend_vel, params)
                    x = np.array([s.motor_pos, s.motor_vel, al_c, ald_c])
                    mode_str = "iLQR"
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
                rl.draw_text("[Enter] Toggle iLQR   [K] Kick pendulum   [R] Reset   [Q] Quit", 36, 424, 15, MUTED)
            else:
                rl.draw_text(f"HOMED={homed}   FAULTS: {fault_str}", 36, 420, 15, RED if fault_str != "NONE" else GREEN)
                rl.draw_text("[H] Home   [Z] Zero Pend   [Enter] Start/Stop iLQR   [Space] Disable   [Q] Quit", 36, 454, 15, MUTED)
            rl.end_drawing()
    finally:
        if mcap_log is not None:
            mcap_log.close()
            print(f"Saved Foxglove log to {log_path}")
        if robot is not None:
            robot.close()
        rl.close_window()


def main() -> None:
    p = argparse.ArgumentParser(description="Furuta pendulum pure single-mode NumPy 5-state lag-aware box-iLQR")
    p.add_argument("--sim", action="store_true", help="Run in offline simulator instead of real robot")
    p.add_argument("--bench", action="store_true", help="Run headless 5-trial live benchmark on the real robot")
    p.add_argument("--port", default=None)
    p.add_argument("--params", default="params.json")
    p.add_argument("--log", default="mpc.mcap", help="MCAP output path")
    p.add_argument("--no-log", action="store_true", help="Disable MCAP logging")
    args = p.parse_args()
    params = FurutaParams.load(args.params)
    log_path = None if args.no_log else args.log
    if args.bench:
        run_bench(params, port=args.port, log_path=log_path)
    else:
        run_viz(params, use_sim=args.sim, port=args.port, log_path=log_path)


if __name__ == "__main__":
    main()
