"""Learned discrete-token Transformer world model + pure cos(alpha) MPPI (PyTorch Metal/MPS).

Zero physics equations, zero system ID beyond find_max_accel.py, zero warmup phase:
starts from an untrained random Transformer and alternates live rollouts <-> next-token cross-entropy.

Usage:
  uv run find_max_accel.py                  # calibrate max no-slip accel -> limits.json
  uv run mpc.py --train --episodes 20       # alternate live rollouts & Transformer training -> world_model.pt
  uv run mpc.py --train --resume            # continue improving world_model.pt
  uv run mpc.py                             # run trained world_model.pt interactively in Raylib UI
  uv run mpc.py --batch 256                 # try different MPPI batch sizes
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from client import FurutaRobot, Mode, draw_panels
from find_max_accel import drive_to, load_limits, wait_for_home

N_BINS = 256
ARM_LIM = 1.45  # rad range mapped to [0, N_BINS - 1]


# -----------------------------------------------------------------------------
# Minimal Foxglove JSON-Schema MCAP Logger
# -----------------------------------------------------------------------------
class McapLog:
    def __init__(self, path: str | Path) -> None:
        from mcap.writer import Writer

        self._fp = Path(path).open("wb")
        self._w = Writer(self._fp)
        self._w.start()
        self._channels: dict[str, int] = {}

    def write(self, topic: str, msg: dict[str, Any], time_ns: int) -> None:
        cid = self._channels.get(topic)
        if cid is None:
            name = topic.strip("/").replace("/", "_") or "msg"
            props = {k: {"type": "boolean" if isinstance(v, bool) else "number" if isinstance(v, (int, float)) else "string"} for k, v in msg.items()}
            sid = self._w.register_schema(name=name, encoding="jsonschema", data=json.dumps({"title": name, "type": "object", "properties": props}).encode())
            cid = self._w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
            self._channels[topic] = cid
        self._w.add_message(cid, log_time=time_ns, publish_time=time_ns, data=json.dumps(msg).encode())

    def close(self) -> None:
        if not self._fp.closed:
            self._w.finish()
            self._fp.close()

    def __enter__(self) -> McapLog: return self
    def __exit__(self, *_: object) -> None: self.close()


# -----------------------------------------------------------------------------
# Modern Causal Transformer World Model (RoPE + RMSNorm + SwiGLU + adaLN)
# -----------------------------------------------------------------------------
def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)
    return q * cos + rot(q) * sin, k * cos + rot(k) * sin


class AdaLNBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.05) -> None:
        super().__init__()
        self.heads, self.hd = heads, d // heads
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.w12 = nn.Linear(d, 4 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        # Small random init so an untrained net responds to actions -> natural Episode-1 exploration
        nn.init.normal_(self.ada[-1].weight, std=0.05)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, self.hd).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, k, rcos, rsin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + g1 * self.drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, D)))
        h = self.norm2(x) * (1.0 + sc2) + sh2
        u, gate = self.w12(h).chunk(2, dim=-1)
        return x + g2 * self.drop(self.w3(F.silu(gate) * u))


class FurutaWorldModel(nn.Module):
    """Action-conditioned Transformer predicting next arm & pendulum discrete tokens via plain cross-entropy."""

    def __init__(self, ctx_len: int = 3, pred_len: int = 8, d: int = 64, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.K, self.P, self.T = ctx_len, pred_len, ctx_len + pred_len

        self.in_proj = nn.Linear(3, d)  # [arm / ARM_LIM, sin(pend), cos(pend)]
        self.future_q = nn.Parameter(torch.randn(1, pred_len, d) * 0.02)
        self.act_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([AdaLNBlock(d, heads) for _ in range(layers)])
        self.norm_out = nn.RMSNorm(d)
        self.head_arm = nn.Linear(d, N_BINS)
        self.head_pend = nn.Linear(d, N_BINS)

        hd = d // heads
        inv_freq = 1.0 / (1000.0 ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(self.T).float(), inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rcos", freqs.cos()[None, None, :, :])
        self.register_buffer("rsin", freqs.sin()[None, None, :, :])
        pend_ang = (torch.arange(N_BINS).float() + 0.5) / N_BINS * (2.0 * math.pi) - math.pi
        self.register_buffer("p_cos", pend_ang.cos())
        self.register_buffer("p_sin", pend_ang.sin())
        self.register_buffer("a_bins", torch.linspace(-ARM_LIM, ARM_LIM, N_BINS))

    def forward(self, arm_ctx: torch.Tensor, pend_ctx: torch.Tensor, act_all: torch.Tensor):
        B = act_all.shape[0]
        feats = torch.stack([arm_ctx / ARM_LIM, pend_ctx.sin(), pend_ctx.cos()], dim=-1)
        x = torch.cat([self.in_proj(feats), self.future_q.expand(B, -1, -1)], dim=1)
        c = self.act_mlp(act_all.unsqueeze(-1))
        rcos, rsin = self.rcos.to(x.dtype), self.rsin.to(x.dtype)
        for blk in self.blocks:
            x = blk(x, c, rcos, rsin)
        h = self.norm_out(x[:, self.K:])
        return self.head_arm(h), self.head_pend(h)

    def loss(self, arm_ctx: torch.Tensor, pend_ctx: torch.Tensor, act_all: torch.Tensor,
             arm_tgt: torch.Tensor, pend_tgt: torch.Tensor) -> torch.Tensor:
        la, lp = self(arm_ctx, pend_ctx, act_all)
        tok_a = (((arm_tgt.clamp(-ARM_LIM, ARM_LIM) + ARM_LIM) / (2.0 * ARM_LIM)) * (N_BINS - 1)).round().long().clamp(0, N_BINS - 1)
        tok_p = ((((pend_tgt + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)) * N_BINS).long() % N_BINS
        return F.cross_entropy(la.reshape(-1, N_BINS), tok_a.reshape(-1)) + F.cross_entropy(lp.reshape(-1, N_BINS), tok_p.reshape(-1))

    @torch.no_grad()
    def rollout_cos(self, arm_ctx: torch.Tensor, pend_ctx: torch.Tensor, u_ctx: torch.Tensor, U_cand: torch.Tensor) -> torch.Tensor:
        """Roll out H future steps and return expected cos(pendulum_angle) of shape (B, H)."""
        H, K, P = U_cand.shape[1], self.K, self.P
        a_c, p_c, u_c = arm_ctx, pend_ctx, u_ctx
        cos_all = []
        for ci in range(H // P):
            uc = U_cand[:, ci * P:(ci + 1) * P]
            la, lp = self(a_c, p_c, torch.cat([u_c, uc], dim=1))
            pp = F.softmax(lp.float(), dim=-1)
            exp_cos = pp @ self.p_cos
            cos_all.append(exp_cos)
            if ci + 1 < H // P:
                na = F.softmax(la.float(), dim=-1) @ self.a_bins
                np_ = torch.atan2(pp @ self.p_sin, exp_cos)
                a_c = torch.cat([a_c, na], dim=1)[:, -K:]
                p_c = torch.cat([p_c, np_], dim=1)[:, -K:]
                u_c = torch.cat([u_c, uc], dim=1)[:, -K:]
        return torch.cat(cos_all, dim=1)


# -----------------------------------------------------------------------------
# Simple Pure-cos(alpha) MPPI
# -----------------------------------------------------------------------------
class WorldModelMPPI:
    def __init__(self, model: FurutaWorldModel, max_accel: float, device: torch.device,
                 horizon: int = 24, batch_size: int = 192, sigma: float = 0.60, rho: float = 0.65) -> None:
        self.model, self.max_accel, self.dev = model, max_accel, device
        self.B, self.H, self.sigma = batch_size, horizon, sigma
        self.U = torch.zeros(horizon, device=device)
        idx = torch.arange(horizon, dtype=torch.float32)
        self.L_ar = torch.linalg.cholesky(rho ** torch.abs(idx[:, None] - idx[None, :])).T.to(device)

    def reset(self) -> None:
        self.U.zero_()

    @torch.no_grad()
    def act(self, arm_ctx: np.ndarray, pend_ctx: np.ndarray, u_ctx_norm: np.ndarray, u_now_norm: float) -> float:
        """Plan next action u_{t+1} while u_now_norm executes for the full dt (pipelined ZOH)."""
        self.U[:-1] = self.U[1:].clone()
        self.U[-1] = 0.0
        eps = (torch.randn(self.B, self.H, device=self.dev) * self.sigma) @ self.L_ar
        U_cand = (self.U[None, :] + eps).clamp(-1.0, 1.0)
        U_cand[0] = self.U
        U_cand[:, 0] = u_now_norm

        a_c = torch.as_tensor(arm_ctx, device=self.dev, dtype=torch.float32)[None, :].expand(self.B, -1)
        p_c = torch.as_tensor(pend_ctx, device=self.dev, dtype=torch.float32)[None, :].expand(self.B, -1)
        u_c = torch.as_tensor(u_ctx_norm, device=self.dev, dtype=torch.float32)[None, :].expand(self.B, -1)

        with torch.amp.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=(self.dev.type == "mps")):
            exp_cos = self.model.rollout_cos(a_c, p_c, u_c, U_cand)

        # Pure cos(alpha) cost: minimize E[1 + cos(pendulum_angle)]
        cost = (1.0 + exp_cos).sum(dim=1) + 3.0 * (1.0 + exp_cos[:, -1])
        c0 = cost - cost.min()
        lam = torch.clamp(0.10 * c0.median(), min=1e-5)
        w = F.softmax(-c0 / lam, dim=0)
        self.U = (w @ U_cand).clamp(-1.0, 1.0)
        return float(self.U[1].item()) * self.max_accel


def train_world_model(model: FurutaWorldModel, episodes: list[dict[str, np.ndarray]], max_accel: float,
                      device: torch.device, steps: int = 600, lr: float = 2.5e-3) -> tuple[float, float]:
    """Fine-tune the Transformer on all collected episodes with 35/65 recent/replay sampling."""
    K, P = model.K, model.P
    ac, pc, act, at, pt, ep_starts = [], [], [], [], [], []
    for ep in episodes:
        ep_starts.append(len(ac))
        a, p_, u = ep["arm"], ep["pend"], ep["u"] / max_accel
        up = np.concatenate([[0.0], u[:-1]])
        for t in range(K, len(a) - P):
            ac.append(a[t - K:t]); pc.append(p_[t - K:t])
            act.append(np.concatenate([up[t - K:t], u[t - 1:t - 1 + P]]))
            at.append(a[t:t + P]); pt.append(p_[t:t + P])

    ac_t = torch.tensor(np.array(ac), device=device, dtype=torch.float32)
    pc_t = torch.tensor(np.array(pc), device=device, dtype=torch.float32)
    act_t = torch.tensor(np.array(act), device=device, dtype=torch.float32)
    at_t = torch.tensor(np.array(at), device=device, dtype=torch.float32)
    pt_t = torch.tensor(np.array(pt), device=device, dtype=torch.float32)

    N, recent_start = len(ac_t), ep_starts[-1]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)

    model.train()
    t0 = time.perf_counter()
    last_loss = 0.0
    bs = min(128, N)
    for _ in range(steps):
        if len(episodes) > 1 and recent_start < N:
            n_rec = bs // 3
            idx = torch.cat([torch.randint(recent_start, N, (n_rec,), device=device),
                             torch.randint(0, N, (bs - n_rec,), device=device)])
        else:
            idx = torch.randint(0, N, (bs,), device=device)
        loss = model.loss(ac_t[idx], pc_t[idx], act_t[idx], at_t[idx], pt_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    if device.type == "mps":
        torch.mps.synchronize()
    return last_loss, time.perf_counter() - t0


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# -----------------------------------------------------------------------------
# Online Alternating Rollout <-> Training Loop on Real Robot
# -----------------------------------------------------------------------------
def run_online_train(limits: dict[str, float], port: str | None, ckpt_path: str, log_path: str | None,
                     episodes_n: int, duration: float, batch_size: int, train_steps: int, resume: bool) -> None:
    train_dev, infer_dev = get_device(), torch.device("cpu")
    dt, K, P, H = 0.020, 3, 8, 24  # 50 Hz, 3 chunks x 8 steps = 0.48 s lookahead
    max_accel = float(limits["max_accel"])

    model = FurutaWorldModel(ctx_len=K, pred_len=P, d=64, layers=2, heads=4).to(infer_dev)
    episodes: list[dict[str, np.ndarray]] = []
    if resume and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=infer_dev, weights_only=False)
        episodes = ckpt.get("episodes", [])
        try:
            model.load_state_dict(ckpt["model"])
            print(f"Resumed {ckpt_path} ({len(episodes)} prior episodes)")
        except RuntimeError:
            print(f"Architecture changed — refitting fresh model on {len(episodes)} saved episodes from {ckpt_path}...")
            model.to(train_dev)
            loss, tr_s = train_world_model(model, episodes, max_accel, train_dev, steps=max(1500, train_steps))
            model.to(infer_dev)
            torch.save({"model": model.state_dict(), "episodes": episodes, "limits": limits}, ckpt_path)
            print(f"  Refitted: CE={loss:.2f} ({tr_s:.1f}s)")

    ctrl = WorldModelMPPI(model, max_accel, infer_dev, horizon=H, batch_size=batch_size)
    model.eval()
    _ = ctrl.act(np.zeros(K, np.float32), np.zeros(K, np.float32), np.zeros(K, np.float32), 0.0)
    ctrl.reset()

    n_params = sum(x.numel() for x in model.parameters())
    print(f"Train={train_dev} Infer={infer_dev} | Transformer={n_params/1e3:.1f}k params | dt={dt*1000:.0f}ms | P={P}x{H//P}=H={H} | MPPI B={batch_size} | max_accel={max_accel:.1f}")
    mcap_log = McapLog(log_path) if log_path else None

    try:
        with FurutaRobot(port=port) as robot:
            s = robot.send()
            if not s.homed or s.limit_max < 0.8:
                s, _ = wait_for_home(robot)
            print(f"Connected to {robot.port}, homed: limits=[{s.limit_min:+.3f}, {s.limit_max:+.3f}] rad (±{math.degrees(s.limit_max):.1f} deg)")
            if s.limit_max < 0.8:
                raise RuntimeError(f"Homing span too small ({s.limit_max:.3f} rad)")

            for ep_i in range(1, episodes_n + 1):
                drive_to(robot, 0.0, max_a=20.0)
                time.sleep(2.0 if ep_i == 1 else 1.0)
                if ep_i == 1:
                    robot.zero_pendulum()

                n = int(duration / dt)
                arm_h = np.zeros(n, np.float32)
                pend_h = np.zeros(n, np.float32)
                u_h = np.zeros(n, np.float32)
                solves, up_errs = [], []

                ctrl.reset()
                model.eval()
                u_now = 0.0
                t_next = time.perf_counter()
                actual_n = 0

                for t in range(n):
                    s = robot.step(u_now)
                    if s.mode == Mode.FAULT:
                        print(f"  Ep {ep_i}: FAULT {s.fault_names}")
                        break
                    arm_h[t] = s.motor_pos
                    pend_h[t] = s.pend_pos
                    u_h[t] = u_now
                    actual_n = t + 1
                    up_err = abs(math.degrees(((s.pend_pos - math.pi + math.pi) % (2.0 * math.pi)) - math.pi))
                    up_errs.append(up_err)

                    idx = np.clip(np.arange(t - K + 1, t + 1), 0, t)
                    u_idx = np.clip(idx - 1, 0, max(0, t - 1))
                    u_ctx = np.where(idx == 0, 0.0, u_h[u_idx]) / max_accel

                    t0 = time.perf_counter()
                    u_next = ctrl.act(arm_h[idx], pend_h[idx], u_ctx, u_now / max_accel)
                    ms = (time.perf_counter() - t0) * 1000.0
                    solves.append(ms)

                    if mcap_log is not None:
                        ts = time.time_ns()
                        mcap_log.write("/state", {
                            "motor_pos": float(arm_h[t]), "pend_pos": float(pend_h[t]),
                            "motor_deg": math.degrees(arm_h[t]), "pend_deg": math.degrees(pend_h[t]),
                            "accel": u_now, "episode": len(episodes) + 1,
                        }, ts)
                        mcap_log.write("/mpc", {"u": u_now, "solve_ms": ms, "upright_err_deg": up_err}, ts)

                    u_now = u_next
                    t_next += dt
                    rem = t_next - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)

                robot.disable()
                if actual_n > K + P:
                    episodes.append({"arm": arm_h[:actual_n], "pend": pend_h[:actual_n], "u": u_h[:actual_n]})
                    model.to(train_dev)
                    loss, tr_s = train_world_model(model, episodes, max_accel, train_dev, steps=train_steps)
                    model.to(infer_dev)
                    torch.save({"model": model.state_dict(), "episodes": episodes, "limits": limits}, ckpt_path)
                else:
                    loss, tr_s = float("nan"), 0.0

                up_a = np.array(up_errs) if up_errs else np.array([180.0])
                peak = float(np.degrees(np.max(np.abs(pend_h[:actual_n])))) if actual_n else 0.0
                time_up = float(np.sum(up_a < 15.0) * dt)
                end_err = float(np.mean(up_a[-50:])) if len(up_a) >= 50 else float(np.mean(up_a))
                print(
                    f"Ep {len(episodes):2d} ({sum(len(e['arm']) for e in episodes)*dt:5.1f}s data): "
                    f"peak={peak:5.1f}° | time<15°={time_up:4.2f}s/{duration:.1f}s | end_err={end_err:5.1f}° | "
                    f"solve med={np.median(solves):4.1f}ms p95={np.percentile(solves, 95):4.1f}ms | "
                    f"CE={loss:.2f} ({tr_s:.1f}s)"
                )
    finally:
        if mcap_log is not None:
            mcap_log.close()
            print(f"Saved Foxglove log to {log_path}")


# -----------------------------------------------------------------------------
# Interactive Raylib Visualizer (runs trained world_model.pt live on robot)
# -----------------------------------------------------------------------------
def run_viz(limits: dict[str, float], port: str | None, ckpt_path: str, log_path: str | None, batch_size: int) -> None:
    import pyray as rl

    BG = rl.Color(18, 20, 26, 255)
    TEXT, MUTED, ACCENT = rl.Color(230, 235, 245, 255), rl.Color(145, 155, 175, 255), rl.Color(86, 182, 245, 255)
    GREEN, YELLOW, RED = rl.Color(80, 215, 130, 255), rl.Color(245, 205, 75, 255), rl.Color(240, 85, 85, 255)

    train_dev, infer_dev = get_device(), torch.device("cpu")
    dt, K, P, H = 0.020, 3, 8, 24
    max_accel = float(limits["max_accel"])
    model = FurutaWorldModel(ctx_len=K, pred_len=P, d=64, layers=2, heads=4).to(infer_dev)
    episodes: list[dict[str, np.ndarray]] = []
    if Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=infer_dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        episodes = ckpt.get("episodes", [])
        print(f"Loaded {ckpt_path} ({len(episodes)} episodes)")
    model.eval()

    ctrl = WorldModelMPPI(model, max_accel, infer_dev, horizon=H, batch_size=batch_size)
    _ = ctrl.act(np.zeros(K, np.float32), np.zeros(K, np.float32), np.zeros(K, np.float32), 0.0)
    ctrl.reset()

    robot = FurutaRobot(port=port)
    mcap_log = McapLog(log_path) if log_path else None

    rl.set_trace_log_level(rl.LOG_WARNING)
    rl.init_window(920, 520, f"Furuta Transformer-MPPI [{robot.port}]")
    rl.set_target_fps(int(round(1.0 / dt)))

    mpc_enabled, cmd_u, solve_ms = False, 0.0, 14.0
    a_buf = np.zeros(K, np.float32)
    p_buf = np.zeros(K, np.float32)
    u_buf = np.zeros(K, np.float32)
    cur_a, cur_p, cur_u = [], [], []
    s = robot.send()

    try:
        while not rl.window_should_close() and not rl.is_key_pressed(rl.KEY_Q):
            if rl.is_key_pressed(rl.KEY_ENTER):
                mpc_enabled = not mpc_enabled
                ctrl.reset()
                if not mpc_enabled:
                    robot.disable()
                    if len(cur_a) > K + P:
                        episodes.append({"arm": np.array(cur_a, np.float32), "pend": np.array(cur_p, np.float32), "u": np.array(cur_u, np.float32)})
                    cur_a, cur_p, cur_u = [], [], []
            if rl.is_key_pressed(rl.KEY_SPACE):
                mpc_enabled = False
                ctrl.reset()
                robot.disable()
            if rl.is_key_pressed(rl.KEY_H):
                mpc_enabled = False
                robot.home()
            if rl.is_key_pressed(rl.KEY_Z):
                robot.zero_pendulum()
            if rl.is_key_pressed(rl.KEY_T) and episodes:
                mpc_enabled = False
                robot.disable()
                model.to(train_dev)
                loss, tr_s = train_world_model(model, episodes, max_accel, train_dev, steps=600)
                model.to(infer_dev)
                torch.save({"model": model.state_dict(), "episodes": episodes, "limits": limits}, ckpt_path)
                print(f"Fine-tuned on {len(episodes)} episodes: CE={loss:.2f} ({tr_s:.1f}s)")

            if mpc_enabled and s.homed and s.mode not in (Mode.HOMING, Mode.FAULT):
                s = robot.step(cmd_u)
                a_buf[:-1], p_buf[:-1] = a_buf[1:], p_buf[1:]
                a_buf[-1], p_buf[-1] = s.motor_pos, s.pend_pos
                cur_a.append(a_buf[-1]); cur_p.append(p_buf[-1]); cur_u.append(cmd_u)
                t0 = time.perf_counter()
                u_next = ctrl.act(a_buf, p_buf, u_buf / max_accel, cmd_u / max_accel)
                solve_ms = 0.8 * solve_ms + 0.2 * (time.perf_counter() - t0) * 1000.0
                u_buf[:-1] = u_buf[1:]; u_buf[-1] = cmd_u
                cmd_u = u_next
                mode_str = "WM-MPPI"
                if s.mode == Mode.FAULT:
                    mpc_enabled = False
            else:
                s = robot.send()
                mode_str = s.mode.name
                a_buf[:-1], p_buf[:-1] = a_buf[1:], p_buf[1:]
                a_buf[-1], p_buf[-1] = s.motor_pos, s.pend_pos
                cmd_u = 0.0
                u_buf[:] = 0.0
                if mpc_enabled and not s.homed:
                    mpc_enabled = False
            homed = s.homed
            fault_str = ",".join(s.fault_names) or "NONE"

            up_err_deg = abs(math.degrees(((s.pend_pos - math.pi + math.pi) % (2.0 * math.pi)) - math.pi))
            if mcap_log is not None:
                ts = time.time_ns()
                mcap_log.write("/state", {
                    "motor_pos": s.motor_pos, "pend_pos": s.pend_pos,
                    "motor_deg": math.degrees(s.motor_pos), "pend_deg": math.degrees(s.pend_pos),
                    "accel": cmd_u,
                }, ts)
                mcap_log.write("/mpc", {"u": cmd_u, "solve_ms": solve_ms, "upright_err_deg": up_err_deg}, ts)

            balanced = mpc_enabled and up_err_deg < 12.0
            rl.begin_drawing()
            draw_panels(
                s.motor_pos, s.motor_vel, s.pend_pos, s.pend_vel,
                (s.limit_min, s.limit_max) if s.homed else (limits["limit_min"], limits["limit_max"]),
                pend_color=GREEN if balanced else None,
                hud_height=140,
            )
            badge_col = GREEN if balanced else (YELLOW if mpc_enabled else ACCENT)
            rl.draw_rectangle_rounded(rl.Rectangle(36, 376, 130, 28), 0.25, 6, badge_col)
            rl.draw_text(mode_str, 48, 382, 16, BG)
            rl.draw_text(
                f"u={cmd_u:+6.1f}/{max_accel:.0f}   B={batch_size}   solve={solve_ms:4.1f} ms   up_err={up_err_deg:5.1f} deg",
                180, 382, 16, TEXT,
            )
            rl.draw_text(f"HOMED={homed}   EPS={len(episodes)}   FAULTS: {fault_str}", 36, 420, 15, RED if fault_str != "NONE" else GREEN)
            rl.draw_text("[H] Home  [Z] Zero  [Enter] Start/Stop  [T] Train  [Space] Disable  [Q] Quit", 36, 454, 15, MUTED)
            rl.end_drawing()
    finally:
        if mcap_log is not None:
            mcap_log.close()
        robot.close()
        rl.close_window()


def main() -> None:
    p = argparse.ArgumentParser(description="Discrete-token Transformer World Model + pure cos(alpha) MPPI")
    p.add_argument("--train", action="store_true", help="Run alternating live rollouts & Transformer training")
    p.add_argument("--resume", action="store_true", help="Resume from existing checkpoint during --train")
    p.add_argument("--episodes", type=int, default=20, help="Number of alternating episodes for --train")
    p.add_argument("--duration", type=float, default=8.0, help="Seconds per rollout episode")
    p.add_argument("--steps", type=int, default=600, help="Gradient steps per episode")
    p.add_argument("--batch", type=int, default=192, help="MPPI batch size (e.g. 64, 128, 192, 256)")
    p.add_argument("--ckpt", default="world_model.pt", help="World model checkpoint path")
    p.add_argument("--limits", default="limits.json", help="Calibration file from find_max_accel.py")
    p.add_argument("--port", default=None)
    p.add_argument("--log", default="world_model.mcap", help="MCAP output path")
    p.add_argument("--no-log", action="store_true", help="Disable MCAP logging")
    args = p.parse_args()

    limits = load_limits(args.limits)
    log_path = None if args.no_log else args.log
    if args.train:
        run_online_train(limits, args.port, args.ckpt, log_path, args.episodes, args.duration, args.batch, args.steps, args.resume)
    else:
        run_viz(limits, args.port, args.ckpt, log_path, args.batch)


if __name__ == "__main__":
    main()
