"""Shared vectorized NumPy physics model & Foxglove MCAP logger for the Furuta pendulum.

Used by:
  - sysid.py  (parameter fitting & MCAP logging)
  - mpc.py    (unified MPPI swing-up + balance & MCAP logging)
  - future RL (fast batched environment rollouts off the robot)

State:  x = [theta, theta_dot, alpha, alpha_dot]
          theta: arm angle (rad), 0 = center
          alpha: pendulum angle (rad), 0 = hanging down, +-pi = upright
Action: u = arm angular acceleration (rad/s^2)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class FurutaParams:
    # Identified pendulum dynamics:
    #   alpha_ddot = -omega0_sq * sin(a) + gamma * th_dot^2 * sin(a)*cos(a)
    #                - kappa * cos(a) * u - d_visc * a_dot
    omega0_sq: float = 157.0   # m*g*l / J  (rad/s^2)
    gamma: float = 1.05        # m*l^2 / J  (dimensionless)
    kappa: float = 0.64        # m*L*l / J  (signed arm-accel -> pend-accel coupling)
    d_visc: float = 1.23       # b / J      (1/s viscous bearing damping)

    # Hardware limits (calibrated in sysid.py; match firmware.c)
    max_accel: float = 210.0   # rad/s^2 safe no-slip acceleration
    max_vel: float = 28.0      # rad/s
    brake_accel: float = 160.0 # rad/s^2 firmware soft-endstop braking
    limit_min: float = -1.306  # rad soft limit
    limit_max: float = 1.306   # rad soft limit

    # Optional AS5600 magnet eccentricity correction (0 = centered magnet):
    #   al_true = al_meas + mag_cs * sin(al_meas) + mag_cc * (1 - cos(al_meas))
    mag_cs: float = 0.0
    mag_cc: float = 0.0

    def save(self, path: str | Path = "params.json") -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path = "params.json") -> FurutaParams:
        p = Path(path)
        return cls(**json.loads(p.read_text())) if p.exists() else cls()


def wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def correct_pend(al_meas: np.ndarray | float, ald_meas: np.ndarray | float, p: FurutaParams) -> tuple[Any, Any]:
    """Correct 1st-harmonic AS5600 angle/velocity distortion from slight magnet eccentricity."""
    if p.mag_cs == 0.0 and p.mag_cc == 0.0:
        return al_meas, ald_meas
    al = wrap_pi(al_meas + p.mag_cs * np.sin(al_meas) + p.mag_cc * (1.0 - np.cos(al_meas)))
    jac = 1.0 + p.mag_cs * np.cos(al_meas) + p.mag_cc * np.sin(al_meas)
    if isinstance(al_meas, np.ndarray):
        return al, ald_meas * jac
    return float(al), float(ald_meas * jac)


def _effective_accel(th: np.ndarray, thd: np.ndarray, u: np.ndarray, p: FurutaParams) -> np.ndarray:
    """Replicate firmware.c's accel clamp and active-braking soft endstops."""
    a = np.clip(u, -p.max_accel, p.max_accel)
    d_brake = (thd * thd) / (2.0 * p.brake_accel)
    a = np.where((thd > 0.0) & ((p.limit_max - th) <= d_brake), -p.brake_accel, a)
    a = np.where((thd < 0.0) & ((th - p.limit_min) <= d_brake), +p.brake_accel, a)
    a = np.where((th >= p.limit_max) & (a > 0.0), 0.0, a)
    a = np.where((th <= p.limit_min) & (a < 0.0), 0.0, a)
    a = np.where((thd >= p.max_vel) & (a > 0.0), 0.0, a)
    a = np.where((thd <= -p.max_vel) & (a < 0.0), 0.0, a)
    return a


def _pend_accel(thd: np.ndarray, al: np.ndarray, ald: np.ndarray, a_arm: np.ndarray, p: FurutaParams) -> np.ndarray:
    sa, ca = np.sin(al), np.cos(al)
    return -p.omega0_sq * sa + p.gamma * (thd * thd) * sa * ca - p.kappa * ca * a_arm - p.d_visc * ald


def step(state: np.ndarray, accel: np.ndarray | float, p: FurutaParams, dt: float, substeps: int = 4) -> np.ndarray:
    """Advance state [..., 4] by dt using RK2 (midpoint) substeps. Works for 1D or batched arrays."""
    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(accel, dtype=np.float64)
    th, thd, al, ald = x[..., 0].copy(), x[..., 1].copy(), x[..., 2].copy(), x[..., 3].copy()
    h = dt / substeps

    for _ in range(substeps):
        a1 = _effective_accel(th, thd, u, p)
        aldd1 = _pend_accel(thd, al, ald, a1, p)

        th_m = th + 0.5 * h * thd
        thd_m = np.clip(thd + 0.5 * h * a1, -p.max_vel, p.max_vel)
        al_m = al + 0.5 * h * ald
        ald_m = ald + 0.5 * h * aldd1

        a2 = _effective_accel(th_m, thd_m, u, p)
        aldd2 = _pend_accel(thd_m, al_m, ald_m, a2, p)

        th = th + h * thd_m
        thd = np.clip(thd + h * a2, -p.max_vel, p.max_vel)
        thd = np.where((th >= p.limit_max) & (thd > 0.0), 0.0, thd)
        thd = np.where((th <= p.limit_min) & (thd < 0.0), 0.0, thd)
        th = np.clip(th, p.limit_min - 0.05, p.limit_max + 0.05)

        al = wrap_pi(al + h * ald_m)
        ald = ald + h * aldd2

    return np.stack([th, thd, al, ald], axis=-1)


# -----------------------------------------------------------------------------
# Foxglove-compatible JSON-Schema MCAP Logger & Reader
# -----------------------------------------------------------------------------
def _infer_json_schema(name: str, msg: dict[str, Any]) -> bytes:
    def jtype(v: Any) -> str:
        if isinstance(v, bool): return "boolean"
        if isinstance(v, (int, float)): return "number"
        return "string"
    schema = {"title": name, "type": "object", "properties": {k: {"type": jtype(v)} for k, v in msg.items()}}
    return json.dumps(schema).encode()


class McapLog:
    """Minimal MCAP writer with auto-registered JSON Schemas (ready for Foxglove Studio)."""

    def __init__(self, path: str | Path) -> None:
        from mcap.writer import Writer

        self.path = Path(path)
        self._fp = self.path.open("wb")
        self._w = Writer(self._fp)
        self._w.start()
        self._channels: dict[str, int] = {}

    def write(self, topic: str, msg: dict[str, Any], time_ns: int) -> None:
        cid = self._channels.get(topic)
        if cid is None:
            name = topic.strip("/").replace("/", "_") or "msg"
            sid = self._w.register_schema(name=name, encoding="jsonschema", data=_infer_json_schema(name, msg))
            cid = self._w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
            self._channels[topic] = cid
        self._w.add_message(cid, log_time=time_ns, publish_time=time_ns, data=json.dumps(msg).encode())

    def close(self) -> None:
        if not self._fp.closed:
            self._w.finish()
            self._fp.close()

    def __enter__(self) -> McapLog: return self
    def __exit__(self, *_: object) -> None: self.close()


def read_mcap(path: str | Path, topic: str = "/state") -> list[tuple[int, dict[str, Any]]]:
    """Read all JSON messages on `topic` from an MCAP file as [(time_ns, dict), ...]."""
    from mcap.reader import make_reader

    with Path(path).open("rb") as fp:
        return [
            (msg.log_time, json.loads(msg.data))
            for _, ch, msg in make_reader(fp).iter_messages(topics=[topic])
        ]
