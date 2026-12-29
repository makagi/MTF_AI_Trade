#!/usr/bin/env python3
"""CS-39 (Issue #270): MTF Scale-by-Scale Parent-Relative Cascade,
AFS/Stoch_d Exhaustion & Horizontal BB Slam-Rebound Audit.

Final Holdout >= 2026-04-01 00:00Z STRICTLY SEALED.
Pure BTCUSD OHLC only (no derivatives / cross-asset data).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import HOLDOUT_START, WF_DEV_BLOCKS
from src.mtf_bb_field import invert_ohlc_log_dual
from src.scale_relative import compute_scale_ladder_state
from src.zlema_sr_field import (
    ZLEMA_ULTRA_LADDER,
    compute_rw_price_deterministic_ladder,
    compute_zlema_log,
    compute_zlema_pair_ladder,
    compute_zlema_sr_ladder,
)

plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 145,
    "font.size": 7.8,
})


def _install_exp_import_memo() -> None:
    orig = importlib.util.spec_from_file_location
    cache: dict[str, dict[str, Any]] = {}

    class _MemoLoader:
        def __init__(self, loader: Any, canon: str) -> None:
            self._loader = loader
            self._canon = canon

        def create_module(self, spec: Any) -> Any:
            return self._loader.create_module(spec) if hasattr(self._loader, "create_module") else None

        def exec_module(self, module: Any) -> None:
            if self._canon in cache:
                module.__dict__.update(cache[self._canon])
                return
            self._loader.exec_module(module)
            cache[self._canon] = dict(module.__dict__)

    def _wrapped(name: str, location: Any = None, *args: Any, **kwargs: Any):
        spec = orig(name, location, *args, **kwargs)
        if spec is not None and spec.loader is not None and location is not None:
            ls = str(location)
            if "03_KNOWLEDGE" in ls and ls.endswith(".py"):
                spec.loader = _MemoLoader(spec.loader, str(Path(ls).resolve()).lower())
        return spec

    importlib.util.spec_from_file_location = _wrapped  # type: ignore[assignment]


_install_exp_import_memo()


def _load_mod(name: str, rel_path: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp171 = _load_mod("exp171_cs39", "03_KNOWLEDGE/experiments/171-cs02-mtf-bb-field-and-gate1to5-cores/run.py")
exp196 = _load_mod("exp196_cs39", "03_KNOWLEDGE/experiments/196-cs12-info-usage-vs-missing-info/run.py")
exp236 = _load_mod("exp236_cs39", "03_KNOWLEDGE/experiments/236-cs28-sitpyr-fast-s3-surgical-audit/run.py")
exp244 = _load_mod("exp244_cs39", "03_KNOWLEDGE/experiments/244-cs32-2branch-iterative-zlema-and-ignition-audit/run.py")
exp246 = _load_mod("exp246_cs39", "03_KNOWLEDGE/experiments/246-cs33-rw-price-filter-constrained-i2-cone-and-2d-bp-barrier/run.py")
exp248 = _load_mod("exp248_cs39", "03_KNOWLEDGE/experiments/248-cs34-in-trade-dynamic-exit-s2d-i2-cone/run.py")
exp250 = _load_mod("exp250_cs39", "03_KNOWLEDGE/experiments/250-cs35-vol-regime-role-switch-and-roundtrip-guard/run.py")
exp_er = _load_mod("exp_er_cs39", "mql5/scripts/export_cs35_entry_review_csv.py")

FEE_40 = float(exp196.FEE_40)
FEE_60 = float(exp196.FEE_60)

H4_ZLEMA_LADDER: tuple[int, ...] = (
    21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
)
H4_BB_LADDER: tuple[int, ...] = (
    21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181
)
HBB_SCALES: tuple[int, ...] = (55, 89, 144, 233, 377, 610, 987, 1597, 2584)
OSC_SCALES: tuple[int, ...] = (55, 89, 144, 233, 377, 610, 987, 1597)
FRONT_START_IDX = 2  # S = 55
PROP_PAIRS: tuple[tuple[int, int], ...] = (
    (55, 89), (89, 144), (144, 233), (233, 377), (377, 610),
    (610, 987), (987, 1597), (1597, 2584), (2584, 4181), (4181, 6765),
)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    return obj


def _shift_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if lag <= 0:
        return arr.astype(float, copy=True)
    if lag < len(arr):
        out[lag:] = arr[:-lag]
    return out


def _sub_sleeve(reason: str) -> str:
    rs = str(reason or "")
    if rs.startswith("R3:"):
        return "4H_R3"
    if rs.startswith("C1:") or "C1" in rs:
        return "1D_C1"
    if rs.startswith("S1:") or "S1" in rs:
        return "1D_S1"
    return "1D_Other"


def resample_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    return (
        df_1h.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def compute_h4_mtf_cascade_osc_hbb_state(df_4h: pd.DataFrame) -> dict[str, Any]:
    """Strictly causal, exact log-dual-symmetric H4 MTF cascade + AFS/stoch_d + BB field."""
    lc = np.log(np.maximum(df_4h["close"].to_numpy(dtype=float), 1e-12))
    lh = np.log(np.maximum(df_4h["high"].to_numpy(dtype=float), 1e-12))
    ll = np.log(np.maximum(df_4h["low"].to_numpy(dtype=float), 1e-12))
    n = len(lc)

    # Log True Range and ATR21 on H4
    tr = np.empty(n, dtype=float)
    tr[0] = max(0.0, float(lh[0] - ll[0]))
    if n > 1:
        pc = lc[:-1]
        tr[1:] = np.maximum(lh[1:] - ll[1:], np.maximum(np.abs(lh[1:] - pc), np.abs(ll[1:] - pc)))
    atr21 = pd.Series(tr).rolling(21, min_periods=21).mean().to_numpy(dtype=float)
    atr_safe = np.where(np.isfinite(atr21) & (atr21 > 1e-8), atr21, np.nan)

    # 1. Full 15-scale ZLEMA ladder (21..17711)
    z_map: dict[int, np.ndarray] = {}
    z_vel: dict[int, np.ndarray] = {}
    z_acc: dict[int, np.ndarray] = {}
    for S in H4_ZLEMA_LADDER:
        z_arr = compute_zlema_log(lc, S, enforce_full_warmup=False)
        z_map[S] = z_arr
        d_k = max(2, int(round(S / 20.0)))
        vel = np.full(n, np.nan, dtype=float)
        acc = np.full(n, np.nan, dtype=float)
        if n > d_k:
            vel[d_k:] = (z_arr[d_k:] - z_arr[:-d_k]) / (math.sqrt(float(d_k)) * atr_safe[d_k:])
        if n > 2 * d_k:
            acc[2 * d_k:] = (vel[2 * d_k:] - vel[d_k:-d_k]) / math.sqrt(float(d_k))
        z_vel[S] = vel
        z_acc[S] = acc

    # 2. Adjacent-pair parent-relative motion & triple symmetric oscillation
    rel_pos: dict[int, np.ndarray] = {}
    rel_vel: dict[int, np.ndarray] = {}
    sym_osc: dict[int, np.ndarray] = {}
    is_turn_dn: dict[int, np.ndarray] = {}
    is_turn_up: dict[int, np.ndarray] = {}

    for k in range(len(H4_ZLEMA_LADDER) - 1):
        sk = H4_ZLEMA_LADDER[k]
        sp = H4_ZLEMA_LADDER[k + 1]
        gap = z_map[sk] - z_map[sp]
        win_rms = min(max(120, 4 * sk), 4000)
        mp_rms = min(win_rms, max(20, sk))
        rms = np.sqrt(pd.Series(gap * gap).rolling(win_rms, min_periods=mp_rms).mean().to_numpy(dtype=float))
        amp = np.where(np.isfinite(atr_safe), np.maximum(np.where(np.isfinite(rms), rms, 0.0), 0.5 * atr_safe), np.nan)
        rp = np.where(np.isfinite(gap) & np.isfinite(amp), np.clip(gap / amp, -3.0, 3.0), np.nan)
        rel_pos[sk] = rp

        d_k = max(2, int(round(sk / 20.0)))
        rv = np.full(n, np.nan, dtype=float)
        if n > d_k:
            rv[d_k:] = (gap[d_k:] - gap[:-d_k]) / (math.sqrt(float(d_k)) * atr_safe[d_k:])
        rel_vel[sk] = rv

        if k + 2 < len(H4_ZLEMA_LADDER):
            spp = H4_ZLEMA_LADDER[k + 2]
            gp2 = np.abs(z_map[sp] - z_map[spp])
            amp2 = np.where(np.isfinite(gp2) & np.isfinite(atr_safe), np.maximum(gp2, 0.5 * atr_safe), np.nan)
            sym_osc[sk] = np.where(np.isfinite(gap) & np.isfinite(amp2), np.clip(gap / amp2, -3.0, 3.0), np.nan)

        v = z_vel[sk]
        a = z_acc[sk]
        dn = ((v < 0.0) | ((v > 0.0) & (a < -0.05) & (rp >= 0.85))) & np.isfinite(v)
        up = ((v > 0.0) | ((v < 0.0) & (a > 0.05) & (rp <= -0.85))) & np.isfinite(v)
        is_turn_dn[sk] = dn
        is_turn_up[sk] = up

    # Last scale (17711) turnover flag uses velocity sign only (no parent)
    s_last = H4_ZLEMA_LADDER[-1]
    is_turn_dn[s_last] = np.isfinite(z_vel[s_last]) & (z_vel[s_last] < 0.0)
    is_turn_up[s_last] = np.isfinite(z_vel[s_last]) & (z_vel[s_last] > 0.0)

    # 3. Bottom-up contiguous turnover front starting from S=55 (idx=2)
    n_lad = len(H4_ZLEMA_LADDER)
    bear_front_idx = np.full(n, -1, dtype=int)
    bull_front_idx = np.full(n, -1, dtype=int)
    bear_front_scale = np.zeros(n, dtype=int)
    bull_front_scale = np.zeros(n, dtype=int)

    dn_mat = np.column_stack([is_turn_dn[S] for S in H4_ZLEMA_LADDER])
    up_mat = np.column_stack([is_turn_up[S] for S in H4_ZLEMA_LADDER])
    scales_arr = np.asarray(H4_ZLEMA_LADDER, dtype=int)

    alive_dn = np.ones(n, dtype=bool)
    alive_up = np.ones(n, dtype=bool)
    for k in range(FRONT_START_IDX, n_lad):
        alive_dn &= dn_mat[:, k]
        alive_up &= up_mat[:, k]
        bear_front_idx[alive_dn] = k
        bear_front_scale[alive_dn] = int(scales_arr[k])
        bull_front_idx[alive_up] = k
        bull_front_scale[alive_up] = int(scales_arr[k])

    net_front = bull_front_idx - bear_front_idx

    # 4. Canonical H4 BB / AFS / Stoch_d ladder (21..4181 ONLY — AFS needs 2*S-1 bars)
    bb_lad = compute_scale_ladder_state(df_4h, ladder=H4_BB_LADDER, sigma_mode="covariant")
    bb_ext: dict[int, dict[str, np.ndarray]] = {}
    for S in H4_BB_LADDER:
        sd = bb_lad["scales"][S]
        mid = sd["mid"]
        std = sd["std"]
        d_bb = max(1, int(round(S / 5.0)))
        denom_bb = 2.0 * std + 1e-8
        pos_hi = np.where(np.isfinite(mid) & np.isfinite(std), (lh - mid) / denom_bb, np.nan)
        pos_lo = np.where(np.isfinite(mid) & np.isfinite(std), (ll - mid) / denom_bb, np.nan)
        st_d = sd["stoch_d"]
        st_s1 = _shift_causal(st_d, d_bb)
        st_s2 = _shift_causal(st_d, 2 * d_bb)
        bb_ext[S] = {
            "mid": mid,
            "std": std,
            "pos": sd["pos"],
            "pos_hi": pos_hi,
            "pos_lo": pos_lo,
            "slope_mid": sd["slope_mid"],
            "sq_pct": sd["sq_pct"],
            "afs": sd["afs"],
            "afs_slope": sd["afs_slope"],
            "afs_curv": sd["afs_curv"],
            "stoch_d": st_d,
            "stoch_slope": np.where(np.isfinite(st_d) & np.isfinite(st_s1), st_d - st_s1, np.nan),
            "stoch_curv": np.where(np.isfinite(st_d) & np.isfinite(st_s1) & np.isfinite(st_s2), st_d - 2.0 * st_s1 + st_s2, np.nan),
        }

    # Impact velocity per HBB scale
    imp_vel: dict[int, np.ndarray] = {}
    for S in HBB_SCALES:
        d_imp = max(3, min(18, int(round(S / 10.0))))
        iv = np.full(n, np.nan, dtype=float)
        if n > d_imp:
            iv[d_imp:] = (lc[d_imp:] - lc[:-d_imp]) / (math.sqrt(float(d_imp)) * atr_safe[d_imp:])
        imp_vel[S] = iv

    # Multi-scale oscillator exhaustion score (STRICTLY ODD: +1 overbought, -1 oversold)
    osc_stack = np.column_stack([bb_ext[S]["stoch_d"] + bb_ext[S]["afs"] for S in OSC_SCALES])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        osc_mean_raw = np.nanmean(osc_stack, axis=1)

    ts_open = exp171.to_unix_sec(pd.DatetimeIndex(df_4h.index))
    return {
        "index": pd.DatetimeIndex(df_4h.index),
        "ts_open": ts_open,
        "ts_close": ts_open + 4 * 3600,
        "lc": lc,
        "lh": lh,
        "ll": ll,
        "atr21": atr21,
        "z": z_map,
        "z_vel": z_vel,
        "z_acc": z_acc,
        "rel_pos": rel_pos,
        "rel_vel": rel_vel,
        "sym_osc": sym_osc,
        "is_turn_dn": is_turn_dn,
        "is_turn_up": is_turn_up,
        "bear_front_idx": bear_front_idx,
        "bull_front_idx": bull_front_idx,
        "bear_front_scale": bear_front_scale,
        "bull_front_scale": bull_front_scale,
        "net_front": net_front,
        "bb": bb_ext,
        "imp_vel": imp_vel,
        "osc_mean_raw": osc_mean_raw,
    }


def detect_hbb_slam(
    state: dict[str, Any],
    *,
    flat_thr: float = 0.25,
    vel_thr: float = 1.25,
) -> dict[str, np.ndarray]:
    """Strictly causal, exact log-dual-symmetric Horizontal BB Slam detector."""
    n = len(state["lc"])
    bull_any = np.zeros(n, dtype=bool)
    bear_any = np.zeros(n, dtype=bool)
    bull_osc = np.zeros(n, dtype=bool)
    bear_osc = np.zeros(n, dtype=bool)
    bull_par = np.zeros(n, dtype=bool)
    bear_par = np.zeros(n, dtype=bool)
    bull_max_s = np.zeros(n, dtype=int)
    bear_max_s = np.zeros(n, dtype=int)

    for S in HBB_SCALES:
        bx = state["bb"][S]
        iv = state["imp_vel"][S]
        sm = bx["slope_mid"]
        plo = bx["pos_lo"]
        phi = bx["pos_hi"]
        horiz = np.isfinite(sm) & (np.abs(sm) <= flat_thr)
        b_s = horiz & np.isfinite(plo) & np.isfinite(iv) & (plo <= -0.95) & (iv <= -vel_thr)
        r_s = horiz & np.isfinite(phi) & np.isfinite(iv) & (phi >= 0.95) & (iv >= vel_thr)

        st_d, st_sl = bx["stoch_d"], bx["stoch_slope"]
        afs, afs_cv = bx["afs"], bx["afs_curv"]
        o_bot = np.isfinite(st_d) & (st_d <= -0.30) & (
            (np.isfinite(st_sl) & (st_sl > 0.0)) | (np.isfinite(afs_cv) & (afs_cv > 0.0)) | (np.isfinite(afs) & (afs <= -0.25))
        )
        o_top = np.isfinite(st_d) & (st_d >= 0.30) & (
            (np.isfinite(st_sl) & (st_sl < 0.0)) | (np.isfinite(afs_cv) & (afs_cv < 0.0)) | (np.isfinite(afs) & (afs >= 0.25))
        )
        kz = H4_ZLEMA_LADDER.index(S)
        s_par = H4_ZLEMA_LADDER[kz + 2]
        zv_par = state["z_vel"][s_par]
        p_up = np.isfinite(zv_par) & (zv_par > 0.0)
        p_dn = np.isfinite(zv_par) & (zv_par < 0.0)

        bull_any |= b_s
        bear_any |= r_s
        bull_osc |= (b_s & o_bot)
        bear_osc |= (r_s & o_top)
        bull_par |= (b_s & o_bot & p_up)
        bear_par |= (r_s & o_top & p_dn)
        bull_max_s[b_s] = S
        bear_max_s[r_s] = S

    # Strict odd symmetry: simultaneous bull & bear -> 0
    hbb_dir = np.where(bull_any & ~bear_any, 1, np.where(bear_any & ~bull_any, -1, 0)).astype(np.int8)
    hbb_scale = np.where(hbb_dir == 1, bull_max_s, np.where(hbb_dir == -1, bear_max_s, 0)).astype(int)
    hbb_osc = np.where(hbb_dir == 1, bull_osc, np.where(hbb_dir == -1, bear_osc, False)).astype(bool)
    hbb_parent = np.where(hbb_dir == 1, bull_par, np.where(hbb_dir == -1, bear_par, False)).astype(bool)

    return {
        "hbb_slam_dir": hbb_dir,
        "hbb_slam_scale": hbb_scale,
        "hbb_slam_osc": hbb_osc,
        "hbb_slam_parent": hbb_parent,
        "bull_any": bull_any,
        "bear_any": bear_any,
        "bull_osc": bull_osc,
        "bear_osc": bear_osc,
        "bull_par": bull_par,
        "bear_par": bear_par,
    }


def snapshot_scale_ladder(state: dict[str, Any], hbb: dict[str, np.ndarray], hi: int) -> dict[str, Any]:
    rows = []
    for k, S in enumerate(H4_ZLEMA_LADDER):
        bx = state["bb"].get(S)
        rows.append({
            "S": S,
            "z_px": round(math.exp(float(state["z"][S][hi])), 1) if np.isfinite(state["z"][S][hi]) else None,
            "z_vel": round(float(state["z_vel"][S][hi]), 3) if np.isfinite(state["z_vel"][S][hi]) else None,
            "z_acc": round(float(state["z_acc"][S][hi]), 3) if np.isfinite(state["z_acc"][S][hi]) else None,
            "rel_pos": round(float(state["rel_pos"][S][hi]), 3) if (S in state["rel_pos"] and np.isfinite(state["rel_pos"][S][hi])) else None,
            "sym_osc": round(float(state["sym_osc"][S][hi]), 3) if (S in state["sym_osc"] and np.isfinite(state["sym_osc"][S][hi])) else None,
            "turn_dn": bool(state["is_turn_dn"][S][hi]),
            "turn_up": bool(state["is_turn_up"][S][hi]),
            "bb_slope": round(float(bx["slope_mid"][hi]), 3) if (bx and np.isfinite(bx["slope_mid"][hi])) else None,
            "bb_pos": round(float(bx["pos"][hi]), 3) if (bx and np.isfinite(bx["pos"][hi])) else None,
            "bb_pos_lo": round(float(bx["pos_lo"][hi]), 3) if (bx and np.isfinite(bx["pos_lo"][hi])) else None,
            "bb_pos_hi": round(float(bx["pos_hi"][hi]), 3) if (bx and np.isfinite(bx["pos_hi"][hi])) else None,
            "afs": round(float(bx["afs"][hi]), 3) if (bx and np.isfinite(bx["afs"][hi])) else None,
            "afs_curv": round(float(bx["afs_curv"][hi]), 3) if (bx and np.isfinite(bx["afs_curv"][hi])) else None,
            "stoch_d": round(float(bx["stoch_d"][hi]), 3) if (bx and np.isfinite(bx["stoch_d"][hi])) else None,
            "stoch_slope": round(float(bx["stoch_slope"][hi]), 3) if (bx and np.isfinite(bx["stoch_slope"][hi])) else None,
        })
    return {
        "utc": str(state["index"][hi]),
        "close": round(math.exp(float(state["lc"][hi])), 1),
        "bear_front_scale": int(state["bear_front_scale"][hi]),
        "bull_front_scale": int(state["bull_front_scale"][hi]),
        "osc_mean_raw": round(float(state["osc_mean_raw"][hi]), 3) if np.isfinite(state["osc_mean_raw"][hi]) else None,
        "hbb_slam_dir": int(hbb["hbb_slam_dir"][hi]),
        "hbb_slam_scale": int(hbb["hbb_slam_scale"][hi]),
        "hbb_slam_osc": bool(hbb["hbb_slam_osc"][hi]),
        "hbb_slam_parent": bool(hbb["hbb_slam_parent"][hi]),
        "scales": rows,
    }


def _block_ids_4h(ts_idx: pd.DatetimeIndex) -> np.ndarray:
    out = np.full(len(ts_idx), 6, dtype=np.int8)
    for bi, (_, bs, be) in enumerate(WF_DEV_BLOCKS, start=1):
        m = (ts_idx >= pd.Timestamp(bs, tz="UTC")) & (ts_idx <= pd.Timestamp(be, tz="UTC") + pd.Timedelta(hours=23, minutes=59))
        out[m] = bi
    return out


def replay_1m_cs39_partial_lock(
    trade: dict[str, Any],
    parent_id: int,
    snaps: list[dict[str, Any]],
    ts_1m_sec: np.ndarray,
    o_1m: np.ndarray,
    *,
    mode: str,  # "cascade" | "hbb" | "both"
    front_scale_thr: int = 377,
    unr_gate: float = 1.5,
    lock_frac: float = 0.50,
    hbb_dir_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Strictly causal, exact log-dual-symmetric partial profit lock."""
    w_tot = float(trade["weight"])
    if w_tot <= 0.0 or not snaps or lock_frac <= 0.0 or lock_frac >= 1.0:
        return [{**trade, "parent_id": parent_id, "exit_tag": trade.get("exit_tag", "orig")}]

    ent_sec = int(trade["entry_sec"])
    ex_sec = int(trade["exit_sec"])
    d_val = 1 if trade["side"] == "long" else -1
    p_ent = float(trade["p_ent"])
    lpe = math.log(max(p_ent, 1e-12))

    trig_sec = -1
    trig_px = 0.0
    trig_tag = ""
    for sn in snaps:
        hc = int(sn["h_close_sec"])
        if hc <= ent_sec or hc >= ex_sec:
            continue
        sv = float(sn["sigma_k"])
        if not (np.isfinite(sv) and sv > 1e-8):
            continue
        unr_sig = float(d_val) * (float(sn["lc_h"]) - lpe) / sv
        if unr_sig < unr_gate:
            continue
        hit_casc = (int(sn["opp_front_scale"]) >= front_scale_thr)
        if hbb_dir_arr is not None:
            h4i = int(sn["h4_idx"])
            hd = int(hbb_dir_arr[h4i]) if h4i >= 0 else 0
            hit_hbb = (d_val * hd < 0)
        else:
            hit_hbb = bool(sn["opp_hbb_slam"])
        hit = hit_casc if mode == "cascade" else (hit_hbb if mode == "hbb" else (hit_casc or hit_hbb))
        if hit:
            m_idx = int(np.searchsorted(ts_1m_sec, hc, side="left"))
            if m_idx < len(ts_1m_sec) and int(ts_1m_sec[m_idx]) < ex_sec:
                trig_sec = int(ts_1m_sec[m_idx])
                trig_px = float(o_1m[m_idx])
                trig_tag = f"cs39_{mode}_lk"
                break

    if trig_sec < 0:
        return [{**trade, "parent_id": parent_id, "exit_tag": trade.get("exit_tag", "orig")}]

    w_lk = w_tot * lock_frac
    w_rm = w_tot - w_lk
    raw_lk = ((trig_px - p_ent) / p_ent) if d_val == 1 else ((p_ent - trig_px) / p_ent)
    raw_rm = float(trade["gross_ret"])
    return [
        {
            **trade, "parent_id": parent_id, "exit_sec": trig_sec, "p_ex": trig_px,
            "weight": w_lk, "gross_ret": float(raw_lk),
            "net_ret_40": float(raw_lk - FEE_40) * w_lk,
            "net_ret_60": float(raw_lk - FEE_60) * w_lk,
            "exit_tag": trig_tag,
        },
        {
            **trade, "parent_id": parent_id, "weight": w_rm,
            "net_ret_40": float(raw_rm - FEE_40) * w_rm,
            "net_ret_60": float(raw_rm - FEE_60) * w_rm,
            "exit_tag": "orig",
        },
    ]


def _eval_event_reversals(
    lc: np.ndarray,
    blk_4h: np.ndarray,
    bull_mask: np.ndarray,
    bear_mask: np.ndarray,
    *,
    horizons: tuple[int, ...] = (18, 42, 84),  # 3d, 7d, 14d
    cooldown: int = 18,
) -> dict[str, Any]:
    n = len(lc)
    ev_list = []
    last = -999
    max_h = max(horizons)
    for t in range(300, n - max_h - 1):
        if t - last < cooldown:
            continue
        b = bool(bull_mask[t])
        r = bool(bear_mask[t])
        if b == r:  # skip tie or none (strict odd symmetry)
            continue
        dv = 1 if b else -1
        row = {"t": t, "dv": dv, "blk": int(blk_4h[t])}
        for h in horizons:
            row[f"gr_{h}"] = math.exp(float(dv) * float(lc[t + h] - lc[t])) - 1.0
        ev_list.append(row)
        last = t

    out: dict[str, Any] = {"n": len(ev_list)}
    if not ev_list:
        return out
    for h in horizons:
        gr = np.array([e[f"gr_{h}"] for e in ev_list], dtype=float)
        n40 = gr - FEE_40
        n60 = gr - FEE_60
        gp = float(np.sum(n40[n40 > 0]))
        gl = float(-np.sum(n40[n40 < 0]))
        m_disc = np.array([e["blk"] <= 4 for e in ev_list])
        m_conf = np.array([e["blk"] >= 5 for e in ev_list])
        m_l = np.array([e["dv"] == 1 for e in ev_list])
        m_s = np.array([e["dv"] == -1 for e in ev_list])
        out[f"h{h}"] = {
            "gross_pct": round(100.0 * float(np.mean(gr)), 3),
            "net40_pct": round(100.0 * float(np.mean(n40)), 3),
            "net60_pct": round(100.0 * float(np.mean(n60)), 3),
            "sum_net40_pct": round(100.0 * float(np.sum(n40)), 2),
            "pf40": round(gp / gl, 2) if gl > 1e-8 else 99.0,
            "wr40_pct": round(100.0 * float(np.mean(n40 > 0)), 1),
            "disc_n": int(np.sum(m_disc)),
            "disc_net40_pct": round(100.0 * float(np.mean(n40[m_disc])), 3) if np.any(m_disc) else None,
            "conf_n": int(np.sum(m_conf)),
            "conf_net40_pct": round(100.0 * float(np.mean(n40[m_conf])), 3) if np.any(m_conf) else None,
            "long_n": int(np.sum(m_l)),
            "long_net40_pct": round(100.0 * float(np.mean(n40[m_l])), 3) if np.any(m_l) else None,
            "short_n": int(np.sum(m_s)),
            "short_net40_pct": round(100.0 * float(np.mean(n40[m_s])), 3) if np.any(m_s) else None,
        }
    out["_trades_42"] = [
        {"t": e["t"], "dv": e["dv"], "blk": e["blk"], "gr": e["gr_42"], "net40": e["gr_42"] - FEE_40, "net60": e["gr_42"] - FEE_60}
        for e in ev_list
    ]
    return out


def _plot_case_map(state: dict[str, Any], hbb: dict[str, np.ndarray], out_path: Path) -> None:
    targets = [
        ("2025-01-30", "2024-11-15", "2025-03-10", "2025-01-30 (4H_R3 L LOSS)\n610↓・987上限→1597軸振動"),
        ("2025-04-07", "2025-02-20", "2025-05-10", "2025-04-07 (急落反発 V字)\n水平BB激突 + AFS/Stoch 底"),
        ("2025-10-08", "2025-08-15", "2025-11-25", "2025-10-08 (天井反転伝播)\n4181→6765→10946→17711"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(17.0, 9.6), gridspec_kw={"height_ratios": [1.8, 1.15, 0.85]})
    plot_scales = [144, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711]
    sc_colors = plt.cm.plasma(np.linspace(0.08, 0.92, len(plot_scales)))
    idx = state["index"]

    for col, (t_str, s_str, e_str, title) in enumerate(targets):
        t_mark = pd.Timestamp(t_str, tz="UTC")
        m = (idx >= pd.Timestamp(s_str, tz="UTC")) & (idx <= pd.Timestamp(e_str, tz="UTC"))
        ii = np.flatnonzero(m)
        dt = idx[ii]
        px = np.exp(state["lc"][ii])

        # Row 0: Price + key ZLEMA + BB(144) or BB(233)
        ax0 = axes[0, col]
        ax0.plot(dt, px, color="#111827", lw=1.25, label="BTC Close")
        for sc, cc in zip(plot_scales, sc_colors):
            if sc in (377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711):
                zpx = np.exp(state["z"][sc][ii])
                ax0.plot(dt, zpx, color=cc, lw=0.95 if sc in (610, 987, 1597, 4181, 6765) else 0.7, alpha=0.88, label=f"Z{sc}" if col == 2 else None)
        # Overlay BB(144) envelope on 2025-04-07 (or all for clarity)
        bx_s = 144 if t_str == "2025-04-07" else 233
        bm = state["bb"][bx_s]["mid"][ii]
        bs = state["bb"][bx_s]["std"][ii]
        ax0.fill_between(dt, np.exp(bm - 2 * bs), np.exp(bm + 2 * bs), color="#3b82f6", alpha=0.10, label=f"BB{bx_s}" if col == 1 else None)
        ax0.axvline(t_mark, color="#dc2626", ls="--", lw=1.1, alpha=0.85)
        ax0.set_title(title, fontweight="bold", fontsize=8.8)
        ax0.set_ylabel("価格 (USD)" if col == 0 else "")
        ax0.grid(alpha=0.22)
        if col == 2:
            ax0.legend(fontsize=5.8, ncol=3, loc="lower left", framealpha=0.82)
        elif col == 1:
            ax0.legend(fontsize=6.5, loc="upper right", framealpha=0.82)
        ax0.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax0.tick_params(axis="x", labelsize=6.5)

        # Row 1: 15-scale ZLEMA velocity sign heatmap (-1 dn, +1 up)
        ax1 = axes[1, col]
        vel_mat = np.array([np.tanh(np.nan_to_num(state["z_vel"][S][ii], nan=0.0) * 3.0) for S in H4_ZLEMA_LADDER])
        ax1.imshow(vel_mat, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1, origin="lower",
                   extent=[mdates.date2num(dt[0]), mdates.date2num(dt[-1]), -0.5, len(H4_ZLEMA_LADDER) - 0.5])
        ax1.axvline(mdates.date2num(t_mark), color="#111827", ls="--", lw=1.1)
        ax1.set_yticks(range(0, len(H4_ZLEMA_LADDER), 2))
        ax1.set_yticklabels([str(H4_ZLEMA_LADDER[k]) for k in range(0, len(H4_ZLEMA_LADDER), 2)], fontsize=6.5)
        ax1.set_ylabel("H4 ZLEMA 傾き" if col == 0 else "")
        ax1.xaxis_date()
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax1.tick_params(axis="x", labelsize=6.5)

        # Row 2: AFS / Stoch_d (55, 144, 377) + HBB slam markers
        ax2 = axes[2, col]
        ax2.plot(dt, state["bb"][144]["stoch_d"][ii], color="#2563eb", lw=1.0, label="Stoch_d 144" if col == 0 else None)
        ax2.plot(dt, state["bb"][144]["afs"][ii], color="#16a34a", lw=1.0, label="AFS 144" if col == 0 else None)
        ax2.plot(dt, state["bb"][377]["afs"][ii], color="#d97706", lw=0.95, ls="-.", label="AFS 377" if col == 0 else None)
        ax2.axhline(0.30, color="#9ca3af", ls=":", lw=0.7)
        ax2.axhline(-0.30, color="#9ca3af", ls=":", lw=0.7)
        ax2.axhline(0.0, color="#6b7280", lw=0.6)
        sl_b = np.flatnonzero(hbb["bull_any"][ii])
        sl_r = np.flatnonzero(hbb["bear_any"][ii])
        if len(sl_b) > 0:
            ax2.scatter(dt[sl_b], np.full(len(sl_b), -0.46), marker="^", s=18, color="#16a34a", zorder=5, label="HBB↑激突" if col == 0 else None)
        if len(sl_r) > 0:
            ax2.scatter(dt[sl_r], np.full(len(sl_r), 0.46), marker="v", s=18, color="#dc2626", zorder=5, label="HBB↓激突" if col == 0 else None)
        ax2.axvline(t_mark, color="#dc2626", ls="--", lw=1.1, alpha=0.85)
        ax2.set_ylim(-0.56, 0.56)
        ax2.set_ylabel("AFS / Stoch_d" if col == 0 else "")
        ax2.grid(alpha=0.22)
        if col == 0:
            ax2.legend(fontsize=6.0, loc="upper left", ncol=2, framealpha=0.82)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax2.tick_params(axis="x", labelsize=6.5)

    fig.suptitle("CS-39 H1: 注目3局面における 15階層 H4 ZLEMA 反転伝播・水平BB・AFS/Stoch_d 状態マップ", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0_all = time.time()
    print("[1/6] Loading strictly sealed BTCUSD Dev Universe (< 2026-04-01)...")
    df_1h, df_1m = exp171.load_sealed_wf_universe()
    assert str(df_1h.index.max()) < HOLDOUT_START
    assert str(df_1m.index.max()) < HOLDOUT_START
    df_4h = resample_1h_to_4h(df_1h)
    ts_4h_idx = pd.DatetimeIndex(df_4h.index)
    blk_4h = _block_ids_4h(ts_4h_idx)
    print(f"  H4 bars={len(df_4h)} ({df_4h.index.min()} .. {df_4h.index.max()})")

    state = compute_h4_mtf_cascade_osc_hbb_state(df_4h)
    hbb = detect_hbb_slam(state, flat_thr=0.25, vel_thr=1.25)
    ts_4h_close = state["ts_close"]

    ts_1h = pd.DatetimeIndex(df_1h.index)
    ts_1h_open = exp171.to_unix_sec(ts_1h)
    ts_1h_close = ts_1h_open + 3600
    blk_id = exp246._block_ids(ts_1h)
    n_1h = len(df_1h)

    cs28 = exp236.run_cs28_core(df_1h, df_1m, include_full_analysis=False)
    sr_lad = cs28["ladder"]
    df_1d_core = cs28["df_1d"]
    base_ctx = cs28["base_ctx"]
    ts_1m_sec = base_ctx["ts_1m_sec"]
    o_1m, lh_1m, ll_1m = base_ctx["o_1m"], base_ctx["lh_1m"], base_ctx["ll_1m"]
    c_1m = df_1m["close"].to_numpy(dtype=float)
    i_b2_1m = int(np.searchsorted(ts_1m_sec, int(pd.Timestamp(WF_DEV_BLOCKS[1][1], tz="UTC").timestamp()), side="left"))

    tr_c3 = cs28["trades"]["CS28_C3_Plus_FastS3Damp"]
    tr_p0 = cs28["trades"]["CS28_P2_Pure0_Lap12_Plus_FastS3Damp"]

    solve_ks = (3, 4, 5, 6, 7, 8, 9)
    eval_ks = solve_ks[:-1]
    pair_ks = tuple(range(2, 13))
    H_max = 144

    print("[2/6] Building exact CS35_V4 / CS35_V6 / CS37_E5a / P0_CS35_V4 baselines...")
    z_lad = compute_zlema_sr_ladder(df_1h, ladder=ZLEMA_ULTRA_LADDER)
    z_pair = compute_zlema_pair_ladder(z_lad, pair_ks=pair_ks)
    enh_by_k = {k: exp244.compute_enhanced_bb_afs_stoch_k(k, z_lad, z_pair, sr_lad) for k in solve_ks}
    X_vol = {k: exp246.build_even_vol_features(k, z_lad, z_pair, sr_lad, enh_by_k[k]) for k in eval_ks}
    lc_1h = z_lad["lc"]
    lh_1h = np.log(np.maximum(df_1h["high"].to_numpy(float), 1e-12))
    ll_1h = np.log(np.maximum(df_1h["low"].to_numpy(float), 1e-12))

    z8 = z_lad["scales"][8]["z"] if 8 in z_lad["scales"] else compute_zlema_log(lc_1h, 8)
    v8 = np.diff(z8, prepend=np.nan)
    os144 = z_pair[7]["order_sign"].astype(float)
    sq144 = sr_lad["scales"][144]["sq_pct"]
    pos34 = sr_lad["scales"][34]["pos"]
    pos144 = sr_lad["scales"][144]["pos"]
    sig5 = math.sqrt(5.0) * sr_lad["scales"][5]["atr_s"]
    sig21 = math.sqrt(21.0) * sr_lad["scales"][21]["atr_s"]
    pre_sig5 = np.full(n_1h, np.nan); pre_sig5[5:] = (lc_1h[5:] - lc_1h[:-5]) / np.maximum(sig5[5:], 1e-8)
    pre_sig21 = np.full(n_1h, np.nan); pre_sig21[21:] = (lc_1h[21:] - lc_1h[:-21]) / np.maximum(sig21[21:], 1e-8)

    grid_ts = np.arange(2000, n_1h - H_max - 1, 12)
    n_g = len(grid_ts)
    blk_g = blk_id[grid_ts]
    purge_g = 12
    inn_05 = {k: np.full(n_g, np.nan) for k in eval_ks}
    sig_g = {k: z_lad["scales"][int(ZLEMA_ULTRA_LADDER[k])]["sigma"][grid_ts].astype(float) for k in eval_ks}
    for gi, t in enumerate(grid_ts):
        ti = int(t)
        det = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        for j, k in enumerate(eval_ks):
            S_k = int(ZLEMA_ULTRA_LADDER[k])
            zk = z_lad["scales"][S_k]["z"]
            sv = sig_g[k][gi]
            if np.isfinite(sv) and sv > 1e-8 and np.isfinite(zk[ti]):
                h_p = min(H_max, max(4, int(round(0.5 * S_k))))
                inn_05[k][gi] = (float(zk[ti + h_p]) - float(det["Z_rwp"][j, h_p])) / sv

    vol_models_by_blk: dict[int, dict[int, tuple[StandardScaler, Ridge, float, float]]] = {}
    for b in range(2, 7):
        te_g = np.flatnonzero(blk_g == b)
        if len(te_g) == 0:
            continue
        tr_end_g = int(te_g[0]) - 1 - purge_g
        if tr_end_g < 100:
            continue
        tr_sl = np.arange(0, tr_end_g + 1)
        vol_models_by_blk[b] = {}
        for k in eval_ks:
            Xv = X_vol[k][grid_ts]
            ok_v = np.all(np.isfinite(Xv), axis=1)
            ye = np.abs(inn_05[k])
            m_tr = tr_sl[ok_v[tr_sl] & np.isfinite(ye[tr_sl])]
            if len(m_tr) < 120:
                continue
            sc_v = StandardScaler()
            Xv_tr = sc_v.fit_transform(Xv[m_tr])
            reg_v = Ridge(alpha=500.0).fit(Xv_tr, np.log(ye[m_tr] + 0.05))
            raw_tr = np.exp(np.clip(reg_v.predict(Xv_tr), -3.0, 2.0))
            vol_models_by_blk[b][k] = (
                sc_v, reg_v,
                float(np.quantile(ye[m_tr] / np.maximum(raw_tr, 1e-4), 0.80)),
                float(np.quantile(ye[m_tr], 0.80)),
            )

    det_cache: dict[int, dict[str, Any]] = {}

    def _get_det(ti: int) -> dict[str, Any]:
        if ti not in det_cache:
            det_cache[ti] = compute_rw_price_deterministic_ladder(z_lad, z_pair, solve_ks, ti, horizon_max=H_max)
        return det_cache[ti]

    def _prep_v4(tr_list: list[dict[str, Any]], use_i2: bool):
        out_tr, meta, snaps, c_snaps = [], {}, {}, {}
        for pid, t in enumerate(tr_list):
            es, ex_s = int(t["entry_sec"]), int(t["exit_sec"])
            ii_en = int(np.searchsorted(ts_1h_close, es, side="right")) - 1
            h4_en = int(np.searchsorted(ts_4h_close, es, side="right")) - 1
            d_val = 1 if t["side"] == "long" else -1
            slv = _sub_sleeve(str(t.get("reason", "")))
            k_slv = 5 if slv == "4H_R3" else 7
            S_k = int(ZLEMA_ULTRA_LADDER[k_slv])
            b_en = int(blk_id[ii_en]) if ii_en >= 0 else 1

            f6 = 1.0
            i2 = 1.0
            if ii_en >= 0:
                zib = float(d_val * enh_by_k[k_slv]["enh_z_in_bb_raw"][ii_en])
                ssl = float(d_val * enh_by_k[k_slv]["enh_stoch_slope_raw"][ii_en])
                if np.isfinite(zib) and zib > 0.50 and np.isfinite(ssl) and ssl < 0.0:
                    f6 = 0.65
            if use_i2 and ii_en >= 400 and int(z_pair[k_slv]["order_sign"][ii_en]) != 0 and b_en >= 2 and b_en in vol_models_by_blk and k_slv in vol_models_by_blk[b_en]:
                xv = X_vol[k_slv][ii_en]
                if np.all(np.isfinite(xv)):
                    sc_v, reg_v, cal_q80, base_q80 = vol_models_by_blk[b_en][k_slv]
                    rat = (float(np.exp(np.clip(reg_v.predict(sc_v.transform(xv[None, :]))[0], -3.0, 2.0))) * cal_q80) / max(base_q80, 1e-6)
                    if rat > 0.1:
                        i2 = float(np.clip(1.0 / rat, 0.75, 1.25))

            v4 = exp250.compute_entry_role_mult(
                d_val,
                float(sq144[ii_en]) if ii_en >= 0 else float("nan"),
                float(v8[ii_en]) if ii_en >= 0 else float("nan"),
                float(os144[ii_en]) if ii_en >= 0 else float("nan"),
            )
            w_n = float(t["weight"]) * f6 * i2 * v4
            rr = float(t["gross_ret"])
            tr_n = {**t, "parent_id": pid, "weight": w_n, "net_ret_40": float(rr - FEE_40) * w_n, "net_ret_60": float(rr - FEE_60) * w_n, "exit_tag": "orig"}
            out_tr.append(tr_n)

            m0 = int(np.searchsorted(ts_1m_sec, es, side="left"))
            m1 = int(np.searchsorted(ts_1m_sec, ex_s, side="left"))
            lpe = math.log(max(float(t["p_ent"]), 1e-12))
            if m1 > m0:
                if d_val == 1:
                    pk_rel = int(np.argmax(lh_1m[m0:m1]))
                    mfe = math.exp(float(lh_1m[m0 + pk_rel] - lpe)) - 1.0
                else:
                    pk_rel = int(np.argmin(ll_1m[m0:m1]))
                    mfe = math.exp(float(lpe - ll_1m[m0 + pk_rel])) - 1.0
                pk_sec = int(ts_1m_sec[m0 + pk_rel])
            else:
                mfe = max(0.0, rr)
                pk_sec = es
            h4_pk = int(np.searchsorted(ts_4h_close, pk_sec, side="right")) - 1

            net40_pct = float(tr_n["net_ret_40"] * 100.0)
            outcome = "WIN" if net40_pct > 0.0 else ("GIVEBACK" if mfe * 100.0 >= 5.0 else "LOSS")
            sc_chased = False
            if ii_en >= 0:
                if slv in ("1D_C1", "1D_S1"):
                    sc_chased = bool(np.isfinite(pos144[ii_en]) and d_val * pos144[ii_en] >= 1.0 and ii_en >= 21 and np.isfinite(pre_sig21[ii_en]) and d_val * pre_sig21[ii_en] >= 0.65)
                elif slv == "4H_R3":
                    sc_chased = bool(np.isfinite(pos34[ii_en]) and d_val * pos34[ii_en] >= 1.0 and ii_en >= 5 and np.isfinite(pre_sig5[ii_en]) and d_val * pre_sig5[ii_en] >= 0.65)

            opp_front_en = int(state["bear_front_scale"][h4_en] if d_val == 1 else state["bull_front_scale"][h4_en]) if h4_en >= 0 else 0
            opp_front_pk = int(state["bear_front_scale"][h4_pk] if d_val == 1 else state["bull_front_scale"][h4_pk]) if h4_pk >= 0 else 0
            osc_dir_en = float(d_val * state["osc_mean_raw"][h4_en]) if (h4_en >= 0 and np.isfinite(state["osc_mean_raw"][h4_en])) else float("nan")
            osc_dir_pk = float(d_val * state["osc_mean_raw"][h4_pk]) if (h4_pk >= 0 and np.isfinite(state["osc_mean_raw"][h4_pk])) else float("nan")
            opp_hbb_en = bool(d_val * int(hbb["hbb_slam_dir"][h4_en]) < 0) if h4_en >= 0 else False
            opp_hbb_pk = bool(d_val * int(hbb["hbb_slam_dir"][h4_pk]) < 0) if h4_pk >= 0 else False

            meta[pid] = {
                "sleeve": slv, "side": str(t["side"]), "d_val": d_val, "blk": b_en, "ii_en": ii_en,
                "entry_date": pd.Timestamp(es, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                "peak_date": pd.Timestamp(pk_sec, unit="s", tz="UTC").strftime("%Y-%m-%d"),
                "net40_pct": net40_pct, "mfe_pct": float(max(0.0, mfe * 100.0)),
                "outcome": outcome, "sc_chased": sc_chased,
                "opp_front_en": opp_front_en, "opp_front_pk": opp_front_pk,
                "osc_dir_en": osc_dir_en, "osc_dir_pk": osc_dir_pk,
                "opp_hbb_en": opp_hbb_en, "opp_hbb_pk": opp_hbb_pk,
            }

            i_s = int(np.searchsorted(ts_1h_close, es, side="left"))
            i_e = int(np.searchsorted(ts_1h_close, ex_s, side="left"))
            j_slv = solve_ks.index(k_slv)
            zk_sig = z_lad["scales"][S_k]["sigma"]
            sl_list, cs_list = [], []
            for h in range(i_s, i_e):
                sv = float(zk_sig[h])
                if not (np.isfinite(sv) and sv > 1e-8):
                    continue
                rw_dir = float("nan")
                if h >= 400:
                    dh = _get_det(h)
                    rw_dir = float(d_val * int(z_pair[k_slv]["order_sign"][h])) * float(dh["rw_parent_room"][j_slv])
                hc = int(ts_1h_close[h])
                sl_list.append({
                    "h_idx": h, "h_close_sec": hc, "sigma_k": sv, "lc_h": float(lc_1h[h]),
                    "sq144": float(sq144[h]), "rw_room_dir": rw_dir,
                    "z_fast_dir": float(d_val) * float(z_lad["scales"][13]["z"][h] - z_lad["scales"][21]["z"][h]),
                })
                h4_h = int(np.searchsorted(ts_4h_close, hc, side="right")) - 1
                if h4_h >= 0:
                    of_h = int(state["bear_front_scale"][h4_h] if d_val == 1 else state["bull_front_scale"][h4_h])
                    oh_h = bool(d_val * int(hbb["hbb_slam_dir"][h4_h]) < 0)
                else:
                    of_h, oh_h = 0, False
                cs_list.append({
                    "h_close_sec": hc, "h4_idx": h4_h, "sigma_k": sv, "lc_h": float(lc_1h[h]),
                    "opp_front_scale": of_h, "opp_hbb_slam": oh_h,
                })
            snaps[pid] = sl_list
            c_snaps[pid] = cs_list
        return out_tr, meta, snaps, c_snaps

    tb_v4, meta_v4, snaps_v4, c_snaps_v4 = _prep_v4(tr_c3, use_i2=True)
    tb_p0_v4, meta_p0, _, c_snaps_p0 = _prep_v4(tr_p0, use_i2=False)

    ev_v4 = exp248._eval_portfolio_1m_parent_safe(tb_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_p0_v4 = exp248._eval_portfolio_1m_parent_safe(tb_p0_v4, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v4["pf40"] - 3.96) <= 0.02 and abs(ev_v4["tot40"] - 166.33) <= 0.15, f"V4 mismatch: {ev_v4}"
    assert abs(ev_p0_v4["pf40"] - 3.32) <= 0.02 and abs(ev_p0_v4["tot40"] - 147.34) <= 0.15, f"P0 mismatch: {ev_p0_v4}"

    legs_v6_base = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        legs_v6_base.extend(exp250.replay_trade_1m_regime_exit(
            t, pid, snaps_v4[pid], ts_1m_sec, o_1m, lh_1m, ll_1m,
            use_rw_lock=True, rw_sq_thr=0.50, rw_unr_gate=1.5, rw_lock_frac=0.35,
            use_vrebound_lock=True, vr_mfe_gate=2.5, vr_retrace_frac=0.45, vr_lock_frac=0.50,
        ))
    ev_v6 = exp248._eval_portfolio_1m_parent_safe(legs_v6_base, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    assert abs(ev_v6["pf40"] - 3.57) <= 0.02 and abs(ev_v6["tot40"] - 143.59) <= 0.15, f"V6 mismatch: {ev_v6}"

    legs_e5a = []
    for t in tb_v4:
        pid = int(t["parent_id"])
        m = meta_v4[pid]
        ii = int(m["ii_en"])
        dv = int(m["d_val"])
        if m["sc_chased"] and ii >= 0:
            S0 = 21.0 if m["sleeve"] in ("1D_C1", "1D_S1") else 5.0
            sig0 = float(sig21[ii]) if S0 == 21.0 else float(sig5[ii])
            bnd = 0.55 * sig0
            end_w = min(int(t["exit_sec"]), int(t["entry_sec"]) + int(S0 * 3600))
            i0 = int(np.searchsorted(ts_1m_sec, int(t["entry_sec"]), side="left"))
            i1 = int(np.searchsorted(ts_1m_sec, end_w, side="left"))
            lpe = math.log(max(float(t["p_ent"]), 1e-12))
            stp_log = lpe - dv * bnd
            hit_t = None
            for mm in range(i0, i1):
                if (dv == 1 and ll_1m[mm] <= stp_log) or (dv == -1 and lh_1m[mm] >= stp_log):
                    h_px = min(float(o_1m[mm]), math.exp(stp_log)) if dv == 1 else max(float(o_1m[mm]), math.exp(stp_log))
                    raw_r = ((h_px - float(t["p_ent"])) / float(t["p_ent"])) if dv == 1 else ((float(t["p_ent"]) - h_px) / float(t["p_ent"]))
                    hit_t = {**t, "exit_sec": int(ts_1m_sec[mm]) + 60, "p_ex": h_px, "gross_ret": raw_r, "net_ret_40": (raw_r - FEE_40) * float(t["weight"]), "net_ret_60": (raw_r - FEE_60) * float(t["weight"]), "exit_tag": "e5a"}
                    break
            legs_e5a.append(hit_t if hit_t is not None else t)
        else:
            legs_e5a.append(t)
    ev_e5a = exp248._eval_portfolio_1m_parent_safe(legs_e5a, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    print(f"  Parity V4: {ev_v4['pf40']:.2f}/{ev_v4['tot40']:+.2f}% | V6: {ev_v6['pf40']:.2f}/{ev_v6['tot40']:+.2f}% | E5a: {ev_e5a['pf40']:.2f}/{ev_e5a['tot40']:+.2f}% | P0: {ev_p0_v4['pf40']:.2f}/{ev_p0_v4['tot40']:+.2f}%")

    # ==========================================================================
    # [3/6] H1: Focal Snapshots & 3 Structural Laws
    # ==========================================================================
    print("[3/6] Running H1 (Focal Date Full Ladders + Laws 1, 2, 3)...")
    focal_dates = [
        "2025-01-30", "2025-04-07", "2025-10-08",
        "2024-08-05", "2024-07-28", "2025-02-26",
        "2025-10-11", "2024-06-25", "2023-03-18", "2022-08-21",
    ]
    focal_snaps: dict[str, Any] = {}
    for fd in focal_dates:
        # Take 12:00Z bar (or closest on that date)
        ts_t = pd.Timestamp(fd + " 12:00:00", tz="UTC")
        hi = int(np.searchsorted(ts_4h_idx, ts_t, side="left"))
        hi = min(len(df_4h) - 1, max(0, hi))
        focal_snaps[fd] = snapshot_scale_ladder(state, hbb, hi)
        fs = focal_snaps[fd]
        print(f"  SNAP {fd}: px={fs['close']} bearFront={fs['bear_front_scale']} bullFront={fs['bull_front_scale']} osc={fs['osc_mean_raw']} hbb={fs['hbb_slam_dir']}(S={fs['hbb_slam_scale']},osc={fs['hbb_slam_osc']},par={fs['hbb_slam_parent']})")

    # Law 1: Upward turnover propagation even when parent NOT at its own rim
    law1_rows = []
    n4 = len(df_4h)
    for sc, sp in PROP_PAIRS:
        H_p = min(1800, max(24, int(round(0.6 * sp))))
        stride = max(6, H_p // 4)
        vc = state["z_vel"][sc]
        vp = state["z_vel"][sp]
        rp_p = state["rel_pos"][sp]
        tdn_c = state["is_turn_dn"][sc]
        tup_c = state["is_turn_up"][sc]

        opp_all, al_all = [], []
        opp_d, opp_c, al_d, al_c = [], [], [], []
        for t in range(400, n4 - H_p - 1, stride):
            vp0 = float(vp[t])
            rp0 = float(rp_p[t])
            if not (np.isfinite(vp0) and abs(vp0) > 0.05 and np.isfinite(rp0) and abs(rp0) < 0.80):
                continue
            # Parent not at its own rim; check if parent flips sign within H_p bars
            seg = vp[t + 1 : t + H_p + 1]
            flipped = bool(np.any(np.isfinite(seg) & (vp0 * seg < 0.0)))
            child_opp = bool(tdn_c[t]) if vp0 > 0.0 else bool(tup_c[t])
            child_al = bool(tup_c[t]) if vp0 > 0.0 else bool(tdn_c[t])
            is_conf = (int(blk_4h[t]) >= 5)
            if child_opp and not child_al:
                opp_all.append(flipped)
                (opp_c if is_conf else opp_d).append(flipped)
            elif child_al and not child_opp:
                al_all.append(flipped)
                (al_c if is_conf else al_d).append(flipped)

        def _pct(arr):
            return round(100.0 * float(np.mean(arr)), 1) if arr else None

        row = {
            "pair": f"{sc}->{sp}", "child": sc, "parent": sp, "H_bars": H_p,
            "n_opp": len(opp_all), "p_flip_opp": _pct(opp_all),
            "n_al": len(al_all), "p_flip_al": _pct(al_all),
            "lift_pt": round(_pct(opp_all) - _pct(al_all), 1) if (opp_all and al_all) else None,
            "disc_n_opp": len(opp_d), "disc_opp": _pct(opp_d), "disc_al": _pct(al_d),
            "conf_n_opp": len(opp_c), "conf_opp": _pct(opp_c), "conf_al": _pct(al_c),
        }
        law1_rows.append(row)
        print(f"  LAW1 {row['pair']:11s} (H={H_p:4d}): opp={row['p_flip_opp']}% (n={row['n_opp']}) vs al={row['p_flip_al']}% (n={row['n_al']}) | lift={row['lift_pt']}pt | Disc={row['disc_opp']}/{row['disc_al']} Conf={row['conf_opp']}/{row['conf_al']}")

    # Law 2: Horizontal BB Slam vs Sloping BB Break vs Quiet Touch + Osc + Parent
    bull_slp, bear_slp = np.zeros(n4, dtype=bool), np.zeros(n4, dtype=bool)
    bull_qt, bear_qt = np.zeros(n4, dtype=bool), np.zeros(n4, dtype=bool)
    for S in HBB_SCALES:
        bx = state["bb"][S]
        iv = state["imp_vel"][S]
        sm, plo, phi = bx["slope_mid"], bx["pos_lo"], bx["pos_hi"]
        sloping = np.isfinite(sm) & (np.abs(sm) > 0.25)
        horiz = np.isfinite(sm) & (np.abs(sm) <= 0.25)
        bull_slp |= (sloping & np.isfinite(plo) & np.isfinite(iv) & (plo <= -0.95) & (iv <= -1.25))
        bear_slp |= (sloping & np.isfinite(phi) & np.isfinite(iv) & (phi >= 0.95) & (iv >= 1.25))
        bull_qt |= (horiz & np.isfinite(plo) & np.isfinite(iv) & (plo <= -0.95) & (np.abs(iv) < 0.75))
        bear_qt |= (horiz & np.isfinite(phi) & np.isfinite(iv) & (phi >= 0.95) & (np.abs(iv) < 0.75))

    law2_cats = {
        "Sloping_BB_Break": _eval_event_reversals(state["lc"], blk_4h, bull_slp, bear_slp),
        "Horizontal_BB_Quiet": _eval_event_reversals(state["lc"], blk_4h, bull_qt, bear_qt),
        "Horizontal_BB_Slam": _eval_event_reversals(state["lc"], blk_4h, hbb["bull_any"], hbb["bear_any"]),
        "HBB_Slam_Plus_Osc": _eval_event_reversals(state["lc"], blk_4h, hbb["bull_osc"], hbb["bear_osc"]),
        "HBB_Slam_Osc_Parent": _eval_event_reversals(state["lc"], blk_4h, hbb["bull_par"], hbb["bear_par"]),
    }
    for ck, cv in law2_cats.items():
        h42 = cv.get("h42", {})
        print(f"  LAW2 {ck:21s}: n={cv['n']:3d} | 7d Gr={h42.get('gross_pct')}% N40={h42.get('net40_pct')}% PF={h42.get('pf40')} Disc={h42.get('disc_net40_pct')}% Conf={h42.get('conf_net40_pct')}%")

    # Missed Ideal V-turns capture vs unconditional H4 base rate (within +-2 H4 bars = 8h lookback window)
    trade_ov = [{"entry_sec": int(t["entry_sec"]), "exit_sec": int(t["exit_sec"]), "side_int": 1 if t["side"] == "long" else -1} for t in tb_v4]
    pre24_raw = np.full(n_1h, np.nan); pre24_raw[24:] = (lc_1h[24:] - lc_1h[:-24]) / np.maximum(sr_lad["scales"][21]["atr_s"][24:], 1e-8)
    missed = exp_er.detect_missed_ideal_entries(
        ts_1h_open, lc_1h, lh_1h, ll_1h, trade_ov,
        horizon=168, ideal_move_pct=12.0, max_adverse_frac=0.35,
        pos144=pos144, pre24_atr=pre24_raw, sq144=sq144,
    )
    def _recent_hit(arr_dir: np.ndarray, h4i: int, dm: int, win: int = 3) -> bool:
        lo = max(0, h4i - win + 1)
        return any(int(arr_dir[j]) == dm for j in range(lo, h4i + 1))

    missed_caps = []
    for ms in missed:
        t_ms = int(pd.Timestamp(ms["entry_utc"].replace(".", "-"), tz="UTC").timestamp())
        h4_i = int(np.searchsorted(ts_4h_close, t_ms, side="right")) - 1
        d_m = int(ms["side"])
        osc_fav = (d_m * float(state["osc_mean_raw"][h4_i]) <= -0.25) if (h4_i >= 0 and np.isfinite(state["osc_mean_raw"][h4_i])) else False
        al_front = int(state["bull_front_scale"][h4_i] if d_m == 1 else state["bear_front_scale"][h4_i]) if h4_i >= 0 else 0
        hit_hbb_slam = _recent_hit(hbb["hbb_slam_dir"], h4_i, d_m, win=4)
        hit_hbb_osc = any((int(hbb["hbb_slam_dir"][j]) == d_m and bool(hbb["hbb_slam_osc"][j])) for j in range(max(0, h4_i - 3), h4_i + 1))
        missed_caps.append({
            "entry_utc": ms["entry_utc"], "side": "LONG" if d_m == 1 else "SHORT",
            "mfe_pct": ms["mfe_pct"], "pos144": ms["h1_pos144"], "sq144": ms["h1_sq144"],
            "osc_fav_exhaust": osc_fav, "al_front_scale": al_front,
            "hbb_slam_16h": hit_hbb_slam, "hbb_osc_16h": hit_hbb_osc,
        })
    ms_vturn = [x for x in missed_caps if float(x["pos144"]) < 0.0]

    br_osc, br_hbb, br_hbb_osc = [], [], []
    for hi in range(1600, n4, 4):
        for dm in (1, -1):
            if np.isfinite(state["osc_mean_raw"][hi]):
                br_osc.append(dm * float(state["osc_mean_raw"][hi]) <= -0.25)
            br_hbb.append(_recent_hit(hbb["hbb_slam_dir"], hi, dm, win=4))
            br_hbb_osc.append(any((int(hbb["hbb_slam_dir"][j]) == dm and bool(hbb["hbb_slam_osc"][j])) for j in range(max(0, hi - 3), hi + 1)))

    law2_missed = {
        "base_rate_h4": {
            "osc_fav_pct": round(100.0 * float(np.mean(br_osc)), 1),
            "hbb_slam_16h_pct": round(100.0 * float(np.mean(br_hbb)), 1),
            "hbb_osc_16h_pct": round(100.0 * float(np.mean(br_hbb_osc)), 1),
        },
        "ALL_MISSED": {
            "n": len(missed_caps),
            "osc_fav_pct": round(100.0 * float(np.mean([x["osc_fav_exhaust"] for x in missed_caps])), 1),
            "hbb_slam_16h_pct": round(100.0 * float(np.mean([x["hbb_slam_16h"] for x in missed_caps])), 1),
            "hbb_osc_16h_pct": round(100.0 * float(np.mean([x["hbb_osc_16h"] for x in missed_caps])), 1),
        },
        "VTURN_POS_NEG": {
            "n": len(ms_vturn),
            "osc_fav_pct": round(100.0 * float(np.mean([x["osc_fav_exhaust"] for x in ms_vturn])), 1),
            "hbb_slam_16h_pct": round(100.0 * float(np.mean([x["hbb_slam_16h"] for x in ms_vturn])), 1),
            "hbb_osc_16h_pct": round(100.0 * float(np.mean([x["hbb_osc_16h"] for x in ms_vturn])), 1),
        },
        "details": missed_caps,
    }
    print(f"  LAW2 Missed V-turn (n={len(ms_vturn)}): oscFav={law2_missed['VTURN_POS_NEG']['osc_fav_pct']}% (base {law2_missed['base_rate_h4']['osc_fav_pct']}%) | hbbSlam={law2_missed['VTURN_POS_NEG']['hbb_slam_16h_pct']}% (base {law2_missed['base_rate_h4']['hbb_slam_16h_pct']}%) | hbbOsc={law2_missed['VTURN_POS_NEG']['hbb_osc_16h_pct']}% (base {law2_missed['base_rate_h4']['hbb_osc_16h_pct']}%)")

    # Law 3: LOSS_NONCHASED & GIVEBACK cohort separation
    all_m = list(meta_v4.values())
    def _c3(rows):
        if not rows:
            return {"n": 0}
        gp = sum(r["net40_pct"] for r in rows if r["net40_pct"] > 0)
        gl = -sum(r["net40_pct"] for r in rows if r["net40_pct"] < 0)
        od_en = [r["osc_dir_en"] for r in rows if np.isfinite(r["osc_dir_en"])]
        od_pk = [r["osc_dir_pk"] for r in rows if np.isfinite(r["osc_dir_pk"])]
        return {
            "n": len(rows),
            "sum_net40": round(sum(r["net40_pct"] for r in rows), 2),
            "pf40": round(gp / gl, 2) if gl > 1e-8 else 99.0,
            "wr_pct": round(100.0 * float(np.mean([r["net40_pct"] > 0 for r in rows])), 1),
            "en_opp_front_ge377_pct": round(100.0 * float(np.mean([r["opp_front_en"] >= 377 for r in rows])), 1),
            "pk_opp_front_ge377_pct": round(100.0 * float(np.mean([r["opp_front_pk"] >= 377 for r in rows])), 1),
            "mean_osc_dir_en": round(float(np.mean(od_en)), 3) if od_en else None,
            "mean_osc_dir_pk": round(float(np.mean(od_pk)), 3) if od_pk else None,
            "en_opp_hbb_pct": round(100.0 * float(np.mean([r["opp_hbb_en"] for r in rows])), 1),
            "pk_opp_hbb_pct": round(100.0 * float(np.mean([r["opp_hbb_pk"] for r in rows])), 1),
        }

    law3_cohorts = {
        "WIN": _c3([m for m in all_m if m["outcome"] == "WIN"]),
        "GIVEBACK": _c3([m for m in all_m if m["outcome"] == "GIVEBACK"]),
        "WIN_NONCHASED": _c3([m for m in all_m if m["outcome"] == "WIN" and not m["sc_chased"]]),
        "LOSS_NONCHASED": _c3([m for m in all_m if m["outcome"] == "LOSS" and not m["sc_chased"]]),
        "OPP_FRONT_GE377": _c3([m for m in all_m if m["opp_front_en"] >= 377]),
        "OPP_FRONT_LT377": _c3([m for m in all_m if m["opp_front_en"] < 377]),
    }
    print(f"  LAW3 Front Split: >=377 n={law3_cohorts['OPP_FRONT_GE377']['n']} PF={law3_cohorts['OPP_FRONT_GE377']['pf40']} sum={law3_cohorts['OPP_FRONT_GE377']['sum_net40']:+.1f}% | <377 n={law3_cohorts['OPP_FRONT_LT377']['n']} PF={law3_cohorts['OPP_FRONT_LT377']['pf40']} sum={law3_cohorts['OPP_FRONT_LT377']['sum_net40']:+.1f}%")

    # ==========================================================================
    # [4/6] H2: Strictly Causal 1m MTM Portfolio Interventions (M1..M7)
    # ==========================================================================
    print("[4/6] Running H2 (Portfolio Interventions M1..M7 & Standalone M5)...")

    def _run_m_variant(tb, meta, cs_snaps, *, kind: str, front_thr: int = 377, damp: float = 0.65, osc_thr: float = 0.25, lock_frac: float = 0.50, hbb_dir_arr: np.ndarray | None = None):
        out = []
        for t in tb:
            pid = int(t["parent_id"])
            m = meta[pid]
            if kind == "damp":
                od = m["osc_dir_en"]
                mult = damp if (m["opp_front_en"] >= front_thr and np.isfinite(od) and od >= osc_thr) else 1.0
                wn = float(t["weight"]) * mult
                rr = float(t["gross_ret"])
                out.append({**t, "weight": wn, "net_ret_40": (rr - FEE_40) * wn, "net_ret_60": (rr - FEE_60) * wn})
            elif kind in ("cascade", "hbb", "both"):
                out.extend(replay_1m_cs39_partial_lock(t, pid, cs_snaps[pid], ts_1m_sec, o_1m, mode=kind, front_scale_thr=front_thr, lock_frac=lock_frac, hbb_dir_arr=hbb_dir_arr))
            else:
                out.append(t)
        return out

    m_specs = [
        ("CS39_M1_CascadeFront_Damp", dict(kind="damp", front_thr=377, damp=0.65, osc_thr=0.25)),
        ("CS39_M2_CascadeFront_Lock", dict(kind="cascade", front_thr=377, lock_frac=0.50)),
        ("CS39_M3_HBB_Slam_Lock", dict(kind="hbb", lock_frac=0.50, hbb_dir_arr=hbb["hbb_slam_dir"])),
        ("CS39_M4_Casc_Plus_HBB_Lock", dict(kind="both", front_thr=377, lock_frac=0.50, hbb_dir_arr=hbb["hbb_slam_dir"])),
    ]
    h2_res: dict[str, Any] = {
        "CS35_V4_Baseline": ev_v4,
        "CS35_V6_Baseline": ev_v6,
        "CS37_E5a_Baseline": ev_e5a,
    }
    for vn, kw in m_specs:
        lgs = _run_m_variant(tb_v4, meta_v4, c_snaps_v4, **kw)
        rs = exp248._eval_portfolio_1m_parent_safe(lgs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        h2_res[vn] = rs
        print(f"  {vn:29s}: Legs={len(lgs):3d} PF={rs['pf40']:.2f} Tot={rs['tot40']:+.2f}% DD={rs['mdd_1m']:.2f}% Cal={rs['calmar']:.2f} B26Cal={rs['b26_calmar']:.2f} B4={rs['blocks_tot40']['B4']:+.2f}% Blk={rs['pos_blocks_of_6']}/6")

    best_m_name = max([s[0] for s in m_specs], key=lambda k: (1 if h2_res[k]["pos_blocks_of_6"] == 6 else 0, h2_res[k]["b26_calmar"] + 0.5 * h2_res[k]["calmar"]))
    best_m_kw = dict(m_specs)[best_m_name]
    ev_m6 = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(legs_v6_base, meta_v4, c_snaps_v4, **best_m_kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    ev_m7 = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(legs_e5a, meta_v4, c_snaps_v4, **best_m_kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
    h2_res["CS39_M6_BestM_Plus_V6"] = ev_m6
    h2_res["CS39_M7_BestM_Plus_E5a"] = ev_m7
    print(f"  Best M={best_m_name} -> M6(+V6): PF={ev_m6['pf40']:.2f} Cal={ev_m6['calmar']:.2f} B26Cal={ev_m6['b26_calmar']:.2f} | M7(+E5a): PF={ev_m7['pf40']:.2f} Cal={ev_m7['calmar']:.2f} B26Cal={ev_m7['b26_calmar']:.2f}")

    # M5 Standalone HBB_Slam_Plus_Osc blend check (only if Net40 > 0 & n >= 20)
    m5_osc = law2_cats["HBB_Slam_Plus_Osc"]
    m5_par = law2_cats["HBB_Slam_Osc_Parent"]
    m5_blend = None
    if m5_osc["n"] >= 20 and m5_osc.get("h42", {}).get("net40_pct", -1.0) > 0.0:
        m5_legs = []
        base_pid = 10000
        for e in m5_osc["_trades_42"]:
            t_i = int(e["t"])
            en_s = int(ts_4h_close[t_i])
            ex_s = int(ts_4h_close[t_i + 42])
            p_en = math.exp(float(state["lc"][t_i]))
            p_ex = math.exp(float(state["lc"][t_i + 42]))
            w_m5 = 0.25
            m5_legs.append({
                "parent_id": base_pid, "entry_sec": en_s, "exit_sec": ex_s,
                "side": "long" if e["dv"] == 1 else "short",
                "p_ent": p_en, "p_ex": p_ex, "weight": w_m5,
                "gross_ret": float(e["gr"]), "net_ret_40": float(e["net40"]) * w_m5, "net_ret_60": float(e["net60"]) * w_m5,
                "reason": "M5:HBB_Slam_Osc", "exit_tag": "m5_7d",
            })
            base_pid += 1
        m5_blend = exp248._eval_portfolio_1m_parent_safe(tb_v4 + m5_legs, ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        print(f"  M5 Blend (+V4, w=0.25, n={len(m5_legs)}): PF={m5_blend['pf40']:.2f} Tot={m5_blend['tot40']:+.2f}% DD={m5_blend['mdd_1m']:.2f}% Cal={m5_blend['calmar']:.2f} B26Cal={m5_blend['b26_calmar']:.2f}")

    # Strip internal trade lists before saving JSON
    law2_json = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in law2_cats.items()}

    # ==========================================================================
    # [5/6] H3: Strict Invariants, 4x4 Plateaus (Grid A..D) & Pure0 Transfer
    # ==========================================================================
    print("[5/6] Running H3 (Causality 0.0, Log-Dual Symmetry, Grid A..D & Pure0)...")
    t_h4 = 10500
    t_sh4 = t_h4 + 120
    df_4h_s = df_4h.iloc[: t_sh4 + 60].copy()
    df_4h_s.iloc[t_sh4:, :] *= 1.45
    st_s = compute_h4_mtf_cascade_osc_hbb_state(df_4h_s)
    hbb_s = detect_hbb_slam(st_s, flat_thr=0.25, vel_thr=1.25)
    caus_err = max(
        abs(float(state["z"][1597][t_h4]) - float(st_s["z"][1597][t_h4])),
        abs(float(state["z_vel"][987][t_h4]) - float(st_s["z_vel"][987][t_h4])),
        abs(float(state["rel_pos"][610][t_h4]) - float(st_s["rel_pos"][610][t_h4])),
        abs(float(state["sym_osc"][987][t_h4]) - float(st_s["sym_osc"][987][t_h4])),
        abs(float(state["bb"][144]["afs"][t_h4]) - float(st_s["bb"][144]["afs"][t_h4])),
        abs(float(state["bb"][144]["stoch_d"][t_h4]) - float(st_s["bb"][144]["stoch_d"][t_h4])),
        abs(float(state["osc_mean_raw"][t_h4]) - float(st_s["osc_mean_raw"][t_h4])),
        float(abs(int(state["bear_front_scale"][t_h4]) - int(st_s["bear_front_scale"][t_h4]))),
        float(abs(int(hbb["hbb_slam_dir"][t_h4]) - int(hbb_s["hbb_slam_dir"][t_h4]))),
    )

    p0_px = float(df_4h["close"].iloc[0])
    lp0 = math.log(p0_px)
    df_4h_d = invert_ohlc_log_dual(df_4h.iloc[: t_sh4 + 60], p0=p0_px)
    st_d = compute_h4_mtf_cascade_osc_hbb_state(df_4h_d)
    hbb_d = detect_hbb_slam(st_d, flat_thr=0.25, vel_thr=1.25)
    dual_feat_err = max(
        abs(float(state["z"][1597][t_h4]) + float(st_d["z"][1597][t_h4]) - 2.0 * lp0),
        abs(float(state["z_vel"][987][t_h4]) + float(st_d["z_vel"][987][t_h4])),
        abs(float(state["rel_pos"][610][t_h4]) + float(st_d["rel_pos"][610][t_h4])),
        abs(float(state["sym_osc"][987][t_h4]) + float(st_d["sym_osc"][987][t_h4])),
        abs(float(state["bb"][144]["afs"][t_h4]) + float(st_d["bb"][144]["afs"][t_h4])),
        abs(float(state["bb"][144]["stoch_d"][t_h4]) + float(st_d["bb"][144]["stoch_d"][t_h4])),
        abs(float(state["bb"][144]["pos_hi"][t_h4]) + float(st_d["bb"][144]["pos_lo"][t_h4])),
        abs(float(state["osc_mean_raw"][t_h4]) + float(st_d["osc_mean_raw"][t_h4])),
    )
    sl_chk = slice(9000, t_h4)
    mm_front = int(np.sum(state["bear_front_scale"][sl_chk] != st_d["bull_front_scale"][sl_chk]) + np.sum(state["bull_front_scale"][sl_chk] != st_d["bear_front_scale"][sl_chk]))
    mm_hbb = int(np.sum(hbb["hbb_slam_dir"][sl_chk] + hbb_d["hbb_slam_dir"][sl_chk] != 0))

    # Dual 1m replay check
    m_sl = (ts_1m_sec >= int(ts_4h_close[t_h4])) & (ts_1m_sec <= int(ts_4h_close[t_h4 + 10]))
    t_ms, o_ms = ts_1m_sec[m_sl], o_1m[m_sl]
    o_md = np.exp(2.0 * lp0 - np.log(o_ms))
    tl = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "long", "p_ent": float(o_ms[0]), "p_ex": float(o_ms[-1]), "weight": 0.40, "gross_ret": (float(o_ms[-1]) - float(o_ms[0])) / float(o_ms[0])}
    ts = {"entry_sec": int(t_ms[0]), "exit_sec": int(t_ms[-1]), "side": "short", "p_ent": float(o_md[0]), "p_ex": float(o_md[-1]), "weight": 0.40, "gross_ret": (float(o_md[0]) - float(o_md[-1])) / float(o_md[0])}
    sn_syn = [{"h_close_sec": int(t_ms[120]), "h4_idx": 0, "sigma_k": 0.01, "lc_h": math.log(float(o_ms[0])) + 0.025, "opp_front_scale": 610, "opp_hbb_slam": True}]
    snd_syn = [{"h_close_sec": int(t_ms[120]), "h4_idx": 0, "sigma_k": 0.01, "lc_h": 2.0 * lp0 - (math.log(float(o_ms[0])) + 0.025), "opp_front_scale": 610, "opp_hbb_slam": True}]
    rl = replay_1m_cs39_partial_lock(tl, 0, sn_syn, t_ms, o_ms, mode="both", front_scale_thr=377, lock_frac=0.50)
    rs_d = replay_1m_cs39_partial_lock(ts, 0, snd_syn, t_ms, o_md, mode="both", front_scale_thr=377, lock_frac=0.50)
    dual_rp_mm = int(len(rl) != len(rs_d) or any(a["exit_sec"] != b["exit_sec"] or a["exit_tag"] != b["exit_tag"] for a, b in zip(rl, rs_d)))
    dual_rp_err = max(abs(math.log(a["p_ex"]) + math.log(b["p_ex"]) - 2.0 * lp0) for a, b in zip(rl, rs_d))

    # Grid A (M1: front_thr x damp)
    ft_g = (144, 233, 377, 610)
    dm_g = (0.55, 0.65, 0.75, 0.85)
    grid_a, ga_win = [], 0
    for ft in ft_g:
        for dm in dm_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(tb_v4, meta_v4, c_snaps_v4, kind="damp", front_thr=ft, damp=dm), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: ga_win += 1
            grid_a.append({"front_thr": ft, "damp": dm, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "beat_both": ok})

    # Grid B (M2: front_thr x lock_frac)
    lf_g = (0.35, 0.50, 0.65, 0.80)
    grid_b, gb_win = [], 0
    for ft in ft_g:
        for lf in lf_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(tb_v4, meta_v4, c_snaps_v4, kind="cascade", front_thr=ft, lock_frac=lf), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: gb_win += 1
            grid_b.append({"front_thr": ft, "lock_frac": lf, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "beat_both": ok})

    # Grid C (M3: flat_thr x lock_frac)
    fl_g = (0.15, 0.25, 0.35, 0.45)
    grid_c, gc_win = [], 0
    for fl in fl_g:
        hbb_fl = detect_hbb_slam(state, flat_thr=fl, vel_thr=1.25)
        for lf in lf_g:
            rs = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(tb_v4, meta_v4, c_snaps_v4, kind="hbb", lock_frac=lf, hbb_dir_arr=hbb_fl["hbb_slam_dir"]), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
            ok = (rs["calmar"] > ev_v4["calmar"]) and (rs["b26_calmar"] > ev_v4["b26_calmar"]) and (rs["pos_blocks_of_6"] == 6)
            if ok: gc_win += 1
            grid_c.append({"flat_thr": fl, "lock_frac": lf, "calmar": rs["calmar"], "b26_calmar": rs["b26_calmar"], "tot40": rs["tot40"], "pf40": rs["pf40"], "beat_both": ok})

    # Grid D (M5 standalone HBB_Slam_Plus_Osc 7d: flat_thr x vel_thr)
    vl_g = (0.75, 1.00, 1.25, 1.50)
    grid_d, gd_pos = [], 0
    for fl in fl_g:
        for vl in vl_g:
            hb_fv = detect_hbb_slam(state, flat_thr=fl, vel_thr=vl)
            ev_fv = _eval_event_reversals(state["lc"], blk_4h, hb_fv["bull_osc"], hb_fv["bear_osc"], horizons=(42,))
            h42 = ev_fv.get("h42", {})
            n40_v = float(h42.get("net40_pct", -99.0))
            ok = (ev_fv["n"] >= 15 and n40_v > 0.0 and (h42.get("conf_net40_pct") is None or float(h42.get("conf_net40_pct")) > 0.0))
            if ok: gd_pos += 1
            grid_d.append({"flat_thr": fl, "vel_thr": vl, "n": ev_fv["n"], "net40_pct": h42.get("net40_pct"), "pf40": h42.get("pf40"), "conf_net40_pct": h42.get("conf_net40_pct"), "beat": ok})

    print(f"  Grid A (M1): {ga_win}/16 | Grid B (M2): {gb_win}/16 | Grid C (M3): {gc_win}/16 | Grid D (M5): {gd_pos}/16")

    # Zero-32f transfer
    p0_res = {"P0_CS35_V4_Baseline": ev_p0_v4}
    for vn, kw in (
        ("P0_M1_CascadeFront_Damp", dict(kind="damp", front_thr=377, damp=0.65, osc_thr=0.25)),
        ("P0_M2_CascadeFront_Lock", dict(kind="cascade", front_thr=377, lock_frac=0.50)),
        ("P0_M3_HBB_Slam_Lock", dict(kind="hbb", lock_frac=0.50, hbb_dir_arr=hbb["hbb_slam_dir"])),
        ("P0_M4_Casc_Plus_HBB_Lock", dict(kind="both", front_thr=377, lock_frac=0.50, hbb_dir_arr=hbb["hbb_slam_dir"])),
    ):
        p0_res[vn] = exp248._eval_portfolio_1m_parent_safe(_run_m_variant(tb_p0_v4, meta_p0, c_snaps_p0, **kw), ts_1m_sec, c_1m, df_1d_core.index, i_b2_1m)
        r = p0_res[vn]
        print(f"  {vn:27s}: PF={r['pf40']:.2f} Tot={r['tot40']:+.2f}% Cal={r['calmar']:.2f} B26Cal={r['b26_calmar']:.2f} Blk={r['pos_blocks_of_6']}/6")

    # ==========================================================================
    # [6/6] Plots & metrics.json
    # ==========================================================================
    print("[6/6] Generating 3 plots and saving metrics.json...")
    _plot_case_map(state, hbb, PLOTS_DIR / "obs_cs39_h1_mtf_cascade_case_maps.png")

    # Plot 2: Law 1, Law 2, Law 3
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1))
    xp = np.arange(len(law1_rows))
    axes[0].bar(xp - 0.19, [r["p_flip_opp"] or 0.0 for r in law1_rows], 0.36, label="子反転中 (親は未到達)", color="#d64550")
    axes[0].bar(xp + 0.19, [r["p_flip_al"] or 0.0 for r in law1_rows], 0.36, label="子順行中 (親は未到達)", color="#1f9d6b")
    axes[0].set_xticks(xp); axes[0].set_xticklabels([r["pair"] for r in law1_rows], rotation=40, ha="right", fontsize=6.5)
    axes[0].set_ylabel("親の傾き反転確率 (%)"); axes[0].set_ylim(0, 105)
    axes[0].set_title("Law 1: 親未到達時の子→親反転伝播", fontweight="bold")
    axes[0].legend(fontsize=6.8, loc="upper left"); axes[0].grid(axis="y", alpha=0.25)

    l2_keys = ["Sloping_BB_Break", "Horizontal_BB_Quiet", "Horizontal_BB_Slam", "HBB_Slam_Plus_Osc", "HBB_Slam_Osc_Parent"]
    l2_lbls = ["傾きBB\n突破", "水平BB\n静穏接触", "水平BB\n激突", "水平激突\n+Osc枯渇", "水平激突\n+Osc+親支持"]
    xl = np.arange(len(l2_keys))
    n40_vals = [law2_json[k].get("h42", {}).get("net40_pct", 0.0) or 0.0 for k in l2_keys]
    l2_cols = ["#1f9d6b" if v > 0 else "#d64550" for v in n40_vals]
    b2 = axes[1].bar(xl, n40_vals, 0.56, color=l2_cols, alpha=0.9)
    axes[1].axhline(0.0, color="#111827", lw=0.9)
    for bi, v, k in zip(b2, n40_vals, l2_keys):
        nn = law2_json[k]["n"]
        axes[1].text(bi.get_x() + bi.get_width() / 2.0, v + (0.08 if v >= 0 else -0.18), f"{v:+.2f}%\n(n={nn})", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.4)
    axes[1].set_xticks(xl); axes[1].set_xticklabels(l2_lbls, fontsize=6.9)
    axes[1].set_ylabel("7日後反転 Net40 (%)"); axes[1].set_title("Law 2: 水平BB激突 × AFS/Stoch_d 7d反転", fontweight="bold")
    axes[1].set_ylim(min(-1.0, min(n40_vals) - 0.6), max(1.0, max(n40_vals) + 0.7))
    axes[1].grid(axis="y", alpha=0.25)

    fk = ["OPP_FRONT_LT377", "OPP_FRONT_GE377"]
    flb = [f"逆フロント<377\n(n={law3_cohorts[fk[0]]['n']})", f"逆フロント>=377\n(n={law3_cohorts[fk[1]]['n']})"]
    b3 = axes[2].bar([0, 1], [law3_cohorts[k]["pf40"] for k in fk], 0.48, color=["#1f9d6b", "#d64550"], alpha=0.9)
    for bi, k in zip(b3, fk):
        v = law3_cohorts[k]["pf40"]
        axes[2].text(bi.get_x() + bi.get_width() / 2.0, v + 0.12, f"PF {v:.2f}\n({law3_cohorts[k]['sum_net40']:+.1f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(flb)
    axes[2].set_ylabel("PF40"); axes[2].set_ylim(0, max(law3_cohorts[k]["pf40"] for k in fk) * 1.28)
    axes[2].set_title("Law 3: 反転伝播フロント別トレード成績", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("CS-39 H1: 子→親反転伝播・水平BB激突反発・フロント分離の定量検証", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "obs_cs39_h1_laws_propagation_and_hbb.png")
    plt.close(fig)

    # Plot 3: H2 Portfolios + Grid A..D
    fig = plt.figure(figsize=(17.6, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    sk = ["CS35_V4_Baseline", "CS39_M1_CascadeFront_Damp", "CS39_M2_CascadeFront_Lock",
          "CS39_M3_HBB_Slam_Lock", "CS39_M4_Casc_Plus_HBB_Lock", "CS35_V6_Baseline",
          "CS39_M6_BestM_Plus_V6", "CS37_E5a_Baseline", "CS39_M7_BestM_Plus_E5a"]
    sl_n = ["V4(基準)", "M1 伝播減額", "M2 伝播利確", "M3 水平BB利確", "M4 伝播+HBB", "V6(基準)", "M6 BestM+V6", "E5a(基準)", "M7 BestM+E5a"]
    xt = np.arange(len(sk))
    ax_top.bar(xt - 0.19, [h2_res[k]["calmar"] for k in sk], 0.36, label="Full Calmar", color="#2b6cb0")
    ax_top.bar(xt + 0.19, [h2_res[k]["b26_calmar"] for k in sk], 0.36, label="B26 Calmar", color="#1f9d6b")
    for xi, k in zip(xt, sk):
        ax_top.text(xi - 0.19, h2_res[k]["calmar"] + 0.12, f"{h2_res[k]['calmar']:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax_top.text(xi + 0.19, h2_res[k]["b26_calmar"] + 0.12, f"{h2_res[k]['b26_calmar']:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax_top.set_xticks(xt); ax_top.set_xticklabels(sl_n, fontsize=7.6)
    ax_top.set_ylim(0, max(max(h2_res[k]["calmar"], h2_res[k]["b26_calmar"]) for k in sk) * 1.18)
    ax_top.set_ylabel("Calmar Ratio"); ax_top.set_title("H2: 1m MTM ポートフォリオ介入比較 (Full / B26 Calmar)", fontweight="bold")
    ax_top.legend(fontsize=7.6, loc="upper left", ncol=2); ax_top.grid(axis="y", alpha=0.25)

    def _draw_hm(ax, rows, x_lbls, y_lbls, xl, yl, ttl, val_key="calmar", flag_key="beat_both", fmt="{:.2f}"):
        mat = np.array([[float(c[val_key]) if c[val_key] is not None else -1.0 for c in rows[i * 4:(i + 1) * 4]] for i in range(4)])
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        span = max(vmax - vmin, 1e-8)
        cmap = "YlGn" if val_key == "calmar" else "RdYlGn"
        ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4)); ax.set_xticklabels(x_lbls, fontsize=6.8)
        ax.set_yticks(range(4)); ax.set_yticklabels(y_lbls, fontsize=6.8)
        ax.set_xlabel(xl, fontsize=7.2); ax.set_ylabel(yl, fontsize=7.2)
        ax.set_title(ttl, fontweight="bold", fontsize=8.3)
        for i in range(4):
            for j in range(4):
                c = rows[i * 4 + j]
                vv = mat[i, j]
                tcol = "#ffffff" if ((vv - vmin) / span) >= 0.60 else "#1a202c"
                sub = f"B26:{c['b26_calmar']:.2f}" if val_key == "calmar" else f"n={c['n']}"
                ax.text(j, i, f"{fmt.format(vv)}\n{sub}{'★' if c[flag_key] else ''}", ha="center", va="center", fontsize=6.3, color=tcol, fontweight="bold" if c[flag_key] else "normal")

    _draw_hm(fig.add_subplot(gs[1, 0]), grid_a, [f"{d:.2f}" for d in dm_g], [str(f) for f in ft_g], "減額倍率", "front_thr", f"Grid A (M1): {ga_win}/16")
    _draw_hm(fig.add_subplot(gs[1, 1]), grid_b, [f"{f:.2f}" for f in lf_g], [str(f) for f in ft_g], "利確率", "front_thr", f"Grid B (M2): {gb_win}/16")
    _draw_hm(fig.add_subplot(gs[1, 2]), grid_c, [f"{f:.2f}" for f in lf_g], [f"{x:.2f}" for x in fl_g], "利確率", "flat_thr", f"Grid C (M3): {gc_win}/16")
    _draw_hm(fig.add_subplot(gs[1, 3]), grid_d, [f"{v:.2f}" for v in vl_g], [f"{x:.2f}" for x in fl_g], "vel_thr", "flat_thr", f"Grid D (M5 7d): {gd_pos}/16", val_key="net40_pct", flag_key="beat", fmt="{:+.2f}%")

    fig.suptitle("CS-39 H2/H3: ポートフォリオ効果と 4×4 感度プラトー (基準 V4: Cal 7.71 / B26Cal 5.85)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOTS_DIR / "obs_cs39_h2_h3_portfolios_and_plateaus.png")
    plt.close(fig)

    metrics = {
        "experiment_id": "270-cs39-mtf-cascade-osc-hbb-audit",
        "issue": 270,
        "holdout_max_utc": str(df_1h.index.max()),
        "h4_bars": len(df_4h),
        "invariants": {
            "causality_max_diff": float(caus_err),
            "dual_feat_err": float(dual_feat_err),
            "dual_front_mismatches": mm_front,
            "dual_hbb_mismatches": mm_hbb,
            "dual_replay_log_err": float(dual_rp_err),
            "dual_replay_discrete_mismatches": int(dual_rp_mm),
        },
        "h1_focal_snapshots": focal_snaps,
        "h1_law1_propagation": law1_rows,
        "h1_law2_hbb_reversals": law2_json,
        "h1_law2_missed_capture": law2_missed,
        "h1_law3_cohorts": law3_cohorts,
        "h2_portfolios": h2_res,
        "best_m_name": best_m_name,
        "h2_m5_blend_with_v4": m5_blend,
        "h3_grid_a_wins_of_16": ga_win,
        "h3_grid_a": grid_a,
        "h3_grid_b_wins_of_16": gb_win,
        "h3_grid_b": grid_b,
        "h3_grid_c_wins_of_16": gc_win,
        "h3_grid_c": grid_c,
        "h3_grid_d_wins_of_16": gd_pos,
        "h3_grid_d": grid_d,
        "h3_p0_transfer": p0_res,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(_clean_json(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE CS-39 in {metrics['elapsed_s']}s | inv={metrics['invariants']} | GA={ga_win}/16 GB={gb_win}/16 GC={gc_win}/16 GD={gd_pos}/16")


if __name__ == "__main__":
    main()
