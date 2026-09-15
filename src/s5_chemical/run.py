"""S5 chemical stage runner.

Builds the parcellated serotonin (5-HT1a/5-HT2a) field, then runs the
perturbation unit check: apply a +50% serotonin-field perturbation to a
dynamics model whose per-unit gains are modulated by the field and measure
the activity change.

Dynamics model: if a usable S4 dynamics-operator checkpoint exists under
checkpoints/s4/ it is preferred; otherwise a local surrogate is used — a
stochastic E/I rate network with one unit per Schaefer-200 parcel whose
per-unit input gains are modulated by the serotonin modulation prior.

Metrics (thresholds.yaml::s5_chemical):
  frac_units_changed  >= 0.10   (|delta activity| > 1 std of baseline noise)
  mean_signed_effect  sign must match the 5-HT1a-dominated inhibitory prior
  sign_consistent     bool
"""
import sys

sys.path.insert(0, "/data4/ex-cc/human-brain")

from pathlib import Path

import numpy as np

from src.common.io import thresholds, write_metrics, exit_for
from src.s5_chemical.fields import (
    PROVENANCE,
    load_serotonin_field,
    modulation_vector,
    perturb_field,
)

ROOT = Path(__file__).resolve().parents[2]
S4_DIR = ROOT / "checkpoints" / "s4"
S5_CKPT = ROOT / "checkpoints" / "s5" / "surrogate_ei.npz"
DELTA = 0.5  # +50% serotonin-field perturbation
SEED = 20260914

N_UNITS = 200          # one unit per Schaefer parcel
E_FRAC = 0.8           # excitatory fraction
TAU = 10.0             # ms
DT = 1.0               # ms
T_STEPS = 2000         # simulation length per realization
BURN_IN = 500          # discarded transient
NOISE_SIGMA = 0.15     # stochastic drive
MOD_GAIN = 0.6         # coupling strength of 5-HT modulation to unit gain
N_BASELINE_RUNS = 8    # noise realizations for the baseline-noise std


def try_load_s4_operator():
    """Return a callable r_next = op(r) if a usable S4 checkpoint exists.

    Expected (documented) checkpoint format: checkpoints/s4/dynamics_operator.pt
    holding a torch nn.Module (or state_dict for torch.nn.Linear) that maps an
    activity vector to the next-step activity. Anything else -> None (surrogate).
    """
    ckpt = S4_DIR / "dynamics_operator.pt"
    if not ckpt.exists():
        return None
    try:
        import torch

        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.nn.Module):
            obj.eval()
            return lambda r: obj(torch.as_tensor(r, dtype=torch.float32)).detach().numpy()
        if isinstance(obj, dict) and "weight" in obj:
            lin = torch.nn.Linear(*obj["weight"].shape[::-1])
            lin.load_state_dict(obj)
            lin.eval()
            return lambda r: lin(torch.as_tensor(r, dtype=torch.float32)).detach().numpy()
    except Exception as e:  # checkpoint unusable -> surrogate
        print(f"[s5_chemical] S4 checkpoint found but unusable ({e!r}); using surrogate")
        return None
    return None


def build_surrogate_network(mod, rng):
    """Stochastic E/I rate network (Wilson-Cowan style) with 5-HT gain modulation.

    W is a random recurrent matrix with Dale-style signed columns scaled to a
    stable spectral radius. Per-unit input gain g_i = 1 + MOD_GAIN * mod_i,
    where mod_i is the serotonin modulation prior.
    """
    n = N_UNITS
    if S5_CKPT.exists():
        w = np.load(S5_CKPT)["w"]
    else:
        n_e = int(E_FRAC * n)
        w = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, n))
        w[:, n_e:] *= -1.0                      # inhibitory columns (Dale)
        w *= 0.9 / np.abs(np.linalg.eigvals(w)).max()  # spectral radius < 1
        S5_CKPT.parent.mkdir(parents=True, exist_ok=True)
        np.savez(S5_CKPT, w=w, seed=SEED)
    gains = 1.0 + MOD_GAIN * mod
    return w, gains


def simulate(w, gains, rng, n_steps=T_STEPS):
    """Euler-integrate tau dr/dt = -r + tanh(g * (W r + I0) + noise)."""
    n = w.shape[0]
    r = rng.uniform(0.0, 0.1, size=n)
    out = np.zeros((n_steps - BURN_IN, n))
    i0 = 0.5
    for t in range(n_steps):
        drive = gains * (w @ r + i0) + rng.normal(0.0, NOISE_SIGMA, size=n)
        r = r + DT / TAU * (-r + np.tanh(drive))
        if t >= BURN_IN:
            out[t - BURN_IN] = r
    return out.mean(axis=0)


def perturbation_check(field_dict):
    mod_base = modulation_vector(field_dict)
    prior_sign = np.sign(mod_base.mean())  # 5-HT1a-dominated prior: negative

    op = try_load_s4_operator()
    model = "s4_operator" if op is not None else "surrogate_ei_rate_network"

    rng = np.random.default_rng(SEED)
    w, gains_base = build_surrogate_network(mod_base, rng)

    # baseline noise std per unit: independent noise realizations, same model
    base_runs = []
    for k in range(N_BASELINE_RUNS):
        base_runs.append(simulate(w, gains_base, np.random.default_rng(SEED + 100 + k)))
    base_runs = np.asarray(base_runs)
    base_mean = base_runs.mean(axis=0)
    noise_std = base_runs.std(axis=0)

    # perturbed field -> perturbed modulation -> perturbed gains
    mod_pert = modulation_vector(perturb_field(field_dict, DELTA))
    gains_pert = 1.0 + MOD_GAIN * mod_pert
    if op is not None:
        # apply the S4 operator to gain-scaled drives (lightweight conditioning)
        pert_mean = op(gains_pert * base_mean)
        base_ref = op(gains_base * base_mean)
    else:
        pert_mean = simulate(w, gains_pert, np.random.default_rng(SEED + 999))
        base_ref = simulate(w, gains_base, np.random.default_rng(SEED + 999))

    delta_act = pert_mean - base_ref
    changed = np.abs(delta_act) > noise_std
    metrics = {
        "frac_units_changed": float(changed.mean()),
        "mean_signed_effect": float(delta_act.mean()),
        "sign_consistent": bool(np.sign(delta_act.mean()) == prior_sign),
    }
    extra = {
        "model": model,
        "prior_mean_modulation": float(mod_base.mean()),
        "delta_perturbation": DELTA,
        "n_units": N_UNITS,
        "baseline_noise_std_mean": float(noise_std.mean()),
    }
    return metrics, extra


def main():
    thr = thresholds()["s5_chemical"]
    field = load_serotonin_field()
    metrics, extra = perturbation_check(field)
    passed = (
        metrics["frac_units_changed"] >= thr["perturbation_min_frac_changed"]
        and metrics["sign_consistent"]
    )
    write_metrics("s5_chemical", metrics, passed, PROVENANCE, extra=extra)
    exit_for(passed)


if __name__ == "__main__":
    main()
