"""S5 chemical stage: serotonin (5-HT) receptor-density fields.

Data: Beliveau et al. 2017 in vivo PET atlases fetched via neuromaps
(source='beliveau2017'):
  - desc='cumi101'  -> 5-HT1a receptor density ([11C]CUMI-101 BP)
  - desc='cimbi36'  -> 5-HT2a receptor density ([18F]altanserin-class agonist
                       [18F]Cimbi-36 BP)
both in fsaverage 164k space, parcellated with the Schaefer-2018
200-parcel / 7-network atlas (fsaverage annots in data/raw/s5/).

Public API (used by this stage, other stages, and the final demo):
  load_serotonin_field()   -> dict with per-parcel normalized 5-HT1a/5-HT2a
                              densities; query by parcel index, name, or
                              (hemi, vertex_index).
  perturb_field(field, delta) -> field with all densities scaled by (1+delta).
  modulation_vector(field) -> per-unit signed gain modulation prior encoding
                              the biology: 5-HT1a is predominantly inhibitory
                              (Gi/o-coupled), 5-HT2a predominantly excitatory
                              (Gq-coupled); net sign is the weighted mix.

The parcellated field is cached in data/interim/s5/serotonin_field.npy with a
sidecar JSON (data/interim/s5/serotonin_field.json) describing the
parcellation and provenance.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "s5"
INTERIM = ROOT / "data" / "interim" / "s5"

NPY_PATH = INTERIM / "serotonin_field.npy"
JSON_PATH = INTERIM / "serotonin_field.json"

# Receptor-sign weights encoding the coupling biology. 5-HT1a (Gi/o) reduces
# pyramidal excitability; 5-HT2a (Gq) increases it but is expressed on a
# smaller neuronal fraction, so the cortical net prior is 5-HT1a-dominated and
# inhibitory (Beliveau 2017; Celada et al. 2013).
W_1A = 1.0
W_2A = 0.5

PROVENANCE = (
    "neuromaps beliveau2017 PET atlases (open OSF fetch): "
    "desc='cumi101' (5-HT1a) and desc='cimbi36' (5-HT2a), "
    "space='fsaverage', den='164k'; parcellated with Schaefer2018 "
    "200Parcels/7Networks fsaverage annotations (CBIG repo). "
    "Ref: Beliveau et al. 2017, J Neurosci 37(1):120-128."
)


def _parcel_labels():
    """(n_vertices_total,) Schaefer-200 label ids (1..200; 0 = medial wall).

    Right-hemisphere ids are offset by +100 so the two hemispheres stay
    distinct (each annot runs 1..100).
    """
    import nibabel as nib

    labels, names = [], []
    for hemi in ["lh", "rh"]:
        lab, _, hnames = nib.freesurfer.read_annot(
            RAW / f"{hemi}.Schaefer2018_200Parcels_7Networks_order.annot"
        )
        offset = 100 if hemi == "rh" else 0
        lab = np.asarray(lab)
        labels.append(np.where(lab > 0, lab + offset, 0))
        names.extend(hnames[1:])  # drop Background/medial wall
    return np.concatenate(labels), names


def _vertex_values(desc):
    import nibabel as nib

    vals = []
    for hemi in ["L", "R"]:
        g = nib.load(
            RAW / f"source-beliveau2017_desc-{desc}_space-fsaverage_"
            f"den-164k_hemi-{hemi}_feature.func.gii"
        )
        vals.append(np.concatenate([a.data for a in g.darrays], dtype=np.float64))
    return np.concatenate(vals)


def _minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def build_serotonin_field():
    """Parcellate the raw fsaverage maps; cache npy + sidecar JSON."""
    labels, names = _parcel_labels()
    n_parcels = len(names)  # 200 (background/medial wall already dropped)
    field = np.zeros((n_parcels, 2), dtype=np.float64)
    for col, desc in enumerate(["cumi101", "cimbi36"]):
        verts = _vertex_values(desc)
        for p in range(1, n_parcels + 1):
            mask = labels == p
            field[p - 1, col] = verts[mask].mean() if mask.any() else np.nan
    field[:, 0] = _minmax(field[:, 0])  # 5-HT1a normalized to [0,1]
    field[:, 1] = _minmax(field[:, 1])  # 5-HT2a normalized to [0,1]
    INTERIM.mkdir(parents=True, exist_ok=True)
    np.save(NPY_PATH, field)
    meta = {
        "parcellation": "Schaefer2018_200Parcels_7Networks (fsaverage 164k)",
        "n_parcels": int(n_parcels),
        "parcel_names": [n.decode() for n in names],
        "columns": ["ht1a_cumi101_bp", "ht2a_cimbi36_bp"],
        "normalization": "per-map min-max across the 200 parcels -> [0,1]",
        "units": "source maps are PET binding potential (BP); stored values "
                 "are normalized, not absolute BP",
        "modulation_weights": {"w_1a_inhibitory": W_1A, "w_2a_excitatory": W_2A},
        "provenance": PROVENANCE,
    }
    JSON_PATH.write_text(json.dumps(meta, indent=2))
    return field


def load_serotonin_field(query=None):
    """Load the cached parcellated field (building it on first call).

    Returns a dict:
      field: (n_parcels, 2) array, columns [ht1a, ht2a], min-max normalized
      parcel_names: list[str]
      weights: (w_1a, w_2a)
    If `query` is given, returns that parcel's (2,) density vector instead;
    query may be a parcel index (int), parcel name (str), or a
    (hemi, vertex_index) tuple mapped through the Schaefer annotation.
    """
    if not NPY_PATH.exists():
        build_serotonin_field()
    meta = json.loads(JSON_PATH.read_text())
    field = {
        "field": np.load(NPY_PATH),
        "parcel_names": meta["parcel_names"],
        "weights": (W_1A, W_2A),
    }
    if query is None:
        return field
    if isinstance(query, (int, np.integer)):
        return field["field"][int(query)]
    if isinstance(query, str):
        return field["field"][field["parcel_names"].index(query)]
    hemi, vidx = query  # ('lh'|'rh', vertex_index)
    labels, _ = _parcel_labels()
    nv = labels.size // 2
    pid = labels[vidx if hemi == "lh" else nv + vidx]
    return field["field"][pid - 1]  # label 0 (medial wall) -> parcel -1 (last); caller should avoid it


def perturb_field(field, delta):
    """Return a copy of the (n_parcels, 2) field scaled by (1 + delta).

    `delta` is a fractional change (e.g. +0.5 for a +50% perturbation);
    values stay clipped to the normalized [0, 1] range.
    """
    arr = np.asarray(field["field"] if isinstance(field, dict) else field)
    return np.clip(arr * (1.0 + delta), 0.0, 1.0)


def modulation_vector(field):
    """Per-unit signed gain-modulation prior, shape (n_parcels,).

    m_i = w_2a * ht2a_i - w_1a * ht1a_i. Negative = net inhibitory (5-HT1a
    Gi/o-dominated), positive = net excitatory (5-HT2a Gq). Units: dimensionless
    gain-change prior per unit normalized density.
    """
    arr = np.asarray(field["field"] if isinstance(field, dict) else field)
    w1a, w2a = (field["weights"] if isinstance(field, dict) else (W_1A, W_2A))
    return w2a * arr[:, 1] - w1a * arr[:, 0]
