"""Render the FULL 3D brain: the generative field evaluated densely through
the real BigBrain volume.

For every sampled voxel of the BigBrain classified volume (400um), build the
13-d conditioning vector (canonical laminar profile + z-scored log cell
fraction, the documented part-1 bridge) and evaluate the conditioned S3
model's predicted cell density (CondEmpirical kernel prediction). The result
is the model's microstructure prediction as ONE continuous 3D object:
fig8_full_brain.png (slice projections) + full_brain.html (3D interactive).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

VIZ = ROOT / "report" / "viz"
CLS = ROOT / "data" / "raw" / "s6" / "full_cls_400um_2009b_sym.nii.gz"
SEED = 20260914


def build_density_volume():
    import nibabel as nib
    from scipy import ndimage

    from src.s3_micro import prepare_data
    from src.s6_field import h01_conditioning, cond_model, bigbrain_table

    img = nib.load(str(CLS))
    vol = np.asarray(img.dataobj)
    # verified label semantics: 1 = background (bbox corners are all 1, no
    # zero voxels), 2 = cell bodies (dominant at cortical centroids)
    tissue = vol > 1
    frac = ndimage.gaussian_filter((vol == 2).astype(np.float32), sigma=2.0)
    frac = frac / frac[tissue].max() * 0.45  # onto the parcel-fraction scale

    # part-1 bridge statistics (Schaefer parcel fractions)
    table, _ = bigbrain_table.load()
    fracs = np.asarray(table["cell_fraction"])
    mu = np.log10(fracs).mean()
    sd = np.log10(fracs).std() + 1e-9

    # conditioned empirical model (H01 train crops)
    data = prepare_data.load_crops()
    train_crops = list(data["train"])
    cond = h01_conditioning.load(data)
    emp = cond_model.CondEmpirical(train_crops, cond["train_cond"])
    prof = emp.cond[:, 7:].mean(0).astype(np.float32)  # canonical profile
    onehot = np.zeros(6, np.float32)
    onehot[int(np.argmax(prof))] = 1.0

    # sample tissue voxels on a grid (stride 4 = 1.6mm)
    idx = np.argwhere(tissue[::4, ::4, ::4])
    coords = idx * 4
    f = np.clip(frac[tuple(coords.T)], 1e-4, None)
    z = (np.log10(f) - mu) / sd
    conds = np.concatenate([
        np.tile(onehot, (len(z), 1)), z[:, None].astype(np.float32),
        np.tile(prof, (len(z), 1))], axis=1)

    # vectorized kernel prediction (chunked): same math as
    # CondEmpirical.predict_density but for 100k+ points at once
    W = cond_model.FEAT_W
    K = cond_model.K
    train_cond = emp.cond  # (n_train, 13)
    dens = np.empty(len(conds), np.float32)
    for s in range(0, len(conds), 20000):
        c = conds[s:s + 20000]
        d = np.sqrt(((c[:, None, :] - train_cond[None, :, :]) ** 2
                     * (W ** 2)).sum(-1))  # (B, n_train)
        nn = np.argpartition(d, K, axis=1)[:, :K]
        dd = np.take_along_axis(d, nn, 1)
        w = 1.0 / (dd + 1e-3)
        w /= w.sum(1, keepdims=True)
        dens[s:s + 20000] = (emp.densities[nn] * w).sum(1)
        print(f"[full] {min(s + 20000, len(conds))}/{len(conds)}", flush=True)
    print(f"[full] {len(dens)} voxels, density range "
          f"{dens.min():.4f}..{dens.max():.4f} cells/um^3", flush=True)

    # MNI mm coordinates for rendering
    xyz = (img.affine @ np.concatenate(
        [coords, np.ones((len(coords), 1))], 1).T).T[:, :3]
    out = VIZ / "full_brain_density.npz"
    np.savez(out, xyz=xyz, dens=dens, shape=vol.shape, affine=img.affine)
    return xyz, dens, vol.shape, img.affine


def render_png(xyz, dens, shape, affine):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    # mid-plane slices (+-3mm), mean density per pixel
    mids = [np.median(xyz[:, d]) for d in range(3)]
    planes = [((0, 1), 2, "axial"), ((0, 2), 1, "coronal"),
              ((1, 2), 0, "sagittal")]
    for ax, (dims, depth_dim, name) in zip(axes, planes):
        sel = np.abs(xyz[:, depth_dim] - mids[depth_dim]) < 3.0
        xi = ((xyz[sel, dims[0]] + 90) / 0.45).astype(int)
        yi = ((xyz[sel, dims[1]] + 110) / 0.55).astype(int)
        ok = (xi >= 0) & (xi < 400) & (yi >= 0) & (yi < 400)
        xi, yi = xi[ok], yi[ok]
        d = np.log10(dens[sel][ok])
        cnt, _, _ = np.histogram2d(yi, xi, bins=[400, 400], range=[[0, 400], [0, 400]])
        tot, _, _ = np.histogram2d(yi, xi, bins=[400, 400], range=[[0, 400], [0, 400]], weights=d)
        a = np.ma.masked_where(cnt == 0, tot / np.maximum(cnt, 1))
        im = ax.imshow(a, cmap="inferno", origin="lower",
                       vmin=np.percentile(d, 2), vmax=np.percentile(d, 98))
        fig.colorbar(im, ax=ax, shrink=0.7, label="log10 cells/µm³")
        ax.set_title(f"{name} mid-slice (±3 mm)")
        ax.set_axis_off()
    fig.suptitle("Predicted microstructure density — generative field "
                 "evaluated at every voxel of the BigBrain volume "
                 "(log10 cells/µm³)", fontsize=12)
    fig.tight_layout()
    fig.savefig(VIZ / "fig8_full_brain.png", dpi=140, facecolor="black")
    plt.close(fig)


def render_html(xyz, dens):
    import plotly.graph_objects as go

    rng = np.random.default_rng(SEED)
    keep = rng.choice(len(dens), min(60000, len(dens)), replace=False)
    fig = go.Figure(go.Scatter3d(
        x=xyz[keep, 0], y=xyz[keep, 1], z=xyz[keep, 2], mode="markers",
        marker=dict(size=1.5, color=np.log10(dens[keep]),
                    colorscale="Inferno", opacity=0.35,
                    colorbar=dict(title="log10 cells/µm³")),
        hoverinfo="skip"))
    fig.update_layout(
        title="Full 3D brain — generative microstructure field evaluated "
              "through the BigBrain volume (60k sampled voxels shown)",
        scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)",
                   zaxis_title="z (mm)", aspectmode="data"),
        width=1100, height=850, template="plotly_dark")
    fig.write_html(str(VIZ / "full_brain.html"))


if __name__ == "__main__":
    VIZ.mkdir(parents=True, exist_ok=True)
    cache = VIZ / "full_brain_density.npz"
    if cache.exists():
        d = np.load(cache)
        xyz, dens, shape, affine = d["xyz"], d["dens"], d["shape"], d["affine"]
    else:
        xyz, dens, shape, affine = build_density_volume()
    render_png(xyz, dens, shape, affine)
    render_html(xyz, dens)
    print(f"[full] written: {VIZ}/fig8_full_brain.png, full_brain.html")
