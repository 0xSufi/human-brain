"""Unit-check statistics: histogram intersection and radial power-spectrum
correlation between generated and held-out real cortical patches."""
import numpy as np


def _hists(x, bins=64):
    h = np.stack([np.histogram(p, bins=bins, range=(0, 1), density=True)[0] for p in x])
    h /= h.sum(axis=1, keepdims=True) + 1e-12
    return h


def hist_intersection(gen, real):
    """Pooled histogram intersection plus mean best-match (per generated patch)."""
    hg, hr = _hists(gen), _hists(real)
    pooled = float(np.minimum(hg.mean(0), hr.mean(0)).sum())
    inter = np.minimum(hg[:, None, :], hr[None, :, :]).sum(-1)
    best = float(inter.max(axis=1).mean())
    return pooled, best


def _radial_spectrum(p):
    f = np.abs(np.fft.fftn(p - p.mean()))
    f = np.fft.fftshift(f) ** 2
    c = np.array(p.shape) // 2
    r = np.sqrt(sum(np.indices(p.shape)[i] ** 2 for i in range(3)) -
                2 * sum(np.indices(p.shape)[i] * c[i] for i in range(3)) + sum(c ** 2))
    r = r.astype(int)
    out = np.zeros(r.max() + 1)
    np.add.at(out, r.ravel(), f.ravel())
    cnt = np.bincount(r.ravel())
    out /= np.maximum(cnt, 1)
    return out[1:]


def power_spectrum_corr(gen, real):
    """Correlation of mean radial power spectra, plus mean best-match."""
    sg = np.stack([_radial_spectrum(p) for p in gen])
    sr = np.stack([_radial_spectrum(p) for p in real])

    def corr(a, b):
        a, b = np.log(a + 1e-12), np.log(b + 1e-12)
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-24))

    pooled = corr(sg.mean(0), sr.mean(0))
    best = float(np.mean([max(corr(g, r) for r in sr) for g in sg]))
    return pooled, best
