"""Generative model for H01 microcircuits.

Architecture (prototype scale):
1. A compact point-cloud DDPM over node (cell) positions: a small transformer
   denoiser (eps-prediction, cosine schedule) operating on variable-size point
   sets with padding masks, conditioned on (n_cells, crop volume).
2. A learned edge predictor: an MLP classifier over ordered-pair geometry
   features predicting the 4-state directed connectivity pattern
   (none / i->j only / j->i only / reciprocal), which captures the
   distance-dependence and reciprocity of cortical connectivity.
3. Empirical conditionals fitted on the training crops: cell-count
   distribution, directed-edge synapse multiplicity, global E/I probability,
   and per-synapse size (weight proxy) resampling pool.
"""
import math

import numpy as np
import torch
import torch.nn as nn


# ------------------------------------------------------------- DDPM --------

def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class PointDDPM(nn.Module):
    T = 300

    def __init__(self, dim=128, layers=4, heads=4, cond_dim=2):
        # cond_dim=2 (log n_cells, log volume) is the v1 default; s6_field
        # passes a wider conditioning vector (location/layer/density).
        super().__init__()
        self.cond_dim = cond_dim
        self.inp = nn.Linear(3, dim)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True,
                                           norm_first=False, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(dim, 3)
        betas = self._cosine_betas(self.T)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, 0))

    @staticmethod
    def _cosine_betas(T, s=0.008):
        t = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        betas = 1 - f[1:] / f[:-1]
        return betas.clamp(1e-4, 0.999).float()

    def forward(self, x, t, mask, cond):
        """x: (B,N,3) noisy positions in [-1,1]; mask: (B,N) True=real node."""
        h = self.inp(x)
        temb = self.time_mlp(sinusoidal_embedding(t, h.shape[-1]))
        h = h + (temb + self.cond_mlp(cond))[:, None, :]
        h = self.enc(h, src_key_padding_mask=~mask)
        return self.out(h)

    def loss(self, x0, mask, cond):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        a = self.alphas_cumprod[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        pred = self(xt, t, mask, cond)
        se = ((pred - eps) ** 2).mean(-1)
        return (se * mask).sum() / mask.sum()

    @torch.no_grad()
    def sample(self, n, cond, device, steps=25, eta=0.0):
        """DDIM sampling of an n-point set. cond: (1,cond_dim) tensor."""
        x = torch.randn(1, n, 3, device=device)
        mask = torch.ones(1, n, dtype=torch.bool, device=device)
        ts = torch.linspace(self.T - 1, 0, steps, device=device).long()
        for i, ti in enumerate(ts):
            t = torch.full((1,), int(ti), device=device, dtype=torch.long)
            eps = self(x, t, mask, cond)
            a_t = self.alphas_cumprod[ti]
            a_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) \
                else torch.tensor(1.0, device=device)
            x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            x0 = x0.clamp(-1.2, 1.2)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x[0]


# --------------------------------------------------------- edge model ------

PAIR_FEATS = 15  # xi, xj, dx, |dx|, dist, log_n, log_vol


def pair_features(pos, i, j, n, vol):
    """pos: (N,3) normalized [-1,1]; i,j: (P,) index arrays."""
    xi, xj = pos[i], pos[j]
    d = xj - xi
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    return np.concatenate([xi, xj, d, np.abs(d), dist,
                           np.full((len(i), 1), math.log(n), np.float32),
                           np.full((len(i), 1), math.log(vol), np.float32)],
                          axis=1).astype(np.float32)


class EdgeModel(nn.Module):
    """4-way classifier over unordered node pairs: none / ij / ji / both.

    Trained on a negative-subsampled pair set; `log_prior_adj` =
    log(p_true) - log(p_train) corrects class priors at inference so sampled
    edge counts stay calibrated.
    """

    def __init__(self, dim=256, layers=3):
        super().__init__()
        blocks = [nn.Linear(PAIR_FEATS, dim), nn.SiLU()]
        for _ in range(layers - 1):
            blocks += [nn.Linear(dim, dim), nn.SiLU()]
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(dim, 4)
        self.register_buffer("log_prior_adj", torch.zeros(4))
        # multiplicative correction on positive-class probabilities, fitted on
        # training crops after the prior correction (absorbs residual
        # distribution shift between real and generated point sets).
        self.register_buffer("rate_calib", torch.ones(1))

    def forward(self, feats, calibrate=False):
        logits = self.head(self.net(feats))
        if calibrate:
            logits = logits + self.log_prior_adj
        return logits


# -------------------------------------------------- empirical conditionals -

class Empirical:
    """Location-conditioned empirical conditionals fitted on TRAIN crops.

    Per-crop composition (cell count, background synapse count, graph edge
    count, E/I rates) varies smoothly with position in the slab (cortical
    layer structure), so values are kernel-smoothed over the k nearest
    training crops of the query location.
    """

    K = 31

    def __init__(self, train_crops):
        self.origins = np.stack([c["origin"] for c in train_crops])
        self.n_cells_pool = np.array([len(c["node_pos"]) for c in train_crops])
        self.bg_count_pool = np.array([len(c["bg_etype"]) for c in train_crops])
        self.pexc_graph_pool = np.array([
            (c["etype"] == 1).mean() if len(c["etype"]) else np.nan
            for c in train_crops])
        self.pexc_bg_pool = np.array([
            (c["bg_etype"] == 1).mean() if len(c["bg_etype"]) else np.nan
            for c in train_crops])
        edges = []
        for c in train_crops:
            keep = c["pre"] != c["post"]
            edges.append(int(keep.sum()) if len(c["node_pos"]) else 0)
        self.edges_pool = np.array(edges)
        # synapse-level graph edges -> directed-edge multiplicity
        mults = []
        for c in train_crops:
            keep = c["pre"] != c["post"]
            key = c["pre"][keep].astype(np.int64) * max(len(c["node_pos"]), 1) \
                + c["post"][keep]
            if len(key):
                _, cnt = np.unique(key, return_counts=True)
                mults.append(cnt)
        self.mult_pool = np.concatenate(mults)
        sizes = np.concatenate([c["size"] for c in train_crops])
        self.logsize_pool = np.log(sizes[sizes > 0])
        bg_sizes = np.concatenate([c["bg_size"] for c in train_crops])
        self.bg_logsize_pool = np.log(bg_sizes[bg_sizes > 0])
        # global fallbacks
        self.p_exc_global = float(np.nanmean(self.pexc_graph_pool))
        self.bg_p_exc_global = float(np.nanmean(self.pexc_bg_pool))

    def query(self, origin, rng):
        """Kernel-weighted conditionals at a crop location (train-only)."""
        if origin is None:
            i = rng.integers(len(self.origins))
            return dict(n_cells=int(self.n_cells_pool[i]),
                        n_bg=int(self.bg_count_pool[i]),
                        edges=int(self.edges_pool[i]),
                        p_exc=self.p_exc_global, p_exc_bg=self.bg_p_exc_global)
        d = np.linalg.norm(self.origins - np.asarray(origin, np.float32),
                           axis=1)
        nn = np.argpartition(d, self.K)[:self.K]
        w = 1.0 / (d[nn] + 1.0)
        w /= w.sum()
        # resample one nearby training crop (preserves local distribution,
        # unlike a kernel mean which is biased toward the global mean)
        pick = nn[rng.choice(len(nn), p=w)]

        def _val(pool, fallback):
            v = pool[pick]
            return fallback if np.isnan(v) else float(v)

        return dict(n_cells=int(self.n_cells_pool[pick]),
                    n_bg=int(self.bg_count_pool[pick]),
                    edges=int(self.edges_pool[pick]),
                    p_exc=_val(self.pexc_graph_pool, self.p_exc_global),
                    p_exc_bg=_val(self.pexc_bg_pool, self.bg_p_exc_global))

    def sample_mult(self, rng, n):
        return self.mult_pool[rng.integers(len(self.mult_pool), size=n)]

    def sample_size(self, rng, n):
        logs = self.logsize_pool[rng.integers(len(self.logsize_pool), size=n)]
        logs = logs + rng.normal(0, 0.02, size=n)  # dequantization jitter
        return np.exp(logs).astype(np.float32)


class Generator:
    def __init__(self, ddpm, edge, emp, box, device):
        self.ddpm, self.edge, self.emp = ddpm, edge, emp
        self.box, self.device = np.asarray(box, np.float32), device

    @torch.no_grad()
    def sample_circuit(self, rng, volume=None, box=None, origin=None,
                       cond_vec=None):
        """Sample one circuit. If `cond_vec` (a location-conditioning vector)
        is given and the empirical conditionals expose `query_cond`, the
        circuit is conditioned on it (s6_field part1); otherwise the v1
        behavior (kernel conditioning on `origin`, or the global pool when
        origin is None) is used unchanged.
        """
        box = np.asarray(box if box is not None else self.box, np.float32)
        volume = float(volume) if volume is not None else float(np.prod(box))
        if cond_vec is not None and hasattr(self.emp, "query_cond"):
            q = self.emp.query_cond(cond_vec, rng)
        else:
            q = self.emp.query(origin, rng)
            cond_vec = None
        n = q["n_cells"]
        ddpm_cond = [math.log(n), math.log(volume)]
        if cond_vec is not None and getattr(self.ddpm, "cond_dim", 2) > 2:
            ddpm_cond = ddpm_cond + list(np.asarray(cond_vec, np.float32))
        cond = torch.tensor([ddpm_cond],
                            dtype=torch.float32, device=self.device)
        pos = self.ddpm.sample(n, cond, self.device).cpu().numpy()  # [-1,1]^3
        ii, jj = np.triu_indices(n, k=1)
        chunks = []
        for s in range(0, len(ii), 2_000_000):
            feats = torch.from_numpy(
                pair_features(pos, ii[s:s + 2_000_000], jj[s:s + 2_000_000],
                              n, volume)).to(self.device)
            chunks.append(torch.softmax(self.edge(feats, calibrate=True), -1)
                          .cpu().numpy())
        probs = np.concatenate(chunks)
        gam = float(self.edge.rate_calib.item())
        if gam != 1.0:
            probs[:, 1:] *= gam
        # count matching: scale positive-class probs so the expected number of
        # directed edges equals the location-conditional empirical count;
        # the MLP still decides WHICH pairs connect (geometry) and the
        # reciprocal fraction.
        exp_edges = float((probs[:, 1] + probs[:, 2]
                           + 2 * probs[:, 3]).sum())
        if exp_edges > 0:
            probs[:, 1:] *= min(q["edges"] / exp_edges, 50.0)
        tot_pos = probs[:, 1:].sum(1)
        over = tot_pos > 1.0
        if over.any():
            probs[over, 1:] /= tot_pos[over, None]
            tot_pos = np.minimum(tot_pos, 1.0)
        probs[:, 0] = 1.0 - tot_pos
        # sample class: 0 none / 1 i->j / 2 j->i / 3 both
        u = rng.random(len(ii))
        c0 = probs[:, 0]
        c1 = c0 + probs[:, 1]
        c2 = c1 + probs[:, 2]
        m_ij = (u >= c0) & (u < c1)         # i -> j only
        m_ji = (u >= c1) & (u < c2)         # j -> i only
        m_both = u >= c2                    # reciprocal
        pre, post = [], []
        pre += ii[m_ij].tolist(); post += jj[m_ij].tolist()
        pre += jj[m_ji].tolist(); post += ii[m_ji].tolist()
        pre += ii[m_both].tolist(); post += jj[m_both].tolist()
        pre += jj[m_both].tolist(); post += ii[m_both].tolist()
        pre = np.array(pre, np.int32)
        post = np.array(post, np.int32)
        mult = self.emp.sample_mult(rng, len(pre))
        rep = np.repeat(np.arange(len(pre)), mult)
        pre_syn, post_syn = pre[rep], post[rep]
        etype = (rng.random(len(rep)) < q["p_exc"]).astype(np.uint8)
        size = self.emp.sample_size(rng, len(rep))
        # background synapses (passing fibers): location-conditional count,
        # type/weight from background marginals
        n_bg = q["n_bg"]
        bg_etype = (rng.random(n_bg) < q["p_exc_bg"]).astype(np.uint8)
        bg_logs = self.emp.bg_logsize_pool[
            rng.integers(len(self.emp.bg_logsize_pool), size=n_bg)]
        bg_size = np.exp(bg_logs + rng.normal(0, 0.02, size=n_bg)).astype(np.float32)
        pos_um = (pos + 1) / 2 * box  # place in the crop box
        return {
            "cid": -1,
            "node_pos": pos_um.astype(np.float32),
            "origin": np.zeros(3, np.float32),
            "pre": pre_syn, "post": post_syn,
            "etype": etype, "size": size,
            "bg_etype": bg_etype, "bg_size": bg_size,
            "volume": float(volume),
            "box": box,
        }
