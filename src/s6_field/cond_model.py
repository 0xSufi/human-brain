"""Conditioned empirical conditionals for v2 part1 (location-conditioned S3).

CondEmpirical reuses the v1 Empirical pools (fit on train crops only) but
indexes them by the 13-d conditioning vector (layer one-hot, z-scored log
soma density, laminar profile) instead of crop origin, so the generator can
be driven by ANY location descriptor in the same normalized space (H01 crop,
BigBrain region, ...).
"""
import numpy as np

from src.s3_micro import model as M
from src.s6_field.h01_conditioning import COND_DIM

K = 31
# feature weights: [onehot x6, z-density, profile x6]
FEAT_W = np.array([0.5] * 6 + [1.0] + [1.0] * 6, np.float32)


class CondEmpirical(M.Empirical):
    """Empirical conditionals queried by conditioning vector."""

    def __init__(self, train_crops, cond_train):
        super().__init__(train_crops)
        self.cond = np.asarray(cond_train, np.float32)
        assert self.cond.shape == (len(train_crops), COND_DIM)
        self.densities = (self.n_cells_pool /
                          np.array([c["volume"] for c in train_crops]))
        self.global_mean_density = float(self.densities.mean())

    def _kernel(self, cond_vec):
        d = np.linalg.norm((self.cond - cond_vec) * FEAT_W, axis=1)
        nn = np.argpartition(d, min(K, len(d) - 1))[:K]
        w = 1.0 / (d[nn] + 1e-3)
        return nn, w / w.sum()

    def query_cond(self, cond_vec, rng):
        nn, w = self._kernel(np.asarray(cond_vec, np.float32))
        pick = nn[rng.choice(len(nn), p=w)]

        def _val(pool, fallback):
            v = pool[pick]
            return fallback if np.isnan(v) else float(v)

        return dict(n_cells=int(self.n_cells_pool[pick]),
                    n_bg=int(self.bg_count_pool[pick]),
                    edges=int(self.edges_pool[pick]),
                    p_exc=_val(self.pexc_graph_pool, self.p_exc_global),
                    p_exc_bg=_val(self.pexc_bg_pool, self.bg_p_exc_global))

    def predict_density(self, cond_vec):
        """Kernel-weighted mean train density at the conditioning location."""
        nn, w = self._kernel(np.asarray(cond_vec, np.float32))
        return float((self.densities[nn] * w).sum())

    def predict_density_uncond(self):
        return self.global_mean_density
