"""Minimal neuroglancer precomputed reader for the H01 release.

Implements just enough of the `neuroglancer_uint64_sharded_v1` spec
(https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/sharded.md)
to pull complete local synapse-annotation data and cell-body volume chunks
from the public bucket over HTTPS Range requests.
"""
import gzip
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

BUCKET = "https://storage.googleapis.com/h01-release"
SYN_BASE = "data/20210729/c3/synapses/precomputed"
CB_BASE = "data/20210601/cell_bodies"

_cache = {}
_session = requests.Session()


def _fetch_range(url, start, end, retries=5):
    """Inclusive byte range GET; verifies a 206 with the exact length."""
    want = end - start + 1
    for attempt in range(retries):
        try:
            r = _session.get(url, headers={"Range": f"bytes={start}-{end}"},
                             timeout=180)
            if r.status_code == 206 and len(r.content) == want:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    raise IOError(f"range fetch failed: {url} bytes={start}-{end}")


def _fetch_full(url, retries=5):
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=300)
            if r.status_code == 200:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    raise IOError(f"fetch failed: {url}")


def load_info(base):
    key = f"{base}/info"
    if key not in _cache:
        _cache[key] = json.loads(_fetch_full(f"{BUCKET}/{key}").decode())
    return _cache[key]


def compressed_morton_code(x, y, z):
    code = 0
    for i in range(22):
        code |= ((x >> i) & 1) << (3 * i + 2)
        code |= ((y >> i) & 1) << (3 * i + 1)
        code |= ((z >> i) & 1) << (3 * i)
    return code


class ShardFetcher:
    """Fetches chunks from one sharded precomputed directory."""

    def __init__(self, base, key, sharding):
        self.base = base
        self.key = key
        spec = sharding
        assert spec["hash"] == "identity"
        self.preshift = spec["preshift_bits"]
        self.minishard_bits = spec["minishard_bits"]
        self.shard_bits = spec["shard_bits"]
        self.data_gzip = spec.get("data_encoding") == "gzip"
        self.index_gzip = spec.get("minishard_index_encoding") == "gzip"
        self.n_minishards = 1 << self.minishard_bits
        self.shard_index_size = self.n_minishards * 16
        self._shard_index = {}

    def locate(self, chunk_id):
        h = chunk_id >> self.preshift
        minishard = h & (self.n_minishards - 1)
        shard = (h >> self.minishard_bits) & ((1 << self.shard_bits) - 1)
        return shard, minishard

    def shard_url(self, shard):
        digits = (self.shard_bits + 3) // 4
        return f"{BUCKET}/{self.base}/{self.key}/{shard:0{digits}x}.shard"

    def get_shard_index(self, shard):
        if shard not in self._shard_index:
            raw = _fetch_range(self.shard_url(shard), 0, self.shard_index_size - 1)
            arr = np.frombuffer(raw, dtype="<u8").reshape(-1, 2)
            self._shard_index[shard] = arr
        return self._shard_index[shard]

    def get_minishard_index(self, shard, minishard):
        start, end = self.get_shard_index(shard)[minishard]
        if start == end:
            return {}
        base_off = self.shard_index_size
        raw = _fetch_range(self.shard_url(shard), base_off + start, base_off + end - 1)
        if self.index_gzip:
            raw = gzip.decompress(raw)
        arr = np.frombuffer(raw, dtype="<u8").reshape(3, -1)
        ids = np.cumsum(arr[0])
        starts = np.cumsum(arr[1]) + base_off
        sizes = arr[2]
        # starts are relative to the end of the previous chunk; absolute start
        # of chunk i is starts[i] + sum(sizes[:i]).
        abs_starts = starts + np.concatenate(([0], np.cumsum(sizes)[:-1]))
        return {int(ids[i]): (int(abs_starts[i]), int(sizes[i])) for i in range(len(ids))}

    def get_chunks(self, chunk_ids, max_workers=16):
        """Return {chunk_id: decoded_bytes}. Batches range requests per shard."""
        # group by (shard, minishard)
        groups = {}
        for cid in chunk_ids:
            shard, ms = self.locate(cid)
            groups.setdefault((shard, ms), []).append(cid)

        # fetch all minishard indexes
        locations = {}

        def load_ms(gm):
            shard, ms = gm
            return gm, self.get_minishard_index(shard, ms)

        with ThreadPoolExecutor(max_workers) as ex:
            for gm, idx in ex.map(load_ms, groups):
                for cid in groups[gm]:
                    if cid in idx:
                        locations[cid] = (gm[0],) + idx[cid]

        # group ranges by shard and merge nearby ones
        by_shard = {}
        for cid, (shard, off, size) in locations.items():
            by_shard.setdefault(shard, []).append((off, size, cid))

        out = {}

        def fetch_shard(shard_items):
            shard, items = shard_items
            items.sort()
            fetched = {}
            # merge ranges separated by < 64KB gaps to cut request count
            cur = []
            last_end = None
            for off, size, cid in items:
                if last_end is None or off - last_end > 65536:
                    if cur:
                        fetched.update(self._fetch_group(shard, cur))
                    cur = []
                cur.append((off, size, cid))
                last_end = off + size
            if cur:
                fetched.update(self._fetch_group(shard, cur))
            return fetched

        with ThreadPoolExecutor(max_workers) as ex:
            for fetched in ex.map(fetch_shard, by_shard.items()):
                out.update(fetched)
        return out

    def _fetch_group(self, shard, items):
        start = items[0][0]
        end = max(off + size for off, size, _ in items) - 1
        blob = _fetch_range(self.shard_url(shard), start, end)
        res = {}
        for off, size, cid in items:
            raw = blob[off - start: off - start + size]
            if self.data_gzip:
                raw = gzip.decompress(raw)
            res[cid] = raw
        return res


def decode_annotation_chunk(raw, n_points=2, prop_bytes=4, n_relationships=2):
    """Decode a neuroglancer annotation spatial chunk (LINE, uint32 prop).

    Per the precomputed annotation format, each relationship section (uint64
    count followed by uint64 ids) is padded to a 4-byte boundary.
    """
    n = struct.unpack_from("<Q", raw, 0)[0]
    per = n_points * 3 * 4 + prop_bytes
    per = (per + 3) // 4 * 4
    data_off = 8
    coords = np.frombuffer(raw, dtype="<f4",
                           count=n * n_points * 3, offset=data_off).reshape(n, n_points, 3)
    poff = data_off + n * n_points * 3 * 4
    props = np.frombuffer(raw, dtype="<u4", count=n, offset=poff)
    off = data_off + n * per
    rel = []
    for _ in range(n_relationships):
        if off % 4:
            off += 4 - off % 4
        cnt = struct.unpack_from("<Q", raw, off)[0]
        off += 8
        ids = np.frombuffer(raw, dtype="<u8", count=cnt, offset=off)
        off += 8 * cnt
        rel.append(ids)
    return coords, props, rel


def synapse_levels():
    info = load_info(SYN_BASE)
    return info["spatial"]


def fetch_synapses_in_box(lo, hi, max_workers=24, verbose=True):
    """Fetch ALL synapse annotations whose pre-point falls in voxel box
    [lo, hi) (x, y, z voxel units of the layer). Returns
    coords (N,2,3) float32, types (N,) uint32, pre_ids (N,), post_ids (N,).
    """
    all_coords, all_types, all_pre, all_post = [], [], [], []
    for lvl, spec in enumerate(synapse_levels()):
        cs = spec["chunk_size"]
        gs = spec["grid_shape"]
        lo_cell = [min(int(lo[d] // cs[d]), gs[d] - 1) for d in range(3)]
        hi_cell = [min(int((hi[d] - 1) // cs[d]), gs[d] - 1) for d in range(3)]
        cells = [(x, y, z)
                 for x in range(lo_cell[0], hi_cell[0] + 1)
                 for y in range(lo_cell[1], hi_cell[1] + 1)
                 for z in range(lo_cell[2], hi_cell[2] + 1)]
        if "sharding" in spec:
            fetcher_key = f"syn{lvl}"
            if fetcher_key not in _cache:
                _cache[fetcher_key] = ShardFetcher(SYN_BASE, spec["key"], spec["sharding"])
            fetcher = _cache[fetcher_key]
            ids = [compressed_morton_code(*c) for c in cells]
            chunks = fetcher.get_chunks(ids, max_workers=max_workers)
            raws = list(chunks.values())
        else:
            raws = [_fetch_full(f"{BUCKET}/{SYN_BASE}/{spec['key']}/{'_'.join(map(str, c))}")
                    for c in cells]
        n_lvl = 0
        for raw in raws:
            coords, props, rel = decode_annotation_chunk(raw)
            if len(coords) == 0:
                continue
            # keep annotations whose first (pre) point is inside the box
            p = coords[:, 0, :]
            m = np.all((p >= lo) & (p < hi), axis=1)
            if m.any():
                all_coords.append(coords[m])
                all_types.append(props[m])
                all_pre.append(rel[0][m])
                all_post.append(rel[1][m])
                n_lvl += int(m.sum())
        if verbose:
            print(f"  level {lvl}: {len(cells)} chunks, {n_lvl} synapses in box")
    coords = np.concatenate(all_coords) if all_coords else np.zeros((0, 2, 3), np.float32)
    types = np.concatenate(all_types) if all_types else np.zeros(0, np.uint32)
    pre = np.concatenate(all_pre) if all_pre else np.zeros(0, np.uint64)
    post = np.concatenate(all_post) if all_post else np.zeros(0, np.uint64)
    return coords, types, pre, post
