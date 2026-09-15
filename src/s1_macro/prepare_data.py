"""Extract SC/FC connectomes from the MICA-MICs micapipe derivatives zip into
data/interim/s1/ as numpy arrays.

Raw source: data/raw/s1/micapipe_MICs_v1.1.zip (OSF node j532r, CC-BY).
Only the connectome matrices for one parcellation are extracted.

Outputs:
  data/interim/s1/sc.npy        (n_subj, n_roi, n_roi) structural connectomes
  data/interim/s1/fc.npy        (n_subj, n_roi, n_roi) functional connectomes
  data/interim/s1/subjects.txt  subject ids, one per line (row order of arrays)
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "s1"
INTERIM = ROOT / "data" / "interim" / "s1"
ZIP = RAW / "micapipe_MICs_v1.1.zip"
ATLAS = "schaefer100"  # smallest complete standard parcellation in micapipe


def load_matrix(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    """micapipe connectomes are whitespace-delimited square .txt matrices."""
    with zf.open(name) as f:
        return np.loadtxt(f)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(ZIP)
    names = zf.namelist()

    sc_map, fc_map = {}, {}
    for n in names:
        if "connectome" not in n or f"atlas-{ATLAS}_" not in n or not n.endswith(".txt"):
            continue
        m = re.search(r"(sub-HC\d+)", n)
        if not m:
            continue
        sub = m.group(1)
        low = n.lower()
        if "/dwi/" in low and "sift2" in low and "full" in low:
            sc_map[sub] = n
        elif "/func/" in low and "full" in low:
            fc_map[sub] = n

    subs = sorted(set(sc_map) & set(fc_map))
    if not subs:
        # diagnostics so the failure is actionable
        cand = [n for n in names if "connectome" in n.lower()][:30]
        sys.exit(f"no matched SC/FC pairs for {ATLAS}; example candidates:\n" + "\n".join(cand))

    scs, fcs = [], []
    for s in subs:
        scs.append(load_matrix(zf, sc_map[s]))
        fcs.append(load_matrix(zf, fc_map[s]))
    sc = np.stack(scs)
    fc = np.stack(fcs)
    assert sc.shape == fc.shape and sc.shape[1] == sc.shape[2], sc.shape

    np.save(INTERIM / "sc.npy", sc)
    np.save(INTERIM / "fc.npy", fc)
    (INTERIM / "subjects.txt").write_text("\n".join(subs) + "\n")
    print(f"saved {len(subs)} subjects, matrix {sc.shape[1]}x{sc.shape[1]} -> {INTERIM}")


if __name__ == "__main__":
    main()
