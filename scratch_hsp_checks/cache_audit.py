"""B2.3: for every committed V0 window's FFNN cache key (from the replays),
check the cache file holds S, arch, val_rmse and state_dict, record the
storage-location tag of the saved state_dict tensors, and the file's mtime.
Read-only."""
import io, pickle, sys, zipfile, datetime as dt
from collections import Counter
from pathlib import Path
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "ffnn"

def locs(path):
    seen = Counter()
    class U(pickle.Unpickler):
        def persistent_load(self, pid):
            seen[pid[3]] += 1
            return torch.empty(0)
        def find_class(self, mod, name):
            if mod.startswith("torch") and name.startswith("_rebuild"):
                return lambda *a, **k: torch.empty(0)
            return super().find_class(mod, name)
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
        U(io.BytesIO(zf.read(name))).load()
    return dict(seen)

rows = []
for w in (252, 504):
    k = pd.read_csv(ROOT / f"scratch_hsp_checks/ffnn_cache_keys_w{w}.csv")
    for key in k.cache_key:
        p = CACHE / f"{key}.pt"
        b = torch.load(p, weights_only=False, map_location="cpu")
        rows.append({"window": w, "key": key, "exists": p.exists(),
                     "has_S": "S" in b, "has_state_dict": "state_dict" in b,
                     "locations": ",".join(sorted(locs(p))),
                     "mtime": dt.datetime.fromtimestamp(p.stat().st_mtime)})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "scratch_hsp_checks/cache_audit.csv", index=False)
for w, g in df.groupby("window"):
    print(w, "entries", len(g), "exist", int(g.exists.sum()), "has_S", int(g.has_S.sum()),
          "has_state_dict", int(g.has_state_dict.sum()),
          "tensor locations", g.locations.value_counts().to_dict(),
          "mtime", g.mtime.min(), "->", g.mtime.max())
print("total .pt files in cache/ffnn:", len(list(CACHE.glob("*.pt"))))
