"""Ball labels per camera, stored as labels/cam{0,1}.csv with pair, visible, u, v, source.

source is "human" for clicked labels and "interp" for frames filled in by linear interpolation
between two visible human labels at most `max_gap` frames apart in the same clip.
"""
import csv
from pathlib import Path

CAMS = ("cam0", "cam1")
FIELDS = ["pair", "visible", "u", "v", "source"]


class LabelStore:
    def __init__(self, labels_dir):
        self.dir = Path(labels_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data = {c: {} for c in CAMS}
        for c in CAMS:
            if self._path(c).is_file():
                with open(self._path(c), newline="") as f:
                    for r in csv.DictReader(f):
                        vis = r["visible"] == "1"
                        self.data[c][int(r["pair"])] = {
                            "visible": vis, "u": float(r["u"]) if vis else None,
                            "v": float(r["v"]) if vis else None, "source": r["source"]}

    def _path(self, cam):
        return self.dir / f"{cam}.csv"

    def get(self, cam, pair):
        return self.data[cam].get(int(pair))

    def set(self, cam, pair, visible, u=None, v=None, source="human"):
        if visible and (u is None or v is None):
            raise ValueError("a visible label needs u and v")
        self.data[cam][int(pair)] = {"visible": bool(visible),
                                     "u": float(u) if visible else None,
                                     "v": float(v) if visible else None, "source": source}

    def clear(self, cam, pair):
        self.data[cam].pop(int(pair), None)

    def fill_gaps(self, cam, pairs, max_gap=5):
        """Recompute interpolated labels for one clip (`pairs`: its consecutive pair indices)."""
        d = self.data[cam]
        for p in pairs:
            if d.get(p, {}).get("source") == "interp":
                del d[p]
        labelled = [p for p in pairs if p in d]
        for a, b in zip(labelled, labelled[1:]):
            gap = [p for p in pairs if a < p < b]
            if not gap or len(gap) > max_gap or not (d[a]["visible"] and d[b]["visible"]):
                continue
            for p in gap:
                t = (p - a) / (b - a)
                d[p] = {"visible": True, "u": d[a]["u"] + t * (d[b]["u"] - d[a]["u"]),
                        "v": d[a]["v"] + t * (d[b]["v"] - d[a]["v"]), "source": "interp"}

    def save(self):
        for c in CAMS:
            tmp = self._path(c).with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                for p in sorted(self.data[c]):
                    r = self.data[c][p]
                    w.writerow([p, int(r["visible"]),
                                "" if r["u"] is None else f"{r['u']:.3f}",
                                "" if r["v"] is None else f"{r['v']:.3f}", r["source"]])
            tmp.replace(self._path(c))

    def counts(self):
        out = {}
        for c in CAMS:
            rs = self.data[c].values()
            out[c] = {"human": sum(r["source"] == "human" and r["visible"] for r in rs),
                      "interp": sum(r["source"] == "interp" for r in rs),
                      "invisible": sum(not r["visible"] for r in rs)}
        return out
