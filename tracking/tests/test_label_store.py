import csv

import pytest

from balltrack.label.store import LabelStore

CLIP = list(range(100, 116))


def test_labels_persist_across_store_reload(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 101, True, 10.5, 20.25)
    s.set("cam1", 101, False)
    s.save()
    r = LabelStore(tmp_path)
    assert r.get("cam0", 101) == {"visible": True, "u": 10.5, "v": 20.25, "source": "human"}
    assert r.get("cam1", 101)["visible"] is False and r.get("cam1", 101)["u"] is None
    with open(tmp_path / "cam1.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["pair", "visible", "u", "v", "source"], ["101", "0", "", "", "human"]]


def test_visible_needs_coordinates(tmp_path):
    with pytest.raises(ValueError):
        LabelStore(tmp_path).set("cam0", 1, True)


def test_fill_gaps_interpolates_short_gaps_only(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 104, True, 40.0, 8.0)           # gap of 3 -> filled
    s.set("cam0", 111, True, 0.0, 0.0)            # gap of 6 -> left alone
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 102) == {"visible": True, "u": 20.0, "v": 4.0, "source": "interp"}
    assert all(s.get("cam0", p) is None for p in range(105, 111))
    assert s.counts()["cam0"] == {"human": 3, "interp": 3, "invisible": 0}


def test_fill_gaps_never_bridges_an_invisible_label(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 102, False)
    s.set("cam0", 104, True, 40.0, 8.0)
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101) is None and s.get("cam0", 103) is None


def test_relabel_recomputes_interpolation(tmp_path):
    s = LabelStore(tmp_path)
    s.set("cam0", 100, True, 0.0, 0.0)
    s.set("cam0", 102, True, 10.0, 0.0)
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101)["u"] == 5.0
    s.set("cam0", 102, True, 30.0, 0.0)            # user corrects the label
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101)["u"] == 15.0
    s.clear("cam0", 102)                           # ...then deletes it
    s.fill_gaps("cam0", CLIP)
    assert s.get("cam0", 101) is None
