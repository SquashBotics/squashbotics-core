"""`python -m balltrack <stage> <take_dir>`."""
import argparse
import json
import sys

from .take import CAMS, Take


def main(argv=None):
    p = argparse.ArgumentParser(prog="balltrack")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("calib-frames", help="median backgrounds + rig stability check")
    s.add_argument("take")
    s.add_argument("--n", type=int, default=60, help="frames in the median")
    s = sub.add_parser("calib-click", help="open the landmark click tool")
    s.add_argument("take")
    s.add_argument("--port", type=int, default=8765)
    s = sub.add_parser("calib-solve", help="solve camera poses from clicks")
    s.add_argument("take")
    s = sub.add_parser("bootstrap", help="sample clips and pre-label them for the label tool")
    s.add_argument("take")
    s.add_argument("--n", type=int, default=2000, help="frames to sample")
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("train-multi", help="train the ball network on several takes' labels "
                                           "(optionally from an existing detector) -> --out")
    s.add_argument("take", help="the first take (with --segment); more with --also")
    s.add_argument("--also", nargs="*", default=[], metavar="TAKE[:SEGMENT]", help="more labelled takes")
    s.add_argument("--init", help="detector.pt to start from (fine-tune)")
    s.add_argument("--out", required=True, help="where to save the best model")
    s.add_argument("--epochs", type=int, default=8)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--stored", nargs="*", default=[], help="directories of stored inputs (courtloc build-training)")
    s.add_argument("--weights", nargs="*", type=float, help="per source, in order (take, --also..., --stored...)")
    s.add_argument("--width", type=int, default=24, help="network width, without --init (narrower: faster live)")
    s.add_argument("--keep-epochs", action="store_true", help="also save each epoch's model as <out>.ep<N>.pt")
    s.add_argument("--teacher", help="detector.pt whose heatmaps to learn too (distillation into a narrower --width)")
    s = sub.add_parser("pick-frames", help="clips worth labelling: where the detector goes wrong "
                                           "(after detect, track, fit) -> labels/frames.json")
    s.add_argument("take")
    s.add_argument("--n", type=int, default=400, help="about this many frame pairs")
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("label", help="open the ball labelling tool")
    s.add_argument("take")
    s.add_argument("--port", type=int, default=8766)
    s = sub.add_parser("rerank", help="train the candidate re-ranker on your labels, refresh guesses")
    s.add_argument("take")
    s.add_argument("--epochs", type=int, default=40)
    s.add_argument("--force", action="store_true", help="replace the guesses even if not better")
    s = sub.add_parser("players", help="detect players/rackets (cached) for the session or first N pairs")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s = sub.add_parser("detect", help="ball guesses for every pair (resumable)")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s.add_argument("--no-players", action="store_true")
    s.add_argument("--rules", action="store_true",
                   help="motion blobs + re-ranker instead of the trained network (models/detector.pt)")
    s = sub.add_parser("train-detector", help="train the ball heatmap network on your labels")
    s.add_argument("take")
    s.add_argument("--epochs", type=int, default=40)
    s = sub.add_parser("evaluate-players", help="held-out accuracy with vs without the player factor")
    s.add_argument("take")
    s = sub.add_parser("render", help="video of the ball guesses with a 3D court and players")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s.add_argument("--input", default="tracked_net",
                   help="tracked_net | detections_net | tracked | detections (reads NAME.json, writes NAME.mp4)")
    s.add_argument("--output", help="video name (default: the --input name)")
    s.add_argument("--all-frames", action="store_true",
                   help="keep all 114 fps (QuickTime then plays it as slow motion); default 57 fps")
    s.add_argument("--fit", action="store_true",
                   help="draw the physics fit (fitted_*.json for the --input); default output neural-fitted")
    s.add_argument("--predict", action="store_true",
                   help="draw the live predictions (predictions_*.json); default output neural-predicted")
    s = sub.add_parser("live", help="the live (real-time) pipeline over a take -> tracked_live, "
                                    "with timings and agreement with tracked_net")
    s.add_argument("take")
    s.add_argument("--first", type=int)
    s.add_argument("--no-players", action="store_true")
    s.add_argument("--fp32", action="store_true", help="full precision even on a GPU")
    s = sub.add_parser("track", help="causal tracker over detections -> tracked")
    s.add_argument("take")
    s.add_argument("--input", default="detections_net",
                   help="detections_net | detections (rule-based) (reads NAME.json)")
    s = sub.add_parser("physics-params", help="bounce and gravity values for prediction, from the fits")
    s.add_argument("take")
    s.add_argument("--segments", nargs="+", help="segments whose fits to use (default: all with a fit)")
    s = sub.add_parser("predict", help="run the live prediction engine over a take and score it")
    s.add_argument("take")
    s.add_argument("--input", default="tracked_net", help="tracked_net | tracked (reads NAME.json)")
    s.add_argument("--rescore", action="store_true", help="score the saved predictions again (no rerun)")
    s = sub.add_parser("fit", help="physics fit: flights and impacts from the tracked ball -> fitted")
    s.add_argument("take")
    s.add_argument("--input", default="tracked_net", help="tracked_net | tracked (reads NAME.json)")
    for s in sub.choices.values():
        s.add_argument("--segment", help="named time range from track/segments.json")
    a = p.parse_args(argv)

    from .calib.commands import CalibrationError, calib_frames, calib_solve
    try:
        take = Take(a.take, a.segment)
        if a.cmd == "calib-frames":
            rep = calib_frames(take, a.n)
            for cam, r in rep.items():
                flag = "  <-- MOVED: calibrate segments separately" if r["moved"] else ""
                print(f"{cam}: max drift {r['max_shift_px']:.2f} px{flag}")
            print(f"median images in {take.calib_dir}")
        elif a.cmd == "calib-click":
            missing = [str(take.median_path(c)) for c in CAMS if not take.median_path(c).is_file()]
            if missing:
                raise FileNotFoundError(f"missing {', '.join(missing)}: run calib-frames first")
            from .calib.server import serve
            serve(take, a.port)
        elif a.cmd == "calib-solve":
            rep = calib_solve(take)
            for cam in ("cam0", "cam1"):
                r = rep[cam]
                print(f"{cam}: RMS {r['rms_px']:.2f} px over {r['n_points']} points, "
                      f"camera at {[round(x, 3) for x in r['center_m']]} m")
            e = rep["depth_err_m_per_px"]
            print(f"baseline {rep['baseline_m'] * 100:.1f} cm -> depth error per px of detection "
                  f"error: {e['5m'] * 100:.0f} cm at 5 m, {e['9m'] * 100:.0f} cm at 9 m")
            print(f"wrote {take.cameras_path}")
        elif a.cmd == "bootstrap":
            from .detect.bootstrap import bootstrap
            rep = bootstrap(take, a.n, a.seed)
            print(f"{rep['frames']} frames in {rep['clips']} clips ({rep['val_clips']} held out); "
                  f"{rep['with_stereo']} with stereo suggestions -> {take.labels_dir}")
        elif a.cmd == "rerank":
            from .detect.rerank_model import run_rerank
            rep = run_rerank(take, a.epochs, force=a.force)
            print(f"{rep['ball']} ball / {rep['examples'] - rep['ball']} other examples "
                  f"from {rep['labelled_clips']} labelled clips")
            h = rep.get("holdout")
            if h:
                for name in ("before", "after"):
                    r = h[name]
                    print(f"held-out {h['clips']} clips, {name}: cyan guess on the ball "
                          f"{r['hit']}/{r['visible']}, no guess when no ball {r['quiet']}/{r['invisible']}")
            else:
                print("not enough labelled clips to hold some out (need 4); trained on all")
            if rep["replaced"]:
                print(f"refreshed suggestions: {rep['with_stereo']}/{rep['frames']} frames have a cyan guess")
            else:
                print("kept the current guesses (re-ranked ones not shown better on held-out clips; "
                      "--force to replace anyway); model saved")
        elif a.cmd == "players":
            from .players import players_for
            if a.first:
                k0, k1 = take.pair_range()
                pairs = list(range(k0, min(k1, k0 + a.first)))
            else:
                clips = json.loads((take.labels_dir / "frames.json").read_text())["clips"]
                pairs = [k for c in clips for k in c["pairs"]]
            for cam in ("cam0", "cam1"):
                got = players_for(take, cam, pairs)
                n = sum(len(fp.people) for fp in got.values())
                print(f"{cam}: {len(got)} frames, {n / max(len(got), 1):.2f} people/frame")
        elif a.cmd == "detect":
            from .detect.run import detect_range, teleports
            net = None
            if not a.rules:
                from .net.infer import NetDetector
                path = take.out_dir / "models" / "detector.pt"
                if not path.is_file():
                    raise FileNotFoundError(f"missing {path}: run train-detector first")
                net = NetDetector(path)
            res = detect_range(take, a.first, use_players=not a.no_players, net=net)
            print(f"{sum(v is not None for v in res.values())}/{len(res)} pairs with a guess; "
                  f"{teleports(res)} teleports (> 0.8 m between consecutive frames)")
        elif a.cmd == "train-detector":
            from .net.train import train_detector
            rep = train_detector(take, a.epochs)
            b = rep["best"]
            print(f"best epoch {b['epoch']} on {rep['holdout']}: top peak on the ball within 3 px "
                  f"{b['hit3']}/{b['ball']}, within 5 px {b['hit5']}/{b['ball']}; false on no-ball images "
                  f"{b['false']}/{b['noball']} -> {take.out_dir / 'models' / 'detector.pt'}")
        elif a.cmd == "evaluate-players":
            from .detect.run import evaluate_players
            tot = evaluate_players(take)
            for name in ("without", "with"):
                r = tot[name]
                print(f"{name:7s} player factor: cyan guess on the ball {r['hit']}/{r['visible']}, "
                      f"no guess when no ball {r['quiet']}/{r['invisible']}")
        elif a.cmd == "render":
            from .players import players_for
            from .viz.render import render
            det = take.out_dir / f"{a.input}.json"
            if not det.is_file():
                raise FileNotFoundError(f"missing {det}: run detect (or track) first")
            fit, preds = None, None
            if a.predict:
                pp = take.out_dir / f"{a.input.replace('tracked', 'predictions')}.json"
                if not pp.is_file():
                    raise FileNotFoundError(f"missing {pp}: run predict first")
                preds = {p["k"]: p for p in json.loads(pp.read_text())}
            if a.fit:
                fp = take.out_dir / f"{a.input.replace('tracked', 'fitted')}.json"
                if not fp.is_file():
                    raise FileNotFoundError(f"missing {fp}: run fit first")
                fit = json.loads(fp.read_text())
            d = json.loads(det.read_text())
            k1 = min(d["k1"], d["k0"] + a.first) if a.first else d["k1"]
            pl = {c: players_for(take, c, range(d["k0"], k1)) for c in ("cam0", "cam1")}
            name = a.output or ("neural-predicted" if a.predict else "neural-fitted" if a.fit else a.input)
            out = render(take, det, take.out_dir / f"{name}.mp4", a.first, pl,
                         all_frames=a.all_frames, fit=fit, predictions=preds)
            print(f"wrote {out}")
        elif a.cmd == "track":
            from .detect.rerank import suggestion_accuracy
            from .detect.run import image_jumps, stability
            from .label.store import LabelStore
            from .track.online import NET, RULES, track_range
            det = take.out_dir / f"{a.input}.json"
            if not det.is_file():
                raise FileNotFoundError(f"missing {det}: run detect first")
            d = json.loads(det.read_text())
            if "pairs" not in d:
                raise ValueError(f"{det} has no candidate pairs: re-run detect")
            k0, k1 = d["k0"], d["k1"]
            raw = {int(k): v for k, v in d["stereo"].items()}
            detector = d.get("detector", "net" if "net" in a.input else "rules")   # older files: by name
            tracked = track_range({int(k): v for k, v in d["pairs"].items()}, k0, k1,
                                  NET if detector == "net" else RULES)
            name = "tracked" if a.input == "detections" else a.input.replace("detections", "tracked")
            (take.out_dir / f"{name}.json").write_text(json.dumps(
                {"k0": k0, "k1": k1, "stereo": {str(k): v for k, v in tracked.items()}}))
            store = LabelStore(take.labels_dir)
            labelled = [k for k in range(k0, k1) if store.get("cam0", k) and store.get("cam1", k)]
            for label, s_ in (("raw", raw), ("tracked", tracked)):
                acc = suggestion_accuracy({str(k): {"stereo": v} for k, v in s_.items()}, store, labelled)
                st = stability(s_)
                conf = lambda p: "-" if p is None else f"{p:.2f}"
                print(f"{label:8s} guesses {sum(v is not None for v in s_.values()):5d}  "
                      f"jumps >80 px {image_jumps(s_):4d} ({st['jumps_per_min']:.0f} jumps per minute), "
                      f"one-frame excursions {st['excursions']} (median P {conf(st['p_excursion'])} vs "
                      f"{conf(st['p_normal'])} otherwise)  labelled frames: on the ball "
                      f"{acc['hit']}/{acc['visible']}, no guess when no ball {acc['quiet']}/{acc['invisible']}")
            print(f"wrote {take.out_dir / (name + '.json')}")
        elif a.cmd == "train-multi":
            from pathlib import Path
            from .net.multi import Source, train_multi
            ws = list(a.weights or [])
            w = lambda i: ws[i] if i < len(ws) else 1.0
            srcs = [Source.take(take, w(0))]
            for x in a.also:
                srcs.append(Source.take(Take(*(x.split(":", 1) if ":" in x else (x, None))), w(len(srcs))))
            for d in a.stored:
                srcs.append(Source.stored(Path(d), w(len(srcs))))
            r = train_multi(srcs, Path(a.out), init=a.init, epochs=a.epochs, lr=a.lr, width=a.width,
                            teacher=a.teacher, keep_epochs=a.keep_epochs)
            b = r["best"]
            print(f"best: epoch {b['epoch']}, threshold {b['thr']}, worst source's held-out score "
                  f"{b['worst']:.3f} -> {a.out}")
        elif a.cmd == "pick-frames":
            from .label.pick import pick, write
            clips, ev = pick(take, a.n, seed=a.seed)
            path = write(take, clips)
            kinds = {k: sum(c["kind"] == k for c in clips) for k in ev}
            print("events found: " + ", ".join(f"{k} {v}" for k, v in ev.items()))
            print(f"{len(clips)} clips ({sum(len(c['pairs']) for c in clips)} pairs; "
                  + ", ".join(f"{k} {v}" for k, v in kinds.items())
                  + f"; {sum(c['split'] == 'val' for c in clips)} held out) -> {path}")
        elif a.cmd == "live":
            from .detect.run import stability
            import numpy as np
            from .live import run_take
            res, rep = run_take(take, a.first, not a.no_players, False if a.fp32 else None)
            k0 = min(res)
            (take.out_dir / "tracked_live.json").write_text(json.dumps(
                {"k0": k0, "k1": max(res) + 1, "stereo": {str(k): v for k, v in res.items()}, "timing": rep}))
            print(json.dumps(rep, indent=1))
            st = stability(res)
            print(f"live: guesses {sum(v is not None for v in res.values())}/{len(res)}, "
                  f"jumps >80 px {st['jumps']}, one-frame excursions {st['excursions']}")
            ref = take.out_dir / "tracked_net.json"
            if ref.is_file():
                off = {int(k): v for k, v in json.loads(ref.read_text())["stereo"].items()}
                ks = [k for k in res if k in off]
                both = [k for k in ks if res[k] and off[k]]
                near = sum(max(np.hypot(*np.subtract(res[k][c], off[k][c])) for c in CAMS) <= 3 for k in both)
                print(f"vs offline tracked_net over {len(ks)} pairs: both have a ball {len(both)}, "
                      f"same ball (<= 3 px) {near}; offline only {sum(1 for k in ks if off[k] and not res[k])}, "
                      f"live only {sum(1 for k in ks if res[k] and not off[k])}")
            print(f"wrote {take.out_dir / 'tracked_live.json'}")
        elif a.cmd == "physics-params":
            from .predict.params import physics_params
            names = a.segments or [s for s in (take.segments() if take.segments_path.is_file() else {})
                                   if (take.track_dir / s / "fitted_net.json").is_file()] or [None]
            p = physics_params([Take(a.take, s) for s in names])
            out = take.track_dir / "physics_params.json"
            out.write_text(json.dumps(p, indent=1))
            print(f"g = {p['g']:.2f} m/s^2 (from {p['g_flights']} off-wall flights); bounces: "
                  + ", ".join(f"{s} e {p[s]['e']:.2f} grip {p[s]['grip']:.2f} (n={p[s]['n']})"
                              for s in ("floor", "side", "back", "front")))
            print(f"wrote {out}")
        elif a.cmd == "predict":
            from .predict.evaluate import run, score, table
            from .predict.params import load_params
            src = take.out_dir / f"{a.input}.json"
            if not src.is_file():
                raise FileNotFoundError(f"missing {src}: run track first")
            params = load_params(take.track_dir / "physics_params.json")
            if params["source"] == "defaults":
                print("no physics_params.json: using textbook defaults (run physics-params after fit)")
            tracked = json.loads(src.read_text())
            out = take.out_dir / f"{a.input.replace('tracked', 'predictions')}.json"
            fitted = take.out_dir / f"{a.input.replace('tracked', 'fitted')}.json"
            if a.rescore:
                from .predict.engine import Prediction
                if not out.is_file() or not fitted.is_file():
                    raise FileNotFoundError(f"--rescore needs {out.name} and {fitted.name}")
                preds = {d["k"]: Prediction.from_json(d) for d in json.loads(out.read_text())}
                print(table(score(preds, json.loads(fitted.read_text()), take.pair_times())))
                return 0
            preds = run(tracked, take.pair_times() if any(tracked["stereo"].values()) else None,
                        take.cameras(), params, progress=print) if any(tracked["stereo"].values()) else {}
            out.write_text(json.dumps([p.to_json() for _, p in sorted(preds.items())]))
            walls = len({round(p.wall["t"], 2) for p in preds.values()})
            print(f"{len(preds)} predictions from {walls} front-wall hits")
            if fitted.is_file() and preds:
                print(table(score(preds, json.loads(fitted.read_text()), take.pair_times())))
            elif preds:
                print(f"(no {fitted.name}: run fit to score the predictions)")
            print(f"wrote {out}")
        elif a.cmd == "fit":
            from .physics.fit import fit_take
            src = take.out_dir / f"{a.input}.json"
            if not src.is_file():
                raise FileNotFoundError(f"missing {src}: run track first")
            out = take.out_dir / f"{a.input.replace('tracked', 'fitted')}.json"
            res = fit_take(take, src, take.out_dir / f"{a.input.replace('tracked', 'detections')}.json")
            out.write_text(json.dumps(res))
            print(f"wrote {out}")
        elif a.cmd == "label":
            from .label.server import serve
            serve(take, a.port)
    except (CalibrationError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
