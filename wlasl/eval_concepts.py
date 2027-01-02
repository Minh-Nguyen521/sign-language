"""Fast offline quality check for concept pseudo-labels BEFORE training models.

Usage:
  python3 wlasl/eval_concepts.py                # evaluates wlasl/concepts/*.npy
  python3 wlasl/eval_concepts.py --dir path     # another concept directory

Outputs metrics + a PASS/WARN table and saves wlasl/results/concept_quality.json.
No neural training involved (seconds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from concept_features import CONCEPTS, KP_DIR, concepts_from_sequence

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
RES = ROOT / "results"


def topk_acc(y, proba, k=5):
    classes = np.arange(proba.shape[1])
    top = classes[np.argsort(-proba, axis=1)[:, :k]]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def evaluate(vector_dir: Path, with_keypoints: bool = True):
    manifest = json.load(open(META / "wlasl100_manifest.json"))
    items = [m for m in manifest if (vector_dir / f"{m['video_id']}.npy").exists()]
    if not items:
        raise SystemExit(f"no concept vectors in {vector_dir}")
    X = np.stack([np.load(vector_dir / f"{m['video_id']}.npy") for m in items]).astype(np.float32)
    y = np.array([m["label"] for m in items])
    split = np.array([m["split"] for m in items])
    tr, va_s, te = split == "train", split == "val", split == "test"
    n, C = X.shape
    classes = np.unique(y)

    report = {"n": int(n), "n_concepts": int(C), "train": int(tr.sum()),
              "val": int(va_s.sum()), "test": int(te.sum())}

    # 1. per-concept prevalence / variance / mutual information
    mi = mutual_info_classif(X, y, discrete_features=True, random_state=0)
    per = {}
    for i, name in enumerate(CONCEPTS[:C]):
        prev = float(X[:, i].mean())
        per[name] = {"prevalence": round(prev, 3), "std": round(float(X[:, i].std()), 3),
                     "mi_bits": round(float(mi[i]), 4),
                     "constant": bool(X[:, i].std() < 0.05 or prev < 0.03 or prev > 0.97)}
    report["per_concept"] = per
    report["constant_concepts"] = [k for k, v in per.items() if v["constant"]]
    report["mean_mi_bits"] = round(float(mi.mean()), 4)

    # 2. within-class consistency & collision
    purity = []
    for c in classes:
        rows = X[y == c]
        _, cnt = np.unique(rows, axis=0, return_counts=True)
        purity.append(cnt.max() / len(rows))
    report["class_pattern_purity"] = round(float(np.mean(purity)), 3)
    protos = np.stack([X[y == c].mean(0) for c in classes])
    pair_dists = np.linalg.norm(protos[:, None, :] - protos[None, :, :], axis=-1)
    np.fill_diagonal(pair_dists, np.inf)
    report["min_prototype_distance"] = round(float(pair_dists.min()), 3)
    report["median_prototype_distance"] = round(float(np.median(pair_dists[np.isfinite(pair_dists)])), 3)
    report["identical_prototype_pairs"] = int((pair_dists < 1e-6).sum() // 2)

    # 3. redundancy / effective dimensionality
    corr = np.corrcoef(X.T)
    corr = np.nan_to_num(corr)
    report["mean_abs_correlation"] = round(float(np.mean(np.abs(corr[np.triu_indices(C, 1)]))), 3)
    pca = PCA().fit(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    report["pca_dims_90"] = int(np.searchsorted(cum, 0.9) + 1)
    report["pca_dims_95"] = int(np.searchsorted(cum, 0.95) + 1)

    # 4. predictive ceiling on official split (concept -> label, no visual encoder)
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va_s]), scaler.transform(X[te])
    probes = {}
    for name, clf in [
        ("logreg", LogisticRegression(max_iter=1000, C=0.5)),
        ("knn5", KNeighborsClassifier(5)),
        ("extratrees", ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1)),
    ]:
        clf.fit(Xtr, y[tr])
        p_va = clf.predict_proba(Xva)
        p_te = clf.predict_proba(Xte)
        # align columns to all classes
        def align(p):
            out = np.zeros((len(p), len(classes)))
            for j, c in enumerate(clf.classes_):
                out[:, np.where(classes == c)[0][0]] = p[:, j]
            return out
        p_va, p_te = align(p_va), align(p_te)
        probes[name] = {
            "val_top1": round(float(accuracy_score(y[va_s], p_va.argmax(1))), 3),
            "val_top5": round(topk_acc(y[va_s], p_va), 3),
            "test_top1": round(float(accuracy_score(y[te], p_te.argmax(1))), 3),
            "test_top5": round(topk_acc(y[te], p_te), 3),
        }
    report["probes"] = probes

    # --- statistical calibration of the concept->label oracle probe
    # (upper bound on what any pure concept-bottleneck classifier can reach)
    best_name = max(probes, key=lambda k: probes[k]["test_top1"])
    # recompute best probe to keep its test probabilities
    best_clf = {
        "logreg": LogisticRegression(max_iter=1000, C=0.5),
        "knn5": KNeighborsClassifier(5),
        "extratrees": ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    }[best_name]
    best_clf.fit(Xtr, y[tr])
    p_te = best_clf.predict_proba(Xte)
    pred = np.array([best_clf.classes_[i] for i in np.argmax(p_te, axis=1)])
    acc = float(np.mean(pred == y[te]))
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, len(y[te]), len(y[te]))
        boot.append(float(np.mean(pred[idx] == y[te][idx])))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    perm = np.mean([rng.permutation(y[te]) for _ in range(500)], axis=0)
    perm_acc = np.array([float(np.mean(pred == perm[i])) for i in range(len(perm))])
    p_val = float(np.mean(perm_acc >= acc))
    report["oracle_probe"] = {
        "model": best_name,
        "test_top1": round(acc, 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "perm_p_value": round(p_val, 4),
        "chance": round(1.0 / len(classes), 3),
    }

    # 5. split-half temporal stability of heuristic concepts (keypoints only)
    if with_keypoints and (KP_DIR / f"{items[0]['video_id']}.npy").exists():
        agree = []
        for m in items:
            kp = KP_DIR / f"{m['video_id']}.npy"
            if not kp.exists():
                continue
            seq = np.load(kp)
            T = seq.shape[0]
            c_h1 = concepts_from_sequence(seq[: T // 2])
            c_h2 = concepts_from_sequence(seq[T // 2:])
            agree.append(np.mean(c_h1 == c_h2))
        report["split_half_stability"] = round(float(np.mean(agree)), 3)

    # verdict
    best_probe = max(v["test_top1"] for v in probes.values())
    checks = {
        "constant_concepts <= 3": len(report["constant_concepts"]) <= 3,
        "mean_mi_bits >= 0.05": report["mean_mi_bits"] >= 0.05,
        "class_pattern_purity >= 0.35": report["class_pattern_purity"] >= 0.35,
        "identical_prototype_pairs == 0": report["identical_prototype_pairs"] == 0,
        "probe_test_top1 >= 0.25": best_probe >= 0.25,
        "split_half_stability >= 0.75": report.get("split_half_stability", 0) >= 0.75,
    }
    report["checks"] = checks
    report["best_probe_test_top1"] = best_probe
    report["verdict"] = "PASS" if sum(checks.values()) >= 5 else (
        "WARN" if sum(checks.values()) >= 3 else "FAIL")
    return report


def decide(report, baseline_top1):
    """Map oracle probe + stability into a training decision for concept bottleneck."""
    oracle = report["oracle_probe"]["test_top1"]
    ci_lo = report["oracle_probe"]["ci95"][0]
    if oracle < 0.15 or report["oracle_probe"]["perm_p_value"] > 0.05:
        decision, reason = "REJECT", (
            "Concept->label oracle probe is near chance / not significant: "
            "concepts do not carry enough label information.")
    elif oracle < baseline_top1 * 0.9:
        decision, reason = "AUXILIARY_ONLY", (
            f"Oracle ceiling {oracle:.3f} is below baseline {baseline_top1:.3f} "
            f"(ratio {oracle / baseline_top1:.2f}). A pure concept bottleneck cannot "
            "reach baseline; use concepts only as auxiliary/dual-branch signal.")
    else:
        decision, reason = "READY_FOR_BOTTLENECK", (
            f"Oracle ceiling {oracle:.3f} (CI95 low {ci_lo:.3f}) is close to baseline "
            f"{baseline_top1:.3f}; concept bottleneck can be trained directly.")
    report["decision"] = {
        "decision": decision,
        "reason": reason,
        "oracle_ceiling": oracle,
        "baseline_top1": baseline_top1,
        "oracle_to_baseline_ratio": round(oracle / baseline_top1, 3),
    }
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=str(ROOT / "concepts"))
    p.add_argument("--baseline-top1", type=float, default=0.51,
                   help="best non-concept pose model test top-1 on same split")
    args = p.parse_args()
    rep = evaluate(Path(args.dir))
    rep = decide(rep, args.baseline_top1)
    RES.mkdir(exist_ok=True)
    (RES / "concept_quality.json").write_text(json.dumps(rep, indent=2))
    print(f"clips={rep['n']} concepts={rep['n_concepts']} "
          f"train/val/test={rep['train']}/{rep['val']}/{rep['test']}")
    print(f"Verdict: {rep['verdict']} | best concept->label probe test top-1: "
          f"{rep['best_probe_test_top1']:.3f}")
    for k, v in rep["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"constant concepts ({len(rep['constant_concepts'])}): {rep['constant_concepts']}")
    print(f"mean MI={rep['mean_mi_bits']:.4f} bits, class pattern purity={rep['class_pattern_purity']}, "
          f"identical prototype pairs={rep['identical_prototype_pairs']}, "
          f"mean|corr|={rep['mean_abs_correlation']}, PCA90={rep['pca_dims_90']}, "
          f"stability={rep.get('split_half_stability', 'n/a')}")
    print("probes:", json.dumps(rep["probes"], indent=2))
    op = rep["oracle_probe"]
    print(f"oracle probe: {op['model']} top1={op['test_top1']:.3f} "
          f"CI95={op['ci95']} perm_p={op['perm_p_value']} chance={op['chance']}")
    d = rep["decision"]
    print(f"DECISION: {d['decision']} (oracle/baseline={d['oracle_to_baseline_ratio']})")
    print(f"  {d['reason']}")
    print(f"saved -> {RES / 'concept_quality.json'}")


if __name__ == "__main__":
    main()
