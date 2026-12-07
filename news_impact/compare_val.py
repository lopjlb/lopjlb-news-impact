"""Compare all val baselines, SFT ablations, and ensemble with cluster-bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from news_impact.baselines import (
    DEFAULT_MODEL_ID,
    MOVE_BUCKETS,
    VOL_BUCKETS,
    NoMoveBaseline,
    SentimentBaseline,
    SurpriseOnlyBaseline,
    _thresholds_for,
    cluster_weights,
    direction_accuracy_non_flat,
    macro_f1,
    parse_model_response,
    prompt_cache_key,
    spearman_rank_corr,
    targets_for,
)
from news_impact.labels import direction_from_bucket
from news_impact.stats_eval import (
    EconTabularBaseline,
    expected_from_probs,
    fit_bucket_centroids,
    paired_cluster_bootstrap_delta,
    ranked_probability_score,
    score_probabilistic,
    softmax_from_logprobs,
)
from news_impact.tinker_eval import format_eval_prompt

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "data" / "labels"
V2_DIR = ROOT / "data" / "labels_v2"
RUNS_DIR = ROOT / "data" / "evals" / "sft_runs"
SFT_CACHE_DIR = ROOT / "data" / "evals" / "sft_cache"
TINKER_CACHE_DIR = ROOT / "data" / "evals" / "tinker_cache"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _attach_onehot_probs(preds: list[dict], label_kind: str) -> list[dict]:
    out: list[dict] = []
    for p in preds:
        item = dict(p)
        for target_name, bucket_key, _ in targets_for(label_kind):
            pkey = f"probs_{target_name}"
            if pkey not in item:
                b = item[bucket_key]
                item[pkey] = {k: (1.0 if k == b else 0.0) for k in MOVE_BUCKETS}
        if "vol_probs" not in item:
            vb = item["vol_bucket"]
            item["vol_probs"] = {k: (1.0 if k == vb else 0.0) for k in VOL_BUCKETS}
        out.append(item)
    return out


def _load_zero_shot_preds(
    v1_val: list[dict],
    dataset: str,
    centroids: dict[str, dict[str, float]],
) -> list[dict]:
    cache_path = TINKER_CACHE_DIR / f"{dataset}_val.jsonl"
    cached: dict[str, dict] = {}
    for line in cache_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            if "key" in obj:
                cached[obj["key"]] = obj

    preds: list[dict] = []
    for row in v1_val:
        prompt = format_eval_prompt(row["messages"][0]["content"], dataset)
        key = prompt_cache_key(DEFAULT_MODEL_ID, prompt)
        entry = cached.get(key)
        parsed = parse_model_response(entry["text"], label_kind=dataset) if entry else None
        if parsed is None:
            parsed = {
                "direction": "flat",
                "bucket_5": "flat",
                "bucket_30": "flat",
                "bucket_60": "flat",
                "excess_5": 0.0,
                "excess_30": 0.0,
                "excess_60": 0.0,
                "vol_bucket": "mid",
                "vol_probs": {k: 1.0 / 3.0 for k in VOL_BUCKETS},
                **(
                    {"gap_direction": "flat", "gap_bucket": "flat", "gap_excess": 0.0}
                    if dataset == "next_open"
                    else {}
                ),
            }
        preds.append(parsed)
    return _attach_onehot_probs(preds, dataset)


def _load_sft_preds(
    run_name: str,
    tinker_path: str,
    rows: list[dict],
    dataset: str,
    centroids: dict[str, dict[str, float]],
) -> list[dict]:
    cache_path = SFT_CACHE_DIR / f"{run_name}_{dataset}_val.jsonl"
    cached: dict[str, dict] = {}
    for line in cache_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            if "key" in obj:
                cached[obj["key"]] = obj

    import hashlib

    preds: list[dict] = []
    for row in rows:
        prompt = row["messages"][0]["content"]
        key = hashlib.sha256(f"{tinker_path}\n{dataset}\n{prompt}".encode("utf-8")).hexdigest()
        entry = cached[key]
        g = entry["greedy"]
        probs_30 = softmax_from_logprobs(entry["lp_30"], MOVE_BUCKETS)
        probs_vol = softmax_from_logprobs(entry["lp_vol"], VOL_BUCKETS)
        item = {
            "direction": g["direction"],
            "bucket_5": g["bucket_5"],
            "bucket_30": g["bucket_30"],
            "bucket_60": g["bucket_60"],
            "excess_5": float(centroids["5"][g["bucket_5"]]),
            "excess_30": expected_from_probs(probs_30, centroids["30"]),
            "excess_60": float(centroids["60"][g["bucket_60"]]),
            "probs_30": probs_30,
            "vol_bucket": g["vol_bucket"],
            "vol_probs": probs_vol,
        }
        if dataset == "next_open" and entry.get("lp_gap"):
            probs_gap = softmax_from_logprobs(entry["lp_gap"], MOVE_BUCKETS)
            item["gap_direction"] = g["gap_direction"]
            item["gap_bucket"] = g["gap_bucket"]
            item["probs_gap"] = probs_gap
            item["gap_excess"] = expected_from_probs(probs_gap, centroids["gap"])
        preds.append(_attach_onehot_probs([item], dataset)[0])
    return preds


def _blend_probs(p_a: dict[str, float], p_b: dict[str, float], labels: tuple[str, ...]) -> dict[str, float]:
    out = {k: 0.5 * float(p_a[k]) + 0.5 * float(p_b[k]) for k in labels}
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def _ensemble_preds(
    preds_sft: list[dict],
    preds_tab: list[dict],
    dataset: str,
    centroids: dict[str, dict[str, float]],
    thresholds: dict[str, dict[str, float]],
) -> list[dict]:
    from news_impact.labels import move_bucket

    out: list[dict] = []
    for ps, pt in zip(preds_sft, preds_tab):
        p30 = _blend_probs(ps["probs_30"], pt["probs_30"], MOVE_BUCKETS)
        exp30 = expected_from_probs(p30, centroids["30"])
        b30 = move_bucket(exp30, thresholds["30"])
        vprobs = _blend_probs(ps["vol_probs"], pt["vol_probs"], VOL_BUCKETS)
        vb = max(VOL_BUCKETS, key=lambda k: vprobs[k])
        item = {
            "direction": direction_from_bucket(b30),
            "bucket_5": pt["bucket_5"],
            "bucket_30": b30,
            "bucket_60": pt["bucket_60"],
            "excess_5": pt["excess_5"],
            "excess_30": exp30,
            "excess_60": pt["excess_60"],
            "probs_30": p30,
            "vol_bucket": vb,
            "vol_probs": vprobs,
        }
        if dataset == "next_open":
            pgap = _blend_probs(ps["probs_gap"], pt["probs_gap"], MOVE_BUCKETS)
            expgap = expected_from_probs(pgap, centroids["gap"])
            bgap = move_bucket(expgap, thresholds["gap"])
            item["gap_direction"] = direction_from_bucket(bgap)
            item["gap_bucket"] = bgap
            item["probs_gap"] = pgap
            item["gap_excess"] = expgap
        out.append(_attach_onehot_probs([item], dataset)[0])
    return out


def _paired_tests(
    rows: list[dict],
    preds_a: list[dict],
    preds_b: list[dict],
    dataset: str,
    centroids: dict[str, dict[str, float]],
    n_boot: int = 2000,
) -> dict:
    primary = "gap" if dataset == "next_open" else "30"
    bkey = "gap_bucket" if primary == "gap" else "bucket_30"
    ekey = "gap_excess" if primary == "gap" else "excess_30"
    pkey = f"probs_{primary}"
    cw = cluster_weights(rows)

    def _dir(preds: list[dict]):
        return lambda idxs: direction_accuracy_non_flat(
            [rows[i][bkey] for i in idxs], [preds[i][bkey] for i in idxs]
        )["accuracy"]

    def _cl_dir(preds: list[dict]):
        return lambda idxs: direction_accuracy_non_flat(
            [rows[i][bkey] for i in idxs], [preds[i][bkey] for i in idxs], [cw[i] for i in idxs]
        )["accuracy"]

    def _mf1(preds: list[dict]):
        return lambda idxs: macro_f1(
            [rows[i][bkey] for i in idxs], [preds[i][bkey] for i in idxs], MOVE_BUCKETS
        )

    def _spear(preds: list[dict]):
        return lambda idxs: spearman_rank_corr(
            [expected_from_probs(preds[i][pkey], centroids[primary]) for i in idxs],
            [float(rows[i][ekey]) for i in idxs],
        )

    def _rps(preds: list[dict]):
        return lambda idxs: ranked_probability_score(
            [rows[i][bkey] for i in idxs], [preds[i][pkey] for i in idxs], MOVE_BUCKETS
        )

    def _vol_rps(preds: list[dict]):
        return lambda idxs: ranked_probability_score(
            [rows[i]["vol_bucket"] for i in idxs], [preds[i]["vol_probs"] for i in idxs], VOL_BUCKETS
        )

    return {
        "dir_nf": paired_cluster_bootstrap_delta(rows, _dir(preds_a), _dir(preds_b), n_boot=n_boot),
        "cl_dir": paired_cluster_bootstrap_delta(rows, _cl_dir(preds_a), _cl_dir(preds_b), n_boot=n_boot),
        "macro_f1": paired_cluster_bootstrap_delta(rows, _mf1(preds_a), _mf1(preds_b), n_boot=n_boot),
        "spearman": paired_cluster_bootstrap_delta(rows, _spear(preds_a), _spear(preds_b), n_boot=n_boot),
        "rps": paired_cluster_bootstrap_delta(rows, _rps(preds_a), _rps(preds_b), n_boot=n_boot),
        "vol_rps": paired_cluster_bootstrap_delta(rows, _vol_rps(preds_a), _vol_rps(preds_b), n_boot=n_boot),
    }


def compare_all(run_names: list[str], n_boot: int = 2000) -> dict:
    out: dict = {"split": "val", "datasets": {}}

    for ds, prefix in (("next_open", "next_open_"), ("rth", "")):
        v1_tr = _load_jsonl(V1_DIR / f"{prefix}train.jsonl")
        v1_va = _load_jsonl(V1_DIR / f"{prefix}val.jsonl")
        v2_tr = _load_jsonl(V2_DIR / f"{prefix}train.jsonl")
        v2_va = _load_jsonl(V2_DIR / f"{prefix}val.jsonl")
        move_t, _ = _thresholds_for(V2_DIR, ds, v2_tr)

        targets = ("gap", "5", "30", "60") if ds == "next_open" else ("5", "30", "60")
        centroids = {
            t: fit_bucket_centroids(
                v2_tr,
                f"bucket_{t}" if t != "gap" else "gap_bucket",
                f"excess_{t}" if t != "gap" else "gap_excess",
            )
            for t in targets
        }

        preds_map: dict[str, list[dict]] = {}
        rows_map: dict[str, list[dict]] = {}
        extra_meta: dict[str, dict] = {}

        for bname, model in (
            ("no_move", NoMoveBaseline().fit(v1_tr, ds)),
            ("sentiment", SentimentBaseline().fit(v1_tr, ds)),
            ("surprise_only", SurpriseOnlyBaseline().fit(v1_tr, ds, move_t)),
        ):
            p, m = model.predict(v1_va)
            preds_map[bname] = _attach_onehot_probs(p, ds)
            rows_map[bname] = v1_va
            extra_meta[bname] = m

        preds_map["inkling_zero_shot"] = _load_zero_shot_preds(v1_va, ds, centroids)
        rows_map["inkling_zero_shot"] = v1_va
        extra_meta["inkling_zero_shot"] = {"status": "ok"}

        tab = EconTabularBaseline().fit(v2_tr, ds, move_t)
        p_tab, m_tab = tab.predict(v2_va)
        preds_map["econ_tabular"] = p_tab
        rows_map["econ_tabular"] = v2_va
        extra_meta["econ_tabular"] = m_tab

        for rname in run_names:
            summary_path = RUNS_DIR / rname / "summary.json"
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text())
            if ds not in summary.get("val_evals", {}):
                continue
            src_rows = v1_va if "v1" in summary.get("labels_dir", "") or rname.startswith("no_v1") else v2_va
            if summary.get("labels_dir", "").endswith("labels"):
                src_rows = v1_va
            preds_map[rname] = _load_sft_preds(rname, summary["best_tinker_path"], src_rows, ds, centroids)
            rows_map[rname] = src_rows
            extra_meta[rname] = {
                "best_step": summary["best_step"],
                "best_select_nll": summary["best_select_nll"],
                "best_tinker_path": summary["best_tinker_path"],
                "train_wall_seconds": summary["train_wall_seconds"],
                "total_train_tokens": summary["tokens"]["total_train_tokens"],
            }

        # Pick best SFT model on this dataset by primary RPS (lowest), fallback macro_f1.
        sft_candidates = [r for r in run_names if r in preds_map]
        scored_models: dict[str, dict] = {}
        for mname, preds in preds_map.items():
            sc = score_probabilistic(rows_map[mname], preds, ds, train_centroids=centroids, n_boot=n_boot)
            scored_models[mname] = {**extra_meta[mname], **sc}

        if sft_candidates:
            best_sft = min(
                sft_candidates,
                key=lambda k: scored_models[k]["bootstrap_ci"]["rps"]["point"],
            )
            ens_preds = _ensemble_preds(preds_map[best_sft], preds_map["econ_tabular"], ds, centroids, move_t)
            scored_models["ensemble_50_50"] = {
                "components": [best_sft, "econ_tabular"],
                **score_probabilistic(v2_va, ens_preds, ds, train_centroids=centroids, n_boot=n_boot),
            }
            paired = {
                "best_sft_model": best_sft,
                "best_sft_vs_zero_shot": _paired_tests(
                    v2_va, preds_map[best_sft], preds_map["inkling_zero_shot"], ds, centroids, n_boot=n_boot
                ),
                "best_sft_vs_econ_tabular": _paired_tests(
                    v2_va, preds_map[best_sft], preds_map["econ_tabular"], ds, centroids, n_boot=n_boot
                ),
                "ensemble_vs_econ_tabular": _paired_tests(
                    v2_va, ens_preds, preds_map["econ_tabular"], ds, centroids, n_boot=n_boot
                ),
            }
        else:
            paired = {}

        out["datasets"][ds] = {
            "eval_n": len(v2_va),
            "models": scored_models,
            "paired_tests": paired,
        }

    return out


def print_table(report: dict) -> None:
    for ds_name, ds in report["datasets"].items():
        primary = "gap" if ds_name == "next_open" else "30"
        print(f"\n=== {ds_name} (val n={ds['eval_n']}, primary={primary}) ===")
        print(
            f"{'model':<24} {'dir_nf':>7} {'cl_dir':>7} {'acc_cal':>7} {'mF1':>6} "
            f"{'spear':>6} {'nll':>6} {'brier':>6} {'rps':>6} | {'v_acc':>6} {'v_brier':>7} {'v_rps':>6} {'mono':>5}"
        )
        for mname, m in ds["models"].items():
            hp = m["horizons"][primary]
            da = hp["row"]["direction_non_flat"]
            cw = hp["cluster_weighted"]["direction_non_flat"]
            pb = hp.get("prob", {})
            vc = m["vol_30"]
            vp = vc.get("prob", {})
            nll_s = f"{pb['nll']:6.3f}" if pb.get("nll") is not None and "probs" not in mname and mname not in ("no_move", "sentiment", "surprise_only", "inkling_zero_shot") else "   n/a"
            acc_cal = f"{da['accuracy_when_called']*100:6.1f}%" if da["accuracy_when_called"] is not None else "    n/a"
            sp = pb.get("spearman_expected")
            sp_s = f"{sp:6.3f}" if sp is not None else "   n/a"
            mono_s = "  yes" if vc["row"]["monotone"] is True else ("   no" if vc["row"]["monotone"] is False else "  n/a")
            print(
                f"{mname:<24} "
                f"{da['accuracy']*100:6.1f}% "
                f"{cw['accuracy']*100:6.1f}% "
                f"{acc_cal:>7} "
                f"{hp['row']['macro_f1']:6.3f} "
                f"{sp_s:>6} "
                f"{nll_s:>6} "
                f"{pb.get('brier', 0.0):6.3f} "
                f"{pb.get('rps', 0.0):6.3f} | "
                f"{vc['row']['accuracy']*100:5.1f}% "
                f"{vc['row']['brier']:7.3f} "
                f"{vp.get('rps', 0.0):6.3f} "
                f"{mono_s:>5}"
            )
        pt = ds.get("paired_tests", {})
        if pt:
            print(f"  Best SFT: {pt['best_sft_model']}")
            for cmp_name in ("best_sft_vs_zero_shot", "best_sft_vs_econ_tabular", "ensemble_vs_econ_tabular"):
                if cmp_name not in pt:
                    continue
                d = pt[cmp_name]
                print(
                    f"    {cmp_name}: "
                    f"delta_dir={d['dir_nf']['delta']:+.3f} (p={d['dir_nf']['p_two_sided']:.3f}), "
                    f"delta_rps={d['rps']['delta']:+.4f} (p={d['rps']['p_two_sided']:.3f}), "
                    f"delta_spear={d['spearman']['delta']:+.3f} (p={d['spearman']['p_two_sided']:.3f}), "
                    f"delta_vol_rps={d['vol_rps']['delta']:+.4f} (p={d['vol_rps']['p_two_sided']:.3f})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare val baselines and SFT ablation checkpoints.")
    parser.add_argument(
        "--runs",
        nargs="*",
        default=["no_v1_r16_lr1.5e4", "no_v2_r16_lr1.5e4", "no_v2_pf_r16_lr1.5e4", "no_v2_r32_lr8e5", "joint_v2_r32_lr1.5e4"],
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "evals" / "sft_ablation_val.json")
    args = parser.parse_args()

    report = compare_all(args.runs, n_boot=args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print_table(report)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
