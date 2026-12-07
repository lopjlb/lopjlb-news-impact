"""Walk-forward Empirical Bayes & econometric study on data/labels_macro_v3 (test strictly sealed)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from news_impact.baselines import (
    MOVE_BUCKETS,
    direction_accuracy_non_flat,
    macro_f1,
    spearman_rank_corr,
)
from news_impact.bayes_macro import (
    BayesianHarVixVolModel,
    BayesianMacroModel,
    campbell_thompson_r2,
    clark_west_test,
    diebold_mariano_test,
    mde_power_table,
    paired_session_bootstrap,
    student_t_crps,
    student_t_logpdf,
    yao_stacking_weights,
)
from news_impact.labels import ET, fit_move_thresholds, fit_vol_thresholds, move_bucket, vol_bucket
from news_impact.stats_eval import (
    expected_from_probs,
    fit_bucket_centroids,
    multiclass_brier,
    multiclass_log_loss,
    ranked_probability_score,
    softmax_from_logprobs,
)

V3_DIR = ROOT / "data" / "labels_macro_v3"
V2_VAL_PATH = ROOT / "data" / "labels_v2" / "next_open_val.jsonl"
C1_FIX_SUMMARY = ROOT / "data" / "evals" / "sft_runs" / "no_v2_pf_r16_lr1.5e4" / "summary.json"
C1_FIX_CACHE = ROOT / "data" / "evals" / "sft_cache" / "no_v2_pf_r16_lr1.5e4_next_open_val.jsonl"
GENERAL_NEWS_PARQUET_DIR = Path(
    os.environ.get("GENERAL_NEWS_PARQUET_DIR", str(ROOT / "data" / "archive" / "news" / "parquet" / "feed=general"))
)
OUT_PATH = ROOT / "data" / "evals" / "bayes_econ_study.json"

MODEL_SPECS = (
    ("null_emp", dict(mode="null", heteroskedastic=False, zero_intercept=False, symmetric_prior=False)),
    ("null_sym", dict(mode="null", heteroskedastic=False, zero_intercept=True, symmetric_prior=True)),
    ("family_pooled", dict(mode="family_pooled", heteroskedastic=False, zero_intercept=False, symmetric_prior=False)),
    ("bayes_hier", dict(mode="hier", heteroskedastic=False, zero_intercept=False, symmetric_prior=False)),
    ("bayes_hier_gls", dict(mode="hier", heteroskedastic=True, zero_intercept=False, symmetric_prior=False)),
    ("bayes_hier_regime", dict(mode="hier_regime", heteroskedastic=True, zero_intercept=False, symmetric_prior=False)),
    ("bayes_hier_regime_sym", dict(mode="hier_regime", heteroskedastic=True, zero_intercept=True, symmetric_prior=True)),
)
WF_YEARS = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)


def _load_jsonl_guarded(path: Path) -> list[dict]:
    if "test" in path.name:
        raise RuntimeError(f"Refusing to open sealed test file: {path}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _prob_to_call_bucket(probs: dict[str, float]) -> str:
    pup = probs["up"] + probs["up_big"]
    pdn = probs["down"] + probs["down_big"]
    pf = probs["flat"]
    d3 = max([("up", pup), ("down", pdn), ("flat", pf)], key=lambda x: x[1])[0]
    if d3 == "flat":
        return "flat"
    return d3 if probs[d3] >= probs[f"{d3}_big"] else f"{d3}_big"


def _score_move_predictions(
    rows: list[dict],
    probs_list: list[dict[str, float]],
    dists: list[tuple[float, float, float]],
    y_vals: list[float],
    y_buckets: list[str],
    y_bench_null: list[float] | None = None,
) -> dict:
    locs = [d[1] for d in dists]
    pred_buckets = [_prob_to_call_bucket(p) for p in probs_list]
    da = direction_accuracy_non_flat(y_buckets, pred_buckets)
    mf1 = macro_f1(y_buckets, pred_buckets, MOVE_BUCKETS)
    sp_loc = spearman_rank_corr(locs, y_vals)
    nll = multiclass_log_loss(y_buckets, probs_list, MOVE_BUCKETS)
    brier = multiclass_brier(y_buckets, probs_list, MOVE_BUCKETS)
    rps = ranked_probability_score(y_buckets, probs_list, MOVE_BUCKETS)

    row_nll = [-math.log(max(p[yb], 1e-12)) for p, yb in zip(probs_list, y_buckets)]
    row_rps = [float(ranked_probability_score([yb], [p], MOVE_BUCKETS)) for p, yb in zip(probs_list, y_buckets)]
    row_se = [(yv - loc) ** 2 for yv, loc in zip(y_vals, locs)]
    row_crps = [student_t_crps(yv, d[0], d[1], d[2]) for yv, d in zip(y_vals, dists)]
    row_logpdf = [student_t_logpdf(yv, d[0], d[1], d[2]) for yv, d in zip(y_vals, dists)]

    res = {
        "n": len(rows),
        "dir_nf": da["accuracy"],
        "n_non_flat": da["n_non_flat"],
        "n_called": da["n_pred_non_flat"],
        "acc_when_called": da["accuracy_when_called"],
        "macro_f1": mf1,
        "spearman": sp_loc,
        "nll": nll,
        "brier": brier,
        "rps": rps,
        "mean_crps": sum(row_crps) / len(row_crps),
        "mean_log_score": sum(row_logpdf) / len(row_logpdf),
        "r2_ct": campbell_thompson_r2(y_vals, locs, y_bench_null) if y_bench_null is not None else 0.0,
        "row_nll": row_nll,
        "row_rps": row_rps,
        "row_se": row_se,
        "row_logpdf": row_logpdf,
        "locs": locs,
        "probs": probs_list,
    }
    return res


def _run_target_walkforward(
    train_rows: list[dict],
    val_rows: list[dict],
    target_key: str,
    bucket_key: str,
    scale_key: str | None,
) -> dict:
    # 1) Expanding annual walk-forward OOS over 2017..2025
    wf_rows: list[dict] = []
    wf_preds: dict[str, dict[str, list]] = {
        name: {"probs": [], "dists": [], "y_vals": [], "y_buckets": []} for name, _ in MODEL_SPECS
    }
    by_year_preds: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for yr in WF_YEARS:
        cutoff = f"{yr}-01-01"
        end_excl = f"{yr + 1}-01-01"
        fold_tr = [r for r in train_rows if r["session"] < cutoff]
        fold_ev = [r for r in train_rows if cutoff <= r["session"] < end_excl]
        if len(fold_tr) < 30 or not fold_ev:
            continue
        thresh = fit_move_thresholds([float(r[target_key]) for r in fold_tr])
        fold_ev_buckets = [move_bucket(float(r[target_key]), thresh) for r in fold_ev]

        wf_rows.extend(fold_ev)
        for name, kw in MODEL_SPECS:
            mdl = BayesianMacroModel(**kw).fit(fold_tr, target_key=target_key, scale_key=scale_key, bucket_key=bucket_key)
            dists = mdl.predict_dist(fold_ev)
            probs, _ = mdl.predict_buckets(fold_ev, thresh)
            y_v = [float(r[target_key]) for r in fold_ev]
            wf_preds[name]["probs"].extend(probs)
            wf_preds[name]["dists"].extend(dists)
            wf_preds[name]["y_vals"].extend(y_v)
            wf_preds[name]["y_buckets"].extend(fold_ev_buckets)
            by_year_preds[str(yr)][name] = [dists, probs, y_v, fold_ev_buckets]

    wf_scored: dict[str, dict] = {}
    null_wf_locs = [d[1] for d in wf_preds["null_emp"]["dists"]]
    for name, _ in MODEL_SPECS:
        wf_scored[name] = _score_move_predictions(
            wf_rows,
            wf_preds[name]["probs"],
            wf_preds[name]["dists"],
            wf_preds[name]["y_vals"],
            wf_preds[name]["y_buckets"],
            y_bench_null=null_wf_locs,
        )

    # Pairwise tests vs null_emp on walk-forward OOF
    sessions_wf = [r["session"] for r in wf_rows]
    null_sc = wf_scored["null_emp"]
    wf_tests: dict[str, dict] = {}
    for name, _ in MODEL_SPECS:
        if name == "null_emp":
            continue
        sc = wf_scored[name]
        wf_tests[name] = {
            "clark_west": clark_west_test(wf_preds[name]["y_vals"], sc["locs"], null_sc["locs"]),
            "dm_rps": diebold_mariano_test(sc["row_rps"], null_sc["row_rps"]),
            "dm_nll": diebold_mariano_test(sc["row_nll"], null_sc["row_nll"]),
            "dm_se": diebold_mariano_test(sc["row_se"], null_sc["row_se"]),
            "boot_rps": paired_session_bootstrap(sessions_wf, sc["row_rps"], null_sc["row_rps"]),
            "boot_nll": paired_session_bootstrap(sessions_wf, sc["row_nll"], null_sc["row_nll"]),
        }

    # Subgroup breakdowns on walk-forward OOF for main hierarchical models
    subgroups: dict[str, dict] = {}
    if wf_rows:
        masks = {
            "family:inflation": [r["primary_family"] == "inflation" for r in wf_rows],
            "family:labor": [r["primary_family"] == "labor" for r in wf_rows],
            "family:growth_activity": [r["primary_family"] == "growth_activity" for r in wf_rows],
            "corr_60d>0 (rates_regime)": [(r["features"].get("spy_tlt_corr_60d") or 0.0) > 0.0 for r in wf_rows],
            "corr_60d<=0 (growth_regime)": [(r["features"].get("spy_tlt_corr_60d") or 0.0) <= 0.0 for r in wf_rows],
            "prior_CPI>=3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) >= 3.0 for r in wf_rows],
            "prior_CPI<3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) < 3.0 for r in wf_rows],
        }
        for sname, mask in masks.items():
            idxs = [i for i, keep in enumerate(mask) if keep]
            if len(idxs) < 8:
                continue
            sub_res: dict[str, dict] = {}
            y_v = [wf_preds["null_emp"]["y_vals"][i] for i in idxs]
            y_b = [wf_preds["null_emp"]["y_buckets"][i] for i in idxs]
            y_null = [null_wf_locs[i] for i in idxs]
            for mname in ("family_pooled", "bayes_hier_gls", "bayes_hier_regime"):
                sc = _score_move_predictions(
                    [wf_rows[i] for i in idxs],
                    [wf_preds[mname]["probs"][i] for i in idxs],
                    [wf_preds[mname]["dists"][i] for i in idxs],
                    y_v,
                    y_b,
                    y_bench_null=y_null,
                )
                sub_res[mname] = {
                    "n": len(idxs),
                    "spearman": round(sc["spearman"], 4),
                    "r2_ct": round(sc["r2_ct"], 4),
                    "rps": round(sc["rps"], 4),
                    "dir_nf": round(sc["dir_nf"], 4),
                    "acc_called": round(sc["acc_when_called"], 4) if sc["acc_when_called"] is not None else None,
                    "cw_p": round(clark_west_test(y_v, sc["locs"], y_null)["p_one_sided"], 4),
                }
            subgroups[sname] = sub_res

    # Year-by-year table on bayes_hier_gls vs null_emp
    by_year_summary: dict[str, dict] = {}
    for yr_str, mdict in sorted(by_year_preds.items()):
        d_h, p_h, y_v, y_b = mdict["bayes_hier_gls"]
        d_n, p_n, _, _ = mdict["null_emp"]
        sc_h = _score_move_predictions([], p_h, d_h, y_v, y_b, [x[1] for x in d_n])
        sc_n = _score_move_predictions([], p_n, d_n, y_v, y_b)
        by_year_summary[yr_str] = {
            "n": len(y_v),
            "spearman": round(sc_h["spearman"], 3),
            "r2_ct": round(sc_h["r2_ct"], 3),
            "rps": round(sc_h["rps"], 4),
            "null_rps": round(sc_n["rps"], 4),
            "dir_nf": round(sc_h["dir_nf"], 3),
        }

    # Yao (2018) stacking weights among econ models on walk-forward OOF
    stack_models = ("null_emp", "family_pooled", "bayes_hier_gls", "bayes_hier_regime")
    lp_bucket_mat = np.column_stack(
        [
            [-x for x in wf_scored[m]["row_nll"]]
            for m in stack_models
        ]
    )
    lp_cont_mat = np.column_stack([wf_scored[m]["row_logpdf"] for m in stack_models])
    yao_oof = {
        "models": list(stack_models),
        "bucket_log_weights": [round(x, 4) for x in yao_stacking_weights(lp_bucket_mat)],
        "continuous_t_weights": [round(x, 4) for x in yao_stacking_weights(lp_cont_mat)],
    }

    # 2) Full-train fits (<=2025-12-30) -> Bayes factors, posteriors, and locked 2026 val + 2024-2025 scale ablation
    full_thresh = fit_move_thresholds([float(r[target_key]) for r in train_rows])
    y_val = [float(r[target_key]) for r in val_rows]
    yb_val = [str(r[bucket_key]) for r in val_rows]
    val_scored: dict[str, dict] = {}
    full_models: dict[str, BayesianMacroModel] = {}
    for name, kw in MODEL_SPECS:
        mdl = BayesianMacroModel(**kw).fit(train_rows, target_key=target_key, scale_key=scale_key, bucket_key=bucket_key)
        full_models[name] = mdl
        dists = mdl.predict_dist(val_rows)
        probs, _ = mdl.predict_buckets(val_rows, full_thresh)
        null_locs = val_scored["null_emp"]["locs"] if "null_emp" in val_scored else [d[1] for d in dists]
        sc = _score_move_predictions(val_rows, probs, dists, y_val, yb_val, y_bench_null=null_locs)
        sc["log_bf_vs_null"] = mdl.log_bayes_factor_vs_null()
        sc["selected_taus"] = mdl.selected_taus
        val_scored[name] = sc

    # Data scale ablation: fit identical bayes_hier_gls & bayes_hier_regime on 2024-2025 ONLY vs 2015-2025 -> eval on 2026 val
    recent_tr = [r for r in train_rows if r["session"] >= "2024-01-01"]
    scale_ablation: dict[str, dict] = {}
    if len(recent_tr) >= 20:
        recent_thresh = fit_move_thresholds([float(r[target_key]) for r in recent_tr])
        yb_recent_val = [move_bucket(float(r[target_key]), recent_thresh) for r in val_rows]
        recent_null = BayesianMacroModel(mode="null").fit(recent_tr, target_key=target_key, scale_key=scale_key)
        recent_null_locs = [d[1] for d in recent_null.predict_dist(val_rows)]
        for mname, kw in MODEL_SPECS:
            if mname not in ("bayes_hier_gls", "bayes_hier_regime", "family_pooled"):
                continue
            mdl_rec = BayesianMacroModel(**kw).fit(recent_tr, target_key=target_key, scale_key=scale_key, bucket_key=bucket_key)
            dists_r = mdl_rec.predict_dist(val_rows)
            probs_r, _ = mdl_rec.predict_buckets(val_rows, recent_thresh)
            sc_r = _score_move_predictions(val_rows, probs_r, dists_r, y_val, yb_recent_val, y_bench_null=recent_null_locs)
            scale_ablation[f"2024_2025_only:{mname}"] = {
                "train_n": len(recent_tr),
                "log_bf_vs_null": round(mdl_rec.log_bayes_factor_vs_null(), 3),
                "spearman": round(sc_r["spearman"], 4),
                "r2_ct": round(sc_r["r2_ct"], 4),
                "rps": round(sc_r["rps"], 4),
                "nll": round(sc_r["nll"], 4),
                "dir_nf": round(sc_r["dir_nf"], 4),
            }
            sc_f = val_scored[mname]
            scale_ablation[f"2015_2025_full:{mname}"] = {
                "train_n": len(train_rows),
                "log_bf_vs_null": round(sc_f["log_bf_vs_null"], 3),
                "spearman": round(sc_f["spearman"], 4),
                "r2_ct": round(sc_f["r2_ct"], 4),
                "rps": round(sc_f["rps"], 4),
                "nll": round(sc_f["nll"], 4),
                "dir_nf": round(sc_f["dir_nf"], 4),
            }

    def _compact_scored(sc: dict) -> dict:
        return {
            k: v
            for k, v in sc.items()
            if k not in ("row_nll", "row_rps", "row_se", "row_logpdf", "locs", "probs")
        }

    return {
        "wf_n": len(wf_rows),
        "val_n": len(val_rows),
        "wf_models": {k: _compact_scored(v) for k, v in wf_scored.items()},
        "wf_tests_vs_null": wf_tests,
        "wf_subgroups": subgroups,
        "wf_by_year_hier_gls": by_year_summary,
        "yao_stacking_wf_oof": yao_oof,
        "val_models": {k: _compact_scored(v) for k, v in val_scored.items()},
        "full_train_posteriors": {
            "family_pooled": full_models["family_pooled"].posterior_summary(),
            "bayes_hier_gls_top20": full_models["bayes_hier_gls"].posterior_summary()[:20],
            "bayes_hier_regime_top25": full_models["bayes_hier_regime"].posterior_summary()[:25],
        },
        "scale_ablation_on_2026_val": scale_ablation,
        "_val_cache": {k: v for k, v in val_scored.items()},
    }


def _run_vol_study(train_rows: list[dict], val_rows: list[dict]) -> dict:
    # 1) Walk-forward daily Garman-Klass RV
    wf_by_mode: dict[str, dict[str, list]] = defaultdict(lambda: {"nll": [], "rps": [], "ls": [], "y": [], "p": [], "pb": [], "tb": []})
    for yr in WF_YEARS:
        cutoff = f"{yr}-01-01"
        end_excl = f"{yr + 1}-01-01"
        fold_tr = [r for r in train_rows if r["session"] < cutoff]
        fold_ev = [r for r in train_rows if cutoff <= r["session"] < end_excl]
        if len(fold_tr) < 30 or not fold_ev:
            continue
        vt = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in fold_tr])
        for mode in ("null", "har_only", "har_vix", "har_vix_event"):
            mdl = BayesianHarVixVolModel(mode=mode, horizon="day").fit(fold_tr, "spy_day_gk_rv")
            ev_rows = [{**r, "spy_day_vol_bucket": vol_bucket(float(r["spy_day_gk_rv"]), vt)} for r in fold_ev]
            out = mdl.predict(ev_rows, vt, "spy_day_gk_rv", "spy_day_vol_bucket")
            wf_by_mode[mode]["nll"].extend(out["row_nll"])
            wf_by_mode[mode]["rps"].extend(out["row_rps"])
            wf_by_mode[mode]["ls"].extend(out["row_log_scores"])
            wf_by_mode[mode]["y"].extend(math.log(max(float(r["spy_day_gk_rv"]), 1e-8)) for r in fold_ev)
            wf_by_mode[mode]["p"].extend(out["pred_log_rv"])
            wf_by_mode[mode]["pb"].extend(max(pr, key=lambda k: pr[k]) for pr in out["probs"])
            wf_by_mode[mode]["tb"].extend(r["spy_day_vol_bucket"] for r in ev_rows)

    wf_vol: dict[str, dict] = {}
    for mode, d in wf_by_mode.items():
        y_a = np.asarray(d["y"], dtype=np.float64)
        p_a = np.asarray(d["p"], dtype=np.float64)
        r2 = float(1.0 - np.sum((y_a - p_a) ** 2) / max(np.sum((y_a - np.mean(y_a)) ** 2), 1e-12))
        acc = sum(1 for a, b in zip(d["tb"], d["pb"]) if a == b) / len(d["tb"])
        wf_vol[mode] = {
            "n": len(d["tb"]),
            "acc": acc,
            "nll": sum(d["nll"]) / len(d["nll"]),
            "rps": sum(d["rps"]) / len(d["rps"]),
            "log_score": sum(d["ls"]) / len(d["ls"]),
            "r2_log_rv": r2,
        }
    wf_vol["dm_har_vix_vs_har_only_rps"] = diebold_mariano_test(
        wf_by_mode["har_vix"]["rps"], wf_by_mode["har_only"]["rps"]
    )
    wf_vol["dm_har_vix_event_vs_har_vix_rps"] = diebold_mariano_test(
        wf_by_mode["har_vix_event"]["rps"], wf_by_mode["har_vix"]["rps"]
    )

    # 2) Full train -> 2026 val daily GK RV + 2024-2025 -> 2026 val 1-min open-30m RV
    vt_full = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in train_rows])
    val_vol: dict[str, dict] = {}
    for mode in ("null", "har_only", "har_vix", "har_vix_event"):
        mdl = BayesianHarVixVolModel(mode=mode, horizon="day").fit(train_rows, "spy_day_gk_rv")
        out = mdl.predict(val_rows, vt_full, "spy_day_gk_rv", "spy_day_vol_bucket")
        val_vol[mode] = {
            k: v
            for k, v in out.items()
            if k not in ("row_nll", "row_rps", "row_log_scores", "probs", "pred_log_rv")
        }

    tr_1m = [r for r in train_rows if r.get("rv_30_1m") is not None]
    va_1m = [r for r in val_rows if r.get("rv_30_1m") is not None]
    val_vol_1m: dict[str, dict] = {}
    if len(tr_1m) >= 20 and va_1m:
        vt_1m = fit_vol_thresholds([float(r["rv_30_1m"]) for r in tr_1m])
        va_1m_tagged = [{**r, "rv_30_1m_bucket": vol_bucket(float(r["rv_30_1m"]), vt_1m)} for r in va_1m]
        for mode in ("har_only", "har_vix", "har_vix_event"):
            mdl = BayesianHarVixVolModel(mode=mode, horizon="1m").fit(tr_1m, "rv_30_1m")
            out = mdl.predict(va_1m_tagged, vt_1m, "rv_30_1m", "rv_30_1m_bucket")
            val_vol_1m[mode] = {
                k: v
                for k, v in out.items()
                if k not in ("row_nll", "row_rps", "row_log_scores", "probs", "pred_log_rv")
            }

    return {"wf_daily_gk": wf_vol, "val_daily_gk": val_vol, "val_1m_open30": val_vol_1m}


def _exploratory_c1fix_stack(train_rows: list[dict], val_rows: list[dict], spy_study: dict) -> dict | None:
    if not V2_VAL_PATH.exists() or not C1_FIX_SUMMARY.exists() or not C1_FIX_CACHE.exists():
        return None
    s_pf = json.loads(C1_FIX_SUMMARY.read_text())
    tp = s_pf["best_tinker_path"]
    cmap = {
        e["key"]: e
        for e in [json.loads(l) for l in C1_FIX_CACHE.read_text().splitlines() if l.strip()]
    }
    v2_val = _load_jsonl_guarded(V2_VAL_PATH)
    # Match cluster closest by available_at -> (session, et_clock)
    v2_by_ts: dict[str, dict] = {r["available_at"]: r for r in v2_val}
    v2_tr = [json.loads(l) for l in (ROOT / "data" / "labels_v2" / "next_open_train.jsonl").read_text().splitlines() if l.strip()]
    centroids_v2 = fit_bucket_centroids(v2_tr, "gap_bucket", "gap_excess")
    v3_thresh = fit_move_thresholds([float(r["spy_gap_excess"]) for r in train_rows])

    matched_indices: list[tuple[int, dict[str, float]]] = []
    for i, r3 in enumerate(val_rows):
        r2 = v2_by_ts.get(r3["available_at"])
        if r2 is None:
            continue
        ck = hashlib.sha256(f"{tp}\nnext_open\n{r2['messages'][0]['content']}".encode("utf-8")).hexdigest()
        entry = cmap.get(ck)
        if entry and entry.get("lp_gap"):
            matched_indices.append((i, softmax_from_logprobs(entry["lp_gap"], MOVE_BUCKETS)))
    if len(matched_indices) < 10:
        return None

    yb = [val_rows[i]["spy_gap_bucket"] for i, _ in matched_indices]
    yx = [float(val_rows[i]["spy_gap_excess"]) for i, _ in matched_indices]
    p_llm = [p for _, p in matched_indices]
    p_gls = [spy_study["_val_cache"]["bayes_hier_gls"]["probs"][i] for i, _ in matched_indices]

    p_50 = []
    for pa, pb in zip(p_llm, p_gls):
        mix = {b: 0.5 * pa[b] + 0.5 * pb[b] for b in MOVE_BUCKETS}
        s = sum(mix.values())
        p_50.append({b: v / s for b, v in mix.items()})

    # Leave-one-session-out Yao stacking on matched 2026 val (exploratory n<=31)
    sessions = [val_rows[i]["session"] for i, _ in matched_indices]
    lp_mat = np.column_stack(
        [
            [math.log(max(p[yb_i], 1e-12)) for p, yb_i in zip(p_llm, yb)],
            [math.log(max(p[yb_i], 1e-12)) for p, yb_i in zip(p_gls, yb)],
        ]
    )
    p_loso: list[dict[str, float]] = []
    loso_weights: list[float] = []
    for j in range(len(matched_indices)):
        mask = [k for k in range(len(matched_indices)) if sessions[k] != sessions[j]]
        w = yao_stacking_weights(lp_mat[mask])
        loso_weights.append(w[0])
        mix = {b: w[0] * p_llm[j][b] + w[1] * p_gls[j][b] for b in MOVE_BUCKETS}
        s = sum(mix.values())
        p_loso.append({b: v / s for b, v in mix.items()})

    def _mscore(plist: list[dict[str, float]]) -> dict:
        ev = [expected_from_probs(p, centroids_v2) for p in plist]
        calls = [_prob_to_call_bucket(p) for p in plist]
        return {
            "n": len(plist),
            "spearman": round(spearman_rank_corr(ev, yx), 4),
            "nll": round(multiclass_log_loss(yb, plist, MOVE_BUCKETS), 4),
            "rps": round(ranked_probability_score(yb, plist, MOVE_BUCKETS), 4),
            "dir_nf": round(direction_accuracy_non_flat(yb, calls)["accuracy"], 4),
            "mF1": round(macro_f1(yb, calls, MOVE_BUCKETS), 4),
        }

    return {
        "note": "Exploratory check on overlapping 2026 val clusters (n small; not for model selection)",
        "matched_clusters": len(matched_indices),
        "unique_sessions": len(set(sessions)),
        "c1_fix_matched": _mscore(p_llm),
        "bayes_hier_gls_matched": _mscore(p_gls),
        "blend_50_50_matched": _mscore(p_50),
        "yao_loso_matched": _mscore(p_loso),
        "mean_loso_llm_weight": round(sum(loso_weights) / len(loso_weights), 4),
        "v3_thresholds_used_for_eval": v3_thresh,
    }


def _count_overnight_general_news(train_rows: list[dict]) -> dict:
    """Count overnight general news articles [16:00 ET prior_session, 08:29 ET session] via timestamp column only."""
    if not GENERAL_NEWS_PARQUET_DIR.exists():
        return {"available": False}
    timestamps_by_yr: dict[int, np.ndarray] = {}
    for yr in range(2020, 2026):
        files = sorted((GENERAL_NEWS_PARQUET_DIR / f"year={yr}").glob("*.parquet"))
        if not files:
            continue
        chunks = [pq.read_table(f, columns=["published_at_utc"]).column("published_at_utc").to_numpy() for f in files]
        timestamps_by_yr[yr] = np.sort(np.concatenate(chunks).astype(np.int64))

    per_year: dict[str, dict] = {}
    for yr in range(2020, 2026):
        rows_yr = [r for r in train_rows if r["session"].startswith(f"{yr}-")]
        arr = timestamps_by_yr.get(yr)
        arr_prev = timestamps_by_yr.get(yr - 1)
        if arr is None or not rows_yr:
            continue
        merged_ts = arr if arr_prev is None else np.concatenate([arr_prev, arr])
        counts: list[int] = []
        for r in rows_yr:
            d_prev = date.fromisoformat(r["prior_session"])
            d_cur = date.fromisoformat(r["session"])
            t0 = int(datetime.combine(d_prev, time(16, 0), tzinfo=ET).astimezone(timezone.utc).timestamp())
            t1 = int(datetime.combine(d_cur, time(8, 29, 59), tzinfo=ET).astimezone(timezone.utc).timestamp())
            lo = int(np.searchsorted(merged_ts, t0, side="left"))
            hi = int(np.searchsorted(merged_ts, t1, side="right"))
            counts.append(max(0, hi - lo))
        counts.sort()
        per_year[str(yr)] = {
            "macro_clusters": len(rows_yr),
            "median_overnight_articles": counts[len(counts) // 2],
            "mean_overnight_articles": round(sum(counts) / len(counts), 1),
            "zero_article_clusters": sum(1 for c in counts if c == 0),
        }
    return {"available": True, "by_year": per_year}


def run_study() -> dict:
    train_all = _load_jsonl_guarded(V3_DIR / "train.jsonl")
    val_all = _load_jsonl_guarded(V3_DIR / "val.jsonl")
    train_rows = [r for r in train_all if not r.get("burn_in")]
    val_rows = [r for r in val_all if r.get("has_surprise")]

    tlt_gap = _run_target_walkforward(train_rows, val_rows, "tlt_gap_excess", "tlt_gap_bucket", "tlt_rv_20d")
    tlt_gap_z = _run_target_walkforward(train_rows, val_rows, "tlt_gap_z", "tlt_gap_bucket", None)
    spy_gap = _run_target_walkforward(train_rows, val_rows, "spy_gap_excess", "spy_gap_bucket", "vix_daily_sigma")
    spy_gap_z = _run_target_walkforward(train_rows, val_rows, "spy_gap_z", "spy_gap_z_bucket", None)
    spy_o2c = _run_target_walkforward(train_rows, val_rows, "spy_o2c_excess", "spy_o2c_bucket", "vix_daily_sigma")
    vol_study = _run_vol_study(train_rows, val_rows)
    exploratory_c1 = _exploratory_c1fix_stack(train_rows, val_rows, spy_gap)
    news_cov = _count_overnight_general_news(train_rows)

    def _strip_cache(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "_val_cache"}

    report = {
        "train_non_burnin": len(train_rows),
        "val_count": len(val_rows),
        "mde_power_table": mde_power_table(),
        "tlt_gap": _strip_cache(tlt_gap),
        "tlt_gap_z": _strip_cache(tlt_gap_z),
        "spy_gap": _strip_cache(spy_gap),
        "spy_gap_z": _strip_cache(spy_gap_z),
        "spy_o2c": _strip_cache(spy_o2c),
        "vol_study": vol_study,
        "exploratory_c1fix_stack_val": exploratory_c1,
        "overnight_general_news_coverage": news_cov,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _fmt_opt(val: float | None, fmt: str, scale: float = 1.0, suffix: str = "") -> str:
    if val is None:
        return "   n/a"
    return f"{format(val * scale, fmt)}{suffix}"


def _print_report(rep: dict) -> None:
    print(f"\nMACRO_V3 STUDY: train(non-burnin)={rep['train_non_burnin']}, val={rep['val_count']} (test sealed)")

    for label, sec in (
        ("TLT_GAP_EXCESS", rep["tlt_gap"]),
        ("SPY_GAP_EXCESS", rep["spy_gap"]),
        ("SPY_GAP_Z (VIX-scaled)", rep["spy_gap_z"]),
        ("SPY_O2C_EXCESS", rep["spy_o2c"]),
    ):
        print(f"\n=== {label} | WF OOS 2017-2025 (n={sec['wf_n']}) ===")
        print(f"{'model':<23} {'spear':>6} {'R2_CT':>7} {'RPS':>6} {'NLL':>6} {'dir_nf':>7} {'acc_cal':>7} {'mF1':>6} {'CW_p':>7} {'DM_rps_p':>8} {'logBF':>7}")
        for mname, sc in sec["wf_models"].items():
            tst = sec["wf_tests_vs_null"].get(mname, {})
            cw_p = f"{tst['clark_west']['p_one_sided']:.4f}" if tst else "    n/a"
            dm_p = f"{tst['dm_rps']['p_two_sided']:.4f}" if tst else "     n/a"
            lbf = sec["val_models"][mname]["log_bf_vs_null"]
            acc_c = f"{sc['acc_when_called']*100:6.1f}%" if sc["acc_when_called"] is not None else "    n/a"
            sp_s = f"{sc['spearman']:+6.3f}" if sc["spearman"] is not None else "   n/a"
            print(
                f"{mname:<23} {sp_s} {sc['r2_ct']*100:+6.2f}% {sc['rps']:6.4f} "
                f"{sc['nll']:6.3f} {sc['dir_nf']*100:6.1f}% {acc_c} {sc['macro_f1']:6.3f} {cw_p:>7} {dm_p:>8} {lbf:+7.2f}"
            )

        print(f"--- {label} | Locked 2026 val (n={sec['val_n']}) ---")
        print(f"{'model':<23} {'spear':>6} {'R2_CT':>7} {'RPS':>6} {'NLL':>6} {'dir_nf':>7} {'acc_cal':>7} {'mF1':>6}")
        for mname, sc in sec["val_models"].items():
            acc_c = f"{sc['acc_when_called']*100:6.1f}%" if sc["acc_when_called"] is not None else "    n/a"
            sp_s = f"{sc['spearman']:+6.3f}" if sc["spearman"] is not None else "   n/a"
            print(
                f"{mname:<23} {sp_s} {sc['r2_ct']*100:+6.2f}% {sc['rps']:6.4f} "
                f"{sc['nll']:6.3f} {sc['dir_nf']*100:6.1f}% {acc_c} {sc['macro_f1']:6.3f}"
            )

    print("\n=== SPY_GAP WF Subgroups (2017-2025) ===")
    for sname, sres in rep["spy_gap"]["wf_subgroups"].items():
        print(f"  {sname:28s}: { {k: {mk: mv for mk, mv in v.items() if mk in ('n','spearman','r2_ct','rps','cw_p')} for k, v in sres.items()} }")

    print("\n=== SPY_GAP Posterior Top Coefficients (bayes_hier_regime, full train <=2025-12-30) ===")
    for item in rep["spy_gap"]["full_train_posteriors"]["bayes_hier_regime_top25"][:15]:
        print(
            f"  {item['feature']:38s} mean={item['mean']:+.5f} sd={item['sd']:.5f} "
            f"t={item['t_stat']:+.2f} P(>0)={item['p_gt_0']:.3f}"
        )

    print("\n=== TLT_GAP Posterior (family_pooled, full train <=2025-12-30) ===")
    for item in rep["tlt_gap"]["full_train_posteriors"]["family_pooled"]:
        print(
            f"  {item['feature']:20s} mean={item['mean']:+.5f} sd={item['sd']:.5f} "
            f"t={item['t_stat']:+.2f} P(>0)={item['p_gt_0']:.3f}"
        )

    print("\n=== 2024-2025 ONLY vs 2015-2025 FULL Data-Scale Ablation on 2026 val (SPY_GAP) ===")
    for k, v in rep["spy_gap"]["scale_ablation_on_2026_val"].items():
        print(f"  {k:36s}: {v}")

    print("\n=== VOLATILITY STUDY (Daily GK RV WF 2017-2025 & 2026 val, + 1m open30) ===")
    for k, v in rep["vol_study"]["wf_daily_gk"].items():
        print(f"  wf_daily_gk[{k}]: {v}")
    for k, v in rep["vol_study"]["val_daily_gk"].items():
        print(f"  val_daily_gk[{k}]: acc={v['acc'] if 'acc' in v else v['accuracy']:.3f} rps={v['rps']:.4f} nll={v['nll']:.3f} r2={v['r2_log_rv']:.3f} mono={v['monotone']}")
    for k, v in rep["vol_study"]["val_1m_open30"].items():
        print(f"  val_1m_open30[{k}]: acc={v['accuracy']:.3f} rps={v['rps']:.4f} nll={v['nll']:.3f} r2={v['r2_log_rv']:.3f} mono={v['monotone']}")

    print("\n=== YAO STACKING WF OOF (SPY_GAP) ===")
    print(" ", rep["spy_gap"]["yao_stacking_wf_oof"])
    if rep["exploratory_c1fix_stack_val"]:
        print("\n=== EXPLORATORY C1-fix + Bayes Stack (matched 2026 val) ===")
        print(" ", rep["exploratory_c1fix_stack_val"])

    print("\n=== MDE POWER TABLE (alpha=0.05 two-sided, power=0.80) ===")
    for row in rep["mde_power_table"]:
        print(f"  N={row['n']:4d}: rho_MDE={row['spearman_mde']:.3f}, acc_MDE={row['direction_acc_mde']*100:.1f}%")

    print("\n=== OVERNIGHT GENERAL NEWS COVERAGE (2020-2025) ===")
    print(" ", rep["overnight_general_news_coverage"])
    print(f"\nSaved full JSON -> {OUT_PATH}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()
    data = json.loads(OUT_PATH.read_text()) if args.print_only else run_study()
    _print_report(data)
