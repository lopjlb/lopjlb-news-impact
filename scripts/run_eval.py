"""Offline walk-forward evaluation and pre-saved sealed-test summarizer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from news_impact.bayes import BayesianHarVixVolModel, BayesianMacroModel
from news_impact.dataset import EVALS_DIR, MOVE_BUCKETS, V3_DIR, fit_move_thresholds, fit_vol_thresholds, load_jsonl, move_bucket, vol_bucket
from news_impact.metrics import campbell_thompson_r2, clark_west_test, diebold_mariano_test, direction_accuracy_non_flat, mde_power_table, multiclass_log_loss, ranked_probability_score, spearman_rank_corr

MODEL_SPECS = (
    ("null_emp", dict(mode="null", heteroskedastic=False)),
    ("family_pooled", dict(mode="family_pooled", heteroskedastic=False)),
    ("bayes_hier_gls", dict(mode="hier", heteroskedastic=True)),
    ("bayes_hier_regime", dict(mode="hier_regime", heteroskedastic=True)),
)
WF_YEARS = range(2017, 2026)


def _prob_to_call_bucket(probs: dict[str, float]) -> str:
    d3 = max([("up", probs["up"] + probs["up_big"]), ("down", probs["down"] + probs["down_big"]), ("flat", probs["flat"])], key=lambda x: x[1])[0]
    return "flat" if d3 == "flat" else (d3 if probs[d3] >= probs[f"{d3}_big"] else f"{d3}_big")


def _score_move(probs_list: list[dict[str, float]], dists: list[tuple[float, float, float]], y_vals: list[float], y_buckets: list[str], null_locs: list[float] | None = None) -> dict:
    locs = [d[1] for d in dists]
    da = direction_accuracy_non_flat(y_buckets, [_prob_to_call_bucket(p) for p in probs_list])
    return {
        "n": len(y_vals),
        "spearman": spearman_rank_corr(locs, y_vals),
        "r2_ct": campbell_thompson_r2(y_vals, locs, null_locs) if null_locs is not None else 0.0,
        "rps": ranked_probability_score(y_buckets, probs_list, MOVE_BUCKETS),
        "nll": multiclass_log_loss(y_buckets, probs_list),
        "dir_nf": da["accuracy"],
        "row_rps": [float(ranked_probability_score([yb], [p], MOVE_BUCKETS)) for p, yb in zip(probs_list, y_buckets)],
        "locs": locs,
    }


def run_walkforward(train_rows: list[dict], target_key: str, scale_key: str | None) -> list[dict]:
    preds = {name: {"probs": [], "dists": [], "y": [], "yb": []} for name, _ in MODEL_SPECS}
    for yr in WF_YEARS:
        cutoff, end_excl = f"{yr}-01-01", f"{yr + 1}-01-01"
        fold_tr = [r for r in train_rows if r["session"] < cutoff]
        fold_ev = [r for r in train_rows if cutoff <= r["session"] < end_excl]
        if len(fold_tr) < 30 or not fold_ev:
            continue
        thresh = fit_move_thresholds([float(r[target_key]) for r in fold_tr])
        fold_yb = [move_bucket(float(r[target_key]), thresh) for r in fold_ev]
        fold_y = [float(r[target_key]) for r in fold_ev]
        for name, kw in MODEL_SPECS:
            mdl = BayesianMacroModel(**kw).fit(fold_tr, target_key=target_key, scale_key=scale_key)
            preds[name]["probs"].extend(mdl.predict_buckets(fold_ev, thresh)[0])
            preds[name]["dists"].extend(mdl.predict_dist(fold_ev))
            preds[name]["y"].extend(fold_y)
            preds[name]["yb"].extend(fold_yb)

    null_locs = [d[1] for d in preds["null_emp"]["dists"]]
    null_sc = _score_move(preds["null_emp"]["probs"], preds["null_emp"]["dists"], preds["null_emp"]["y"], preds["null_emp"]["yb"])
    rows_out = []
    for name, kw in MODEL_SPECS:
        d = preds[name]
        sc = _score_move(d["probs"], d["dists"], d["y"], d["yb"], null_locs=null_locs)
        full_mdl = BayesianMacroModel(**kw).fit(train_rows, target_key=target_key, scale_key=scale_key)
        rows_out.append({
            "model": name, "n": sc["n"], "spearman": sc["spearman"], "r2_ct": sc["r2_ct"],
            "rps": sc["rps"], "nll": sc["nll"], "dir_nf": sc["dir_nf"],
            "cw_p": clark_west_test(d["y"], sc["locs"], null_locs)["p_one_sided"] if name != "null_emp" else None,
            "dm_p": diebold_mariano_test(null_sc["row_rps"], sc["row_rps"])["p_two_sided"] if name != "null_emp" else None,
            "log_bf": full_mdl.log_bayes_factor_vs_null(),
        })
    return rows_out


def run_vol_wf(train_rows: list[dict]) -> list[dict]:
    acc_by_mode: dict[str, dict[str, list]] = defaultdict(lambda: {"rps": [], "nll": [], "y": [], "p": [], "pb": [], "tb": []})
    for yr in WF_YEARS:
        cutoff, end_excl = f"{yr}-01-01", f"{yr + 1}-01-01"
        fold_tr = [r for r in train_rows if r["session"] < cutoff]
        fold_ev = [r for r in train_rows if cutoff <= r["session"] < end_excl]
        if len(fold_tr) < 30 or not fold_ev:
            continue
        vt = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in fold_tr])
        ev_rows = [{**r, "spy_day_vol_bucket": vol_bucket(float(r["spy_day_gk_rv"]), vt)} for r in fold_ev]
        for mode in ("null", "har_only", "har_vix"):
            out = BayesianHarVixVolModel(mode=mode).fit(fold_tr, "spy_day_gk_rv").predict(ev_rows, vt)
            acc_by_mode[mode]["rps"].extend(out["row_rps"])
            acc_by_mode[mode]["nll"].extend(-math.log(max(pr[r["spy_day_vol_bucket"]], 1e-12)) for pr, r in zip(out["probs"], ev_rows))
            acc_by_mode[mode]["y"].extend(math.log(max(float(r["spy_day_gk_rv"]), 1e-8)) for r in ev_rows)
            acc_by_mode[mode]["p"].extend(out["pred_log_rv"])
            acc_by_mode[mode]["pb"].extend(max(pr, key=lambda k: pr[k]) for pr in out["probs"])
            acc_by_mode[mode]["tb"].extend(r["spy_day_vol_bucket"] for r in ev_rows)
    out_rows = []
    for mode in ("null", "har_only", "har_vix"):
        d = acc_by_mode[mode]
        ya, pa = np.asarray(d["y"]), np.asarray(d["p"])
        r2 = float(1.0 - np.sum((ya - pa) ** 2) / max(np.sum((ya - np.mean(ya)) ** 2), 1e-12))
        out_rows.append({"model": mode, "n": len(d["tb"]), "acc": sum(a == b for a, b in zip(d["pb"], d["tb"])) / len(d["tb"]), "rps": sum(d["rps"]) / len(d["rps"]), "nll": sum(d["nll"]) / len(d["nll"]), "r2_log_rv": r2})
    return out_rows


def summarize_sealed(path: Path = EVALS_DIR / "macro_v3_sealed_test.json") -> None:
    rep = json.loads(path.read_text())
    keys = ("small_rl_cispo_probs_bayes_zonly", "small_rl_cispo_probs_bayes", "zs_small_probs_bayes_zonly", "zs_small_probs_bayes_nodate", "bayes_hier_gls_2026_05", "null_emp", "zs_small_probs_nodate", "small_sft_bayes_nodate_lr2e5[Tcal]", "qwen_sft_bayes_nodate_lr4e5[Tcal]")
    spy, tlt, vol = rep["metrics"]["spy_gap"], rep["metrics"]["tlt_gap"], rep["metrics"]["day_vol"]
    mde50 = next(x["spearman_mde"] for x in mde_power_table() if x["n"] == 50)
    print(f"\nSealed Test Summary (n={rep['split_counts']['test_has_surprise_n']}, MDE_r(n=50)={mde50:.3f})")
    print(f"{'model':<36} {'SPY sp':>7} {'SPY RPS':>8} {'TLT sp':>7} {'TLT RPS':>8} {'VOL acc':>8} {'VOL RPS':>8}")
    for k in keys:
        if k not in spy:
            continue
        s, t = spy[k], tlt[k]
        vk = "har_vix_2026_05" if k == "bayes_hier_gls_2026_05" else k
        v = vol.get(vk)
        sp_s = f"{s['spearman']:+7.3f}" if s["spearman"] is not None else "    n/a"
        sp_t = f"{t['spearman']:+7.3f}" if t["spearman"] is not None else "    n/a"
        vol_s = f"{v['accuracy']*100:7.1f}% {v['rps']:8.5f}" if v else "     n/a      n/a"
        print(f"{k:<36} {sp_s} {s['rps']:8.5f} {sp_t} {t['rps']:8.5f} {vol_s}")
    pl = rep["placebo_spy_o2c"]
    print(f"Placebo SPY o2c (n={pl['n']}): spearman={pl['spearman']:+.3f}, CW p={pl['cw_p_one_sided']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run offline walk-forward benchmark or summarize sealed-test report.")
    ap.add_argument("--summarize-sealed", action="store_true", help="Read pre-saved macro_v3_sealed_test.json only.")
    args = ap.parse_args()
    if args.summarize_sealed:
        summarize_sealed()
        return
    train_rows = [r for r in load_jsonl(V3_DIR / "train.jsonl") if not r.get("burn_in")]
    print(f"MACRO_V3 Walk-Forward Benchmark (2017-2025, full train n={len(train_rows)})")
    for label, tgt, scl in (("SPY_GAP_EXCESS", "spy_gap_excess", "vix_daily_sigma"), ("TLT_GAP_EXCESS", "tlt_gap_excess", "tlt_rv_20d"), ("SPY_O2C_EXCESS (placebo)", "spy_o2c_excess", "vix_daily_sigma")):
        rows = run_walkforward(train_rows, tgt, scl)
        print(f"\n=== {label} (OOS n={rows[0]['n']}) ===")
        print(f"{'model':<20} {'spear':>7} {'R2_CT':>8} {'RPS':>7} {'NLL':>6} {'dir_nf':>7} {'CW_p':>7} {'DM_p':>7} {'logBF':>7}")
        for r in rows:
            sp = f"{r['spearman']:+7.3f}" if r["spearman"] is not None else "    n/a"
            cwp = f"{r['cw_p']:7.4f}" if r["cw_p"] is not None else "    n/a"
            dmp = f"{r['dm_p']:7.4f}" if r["dm_p"] is not None else "    n/a"
            print(f"{r['model']:<20} {sp} {r['r2_ct']*100:+7.2f}% {r['rps']:7.4f} {r['nll']:6.3f} {r['dir_nf']*100:6.1f}% {cwp} {dmp} {r['log_bf']:+7.2f}")
    print("\n=== SPY_DAY_GK_RV Volatility (WF 2017-2025) ===")
    print(f"{'model':<12} {'n':>4} {'acc':>7} {'RPS':>7} {'NLL':>6} {'R2_logRV':>9}")
    for r in run_vol_wf(train_rows):
        print(f"{r['model']:<12} {r['n']:4d} {r['acc']*100:6.1f}% {r['rps']:7.4f} {r['nll']:6.3f} {r['r2_log_rv']*100:8.1f}%")


if __name__ == "__main__":
    main()
