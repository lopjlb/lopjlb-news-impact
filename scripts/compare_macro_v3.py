"""Compare Bayesian econometric baselines and macro_v3 LLM runs on blind dev_2024_2025 (n=142)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from news_impact.baselines import (  # noqa: E402
    MOVE_BUCKETS,
    VOL_BUCKETS,
    direction_accuracy_non_flat,
    macro_f1,
    spearman_rank_corr,
)
from news_impact.bayes_macro import (  # noqa: E402
    BayesianHarVixVolModel,
    BayesianMacroModel,
    campbell_thompson_r2,
    clark_west_test,
    diebold_mariano_test,
    paired_session_bootstrap,
    yao_stacking_weights,
)
from news_impact.stats_eval import (  # noqa: E402
    expected_from_probs,
    multiclass_brier,
    multiclass_log_loss,
    ranked_probability_score,
    softmax_from_logprobs,
)
from news_impact.train_macro_v3 import (  # noqa: E402
    ZERO_SHOT_SUFFIX,
    _prob_to_call_bucket,
    _train_priors,
    load_macro_v3_split,
)

RUNS_DIR = ROOT / "data" / "evals" / "macro_v3_runs"
CACHE_DIR = ROOT / "data" / "evals" / "macro_v3_cache"
OUT_PATH = ROOT / "data" / "evals" / "macro_v3_dev_ablation.json"


def _row_metrics(
    rows: list[dict],
    probs_list: list[dict[str, float]],
    calls: list[str],
    locs: list[float],
    target_key: str,
    bucket_key: str,
    bench_locs: list[float] | None = None,
) -> dict:
    yb = [r[bucket_key] for r in rows]
    yx = [float(r[target_key]) for r in rows]
    da = direction_accuracy_non_flat(yb, calls)
    row_nll = [-math.log(max(p[b], 1e-12)) for p, b in zip(probs_list, yb)]
    row_rps = [float(ranked_probability_score([b], [p], MOVE_BUCKETS)) for p, b in zip(probs_list, yb)]
    return {
        "n": len(rows),
        "spearman": spearman_rank_corr(locs, yx),
        "r2_ct": campbell_thompson_r2(yx, locs, bench_locs) if bench_locs is not None else 0.0,
        "dir_nf": da["accuracy"],
        "n_called": da["n_pred_non_flat"],
        "n_non_flat": da["n_non_flat"],
        "acc_when_called": da["accuracy_when_called"],
        "macro_f1": macro_f1(yb, calls, MOVE_BUCKETS),
        "nll": multiclass_log_loss(yb, probs_list, MOVE_BUCKETS),
        "brier": multiclass_brier(yb, probs_list, MOVE_BUCKETS),
        "rps": ranked_probability_score(yb, probs_list, MOVE_BUCKETS),
        "mean_probs": {b: round(sum(p[b] for p in probs_list) / len(probs_list), 4) for b in MOVE_BUCKETS},
        "row_nll": row_nll,
        "row_rps": row_rps,
        "locs": locs,
        "probs": probs_list,
    }


def _subgroup_stats(rows: list[dict], sc: dict, target_key: str, bucket_key: str) -> dict:
    masks = {
        "inflation": [r["primary_family"] == "inflation" for r in rows],
        "labor": [r["primary_family"] == "labor" for r in rows],
        "growth_activity": [r["primary_family"] == "growth_activity" for r in rows],
        "prior_CPI>=3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) >= 3.0 for r in rows],
        "corr_60d>0": [(r["features"].get("spy_tlt_corr_60d") or 0.0) > 0.0 for r in rows],
    }
    yb = [r[bucket_key] for r in rows]
    yx = [float(r[target_key]) for r in rows]
    out: dict[str, dict] = {}
    for nm, mask in masks.items():
        idxs = [i for i, k in enumerate(mask) if k]
        if len(idxs) < 5:
            continue
        sp = spearman_rank_corr([sc["locs"][i] for i in idxs], [yx[i] for i in idxs])
        rps = ranked_probability_score([yb[i] for i in idxs], [sc["probs"][i] for i in idxs], MOVE_BUCKETS)
        out[nm] = {"n": len(idxs), "spearman": round(sp, 4) if sp is not None else None, "rps": round(rps, 4)}
    return out


def _fit_econ_dev(bundles_v3: dict) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    train_2022 = bundles_v3["train_rows"]
    es_2023 = bundles_v3["es_rows"]
    dev_rows = bundles_v3["eval_sets"]["dev_2024_2025"]
    thresh = bundles_v3["thresholds"]
    past_all = train_2022 + es_2023  # strictly < 2024-01-01

    def _expand_predict(target_key: str, scale_key: str | None, th: dict[str, float], kw: dict) -> tuple[list[dict[str, float]], list[float], list[str]]:
        probs_all: list[dict[str, float]] = []
        locs_all: list[float] = []
        calls_all: list[str] = []
        by_yr = {"2024": [r for r in dev_rows if r["session"].startswith("2024-")], "2025": [r for r in dev_rows if r["session"].startswith("2025-")]}
        idx_map: dict[int, tuple[dict[str, float], float, str]] = {}
        row_to_i = {id(r): i for i, r in enumerate(dev_rows)}
        for yr, sub in by_yr.items():
            tr_cut = [r for r in (past_all + dev_rows) if r["session"] < f"{yr}-01-01"]
            mdl = BayesianMacroModel(**kw).fit(tr_cut, target_key=target_key, scale_key=scale_key)
            dists = mdl.predict_dist(sub)
            pr_l, loc_l = mdl.predict_buckets(sub, th)
            for r, pr, loc in zip(sub, pr_l, loc_l):
                idx_map[row_to_i[id(r)]] = (pr, loc, _prob_to_call_bucket(pr))
        for i in range(len(dev_rows)):
            pr, loc, cl = idx_map[i]
            probs_all.append(pr)
            locs_all.append(loc)
            calls_all.append(cl)
        return probs_all, locs_all, calls_all

    spy_res: dict[str, dict] = {}
    tlt_res: dict[str, dict] = {}

    # Null expanding benchmark first
    p_n_spy, l_n_spy, c_n_spy = _expand_predict("spy_gap_excess", None, thresh["spy_gap"], {"mode": "null"})
    spy_res["null_emp"] = _row_metrics(dev_rows, p_n_spy, c_n_spy, l_n_spy, "spy_gap_excess", "spy_gap_bucket")
    p_n_tlt, l_n_tlt, c_n_tlt = _expand_predict("tlt_gap_excess", None, thresh["tlt_gap"], {"mode": "null"})
    tlt_res["null_emp"] = _row_metrics(dev_rows, p_n_tlt, c_n_tlt, l_n_tlt, "tlt_gap_excess", "tlt_gap_bucket")

    # Static 2015-2022 GLS fit (same train rows as LLM)
    m_22_spy = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(train_2022, "spy_gap_excess", "vix_daily_sigma")
    p_22_s, l_22_s = m_22_spy.predict_buckets(dev_rows, thresh["spy_gap"])
    spy_res["bayes_hier_gls_2022"] = _row_metrics(
        dev_rows, p_22_s, [_prob_to_call_bucket(p) for p in p_22_s], l_22_s, "spy_gap_excess", "spy_gap_bucket", l_n_spy
    )
    m_22_tlt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(train_2022, "tlt_gap_excess", "tlt_rv_20d")
    p_22_t, l_22_t = m_22_tlt.predict_buckets(dev_rows, thresh["tlt_gap"])
    tlt_res["bayes_hier_gls_2022"] = _row_metrics(
        dev_rows, p_22_t, [_prob_to_call_bucket(p) for p in p_22_t], l_22_t, "tlt_gap_excess", "tlt_gap_bucket", l_n_tlt
    )

    for label, kw in (
        ("bayes_hier_gls_exp", {"mode": "hier", "heteroskedastic": True}),
        ("bayes_hier_regime_exp", {"mode": "hier_regime", "heteroskedastic": True}),
    ):
        ps, ls, cs = _expand_predict("spy_gap_excess", "vix_daily_sigma", thresh["spy_gap"], kw)
        spy_res[label] = _row_metrics(dev_rows, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", l_n_spy)
        pt, lt, ct = _expand_predict("tlt_gap_excess", "tlt_rv_20d", thresh["tlt_gap"], kw)
        tlt_res[label] = _row_metrics(dev_rows, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", l_n_tlt)

    # Expanding vol benchmark
    vol_probs: list[dict[str, float]] = [{} for _ in dev_rows]
    vol_calls: list[str] = ["" for _ in dev_rows]
    row_to_i = {id(r): i for i, r in enumerate(dev_rows)}
    for yr in ("2024", "2025"):
        sub = [r for r in dev_rows if r["session"].startswith(f"{yr}-")]
        tr_cut = [r for r in (past_all + dev_rows) if r["session"] < f"{yr}-01-01"]
        v_mod = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(tr_cut, "spy_day_gk_rv")
        out = v_mod.predict(sub, thresh["day_vol"], "spy_day_gk_rv", "spy_day_vol_bucket")
        for r, vp in zip(sub, out["probs"]):
            i = row_to_i[id(r)]
            vol_probs[i] = vp
            vol_calls[i] = max(VOL_BUCKETS, key=lambda k: vp[k])

    yv = [r["spy_day_vol_bucket"] for r in dev_rows]
    yrv = [float(r["spy_day_gk_rv"]) for r in dev_rows]
    mean_rv = {
        vb: (sum(yrv[i] for i, c in enumerate(vol_calls) if c == vb) / max(1, sum(1 for c in vol_calls if c == vb)))
        if any(c == vb for c in vol_calls)
        else None
        for vb in VOL_BUCKETS
    }
    vol_res = {
        "har_vix_exp": {
            "accuracy": sum(1 for a, b in zip(yv, vol_calls) if a == b) / len(yv),
            "macro_f1": macro_f1(yv, vol_calls, VOL_BUCKETS),
            "nll": multiclass_log_loss(yv, vol_probs, VOL_BUCKETS),
            "rps": ranked_probability_score(yv, vol_probs, VOL_BUCKETS),
            "monotone": None if any(v is None for v in mean_rv.values()) else bool(mean_rv["low"] < mean_rv["mid"] < mean_rv["high"]),
        }
    }
    return spy_res, tlt_res, vol_res


def _load_run_entries(summary: dict, bundles: dict[str, dict]) -> list[dict]:
    pm = summary.get("prompt_mode", "v3")
    bundle = bundles[pm]
    dev_rows = bundle["eval_sets"]["dev_2024_2025"]
    is_zs = summary["mode"] == "zero_shot"
    model_or_path = summary["model_id"] if is_zs else summary["best_tinker_path"]
    cache_path = CACHE_DIR / f"{summary['run_name']}_dev_2024_2025.jsonl"
    cached = {}
    for line in cache_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            if "key" in obj:
                cached[obj["key"]] = obj
    out: list[dict] = []
    for r in dev_rows:
        prompt = r["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if is_zs else "")
        key = hashlib.sha256(f"{model_or_path}\ndev_2024_2025\n{prompt}".encode("utf-8")).hexdigest()
        out.append(cached[key])
    return out


def main() -> None:
    bundles = {
        "v3": load_macro_v3_split("dev_2024_2025", "v3"),
        "v3_bayes": load_macro_v3_split("dev_2024_2025", "v3_bayes"),
    }
    dev_rows = bundles["v3"]["eval_sets"]["dev_2024_2025"]
    train_2022 = bundles["v3"]["train_rows"]
    centroids = bundles["v3"]["centroids"]
    p_tr_spy, p_sym_spy = _train_priors(train_2022, "spy_gap_bucket")
    p_tr_tlt, p_sym_tlt = _train_priors(train_2022, "tlt_gap_bucket")

    spy_res, tlt_res, vol_res = _fit_econ_dev(bundles["v3"])
    null_locs_spy = spy_res["null_emp"]["locs"]
    null_locs_tlt = tlt_res["null_emp"]["locs"]

    llm_summaries: list[dict] = []
    if RUNS_DIR.exists():
        for sp in sorted(RUNS_DIR.glob("*/summary.json")):
            s = json.loads(sp.read_text())
            if (
                s.get("mode") in ("zero_shot", "sft")
                and s.get("prompt_mode", "v3") in bundles
                and "dev_2024_2025" in s.get("evals", {})
            ):
                llm_summaries.append(s)

    total_cost_usd = 0.0
    sft_names: list[str] = []
    for s in llm_summaries:
        rname = s["run_name"]
        total_cost_usd += float(s.get("estimated_cost_usd_uncached", 0.0))
        is_zs = s["mode"] == "zero_shot"
        entries = _load_run_entries(s, bundles)

        # Raw row
        probs_s, calls_s, locs_s = [], [], []
        probs_t, calls_t, locs_t = [], [], []
        v_probs, v_calls = [], []
        for e in entries:
            gb, tb, vb = e["greedy"]["gap"], e["greedy"]["tlt_gap"], e["greedy"]["day_vol"]
            calls_s.append(gb)
            calls_t.append(tb)
            if is_zs or not e.get("lp_spy_gap"):
                ps = {b: (1.0 if b == gb else 0.0) for b in MOVE_BUCKETS}
                pt = {b: (1.0 if b == tb else 0.0) for b in MOVE_BUCKETS}
                pv = {k: (1.0 if k == vb else 0.0) for k in VOL_BUCKETS}
                v_calls.append(vb)
            else:
                ps = softmax_from_logprobs(e["lp_spy_gap"], MOVE_BUCKETS)
                pt = softmax_from_logprobs(e["lp_tlt_gap"], MOVE_BUCKETS)
                pv = softmax_from_logprobs(e["lp_day_vol"], VOL_BUCKETS)
                v_calls.append(max(VOL_BUCKETS, key=lambda k: pv[k]))
            probs_s.append(ps)
            locs_s.append(expected_from_probs(ps, centroids["spy_gap"]))
            probs_t.append(pt)
            locs_t.append(expected_from_probs(pt, centroids["tlt_gap"]))
            v_probs.append(pv)

        spy_res[rname] = _row_metrics(dev_rows, probs_s, calls_s, locs_s, "spy_gap_excess", "spy_gap_bucket", null_locs_spy)
        tlt_res[rname] = _row_metrics(dev_rows, probs_t, calls_t, locs_t, "tlt_gap_excess", "tlt_gap_bucket", null_locs_tlt)

        yv = [r["spy_day_vol_bucket"] for r in dev_rows]
        yrv = [float(r["spy_day_gk_rv"]) for r in dev_rows]
        mrv = {
            vb: (sum(yrv[i] for i, c in enumerate(v_calls) if c == vb) / max(1, sum(1 for c in v_calls if c == vb)))
            if any(c == vb for c in v_calls)
            else None
            for vb in VOL_BUCKETS
        }
        vol_res[rname] = {
            "accuracy": sum(1 for a, b in zip(yv, v_calls) if a == b) / len(yv),
            "macro_f1": macro_f1(yv, v_calls, VOL_BUCKETS),
            "nll": multiclass_log_loss(yv, v_probs, VOL_BUCKETS),
            "rps": ranked_probability_score(yv, v_probs, VOL_BUCKETS),
            "monotone": None if any(v is None for v in mrv.values()) else bool(mrv["low"] < mrv["mid"] < mrv["high"]),
        }

        if not is_zs:
            sft_names.append(rname)
            # Symmetric drift-neutral train-only Bayes-factor adjustment
            ps_sym, cs_sym, ls_sym = [], [], []
            pt_sym, ct_sym, lt_sym = [], [], []
            for e in entries:
                lps = {b: e["lp_spy_gap"][b] - math.log(p_tr_spy[b]) + math.log(p_sym_spy[b]) for b in MOVE_BUCKETS}
                ps2 = softmax_from_logprobs(lps, MOVE_BUCKETS)
                ps_sym.append(ps2)
                cs_sym.append(_prob_to_call_bucket(ps2))
                ls_sym.append(expected_from_probs(ps2, centroids["spy_gap"]))

                lpt = {b: e["lp_tlt_gap"][b] - math.log(p_tr_tlt[b]) + math.log(p_sym_tlt[b]) for b in MOVE_BUCKETS}
                pt2 = softmax_from_logprobs(lpt, MOVE_BUCKETS)
                pt_sym.append(pt2)
                ct_sym.append(_prob_to_call_bucket(pt2))
                lt_sym.append(expected_from_probs(pt2, centroids["tlt_gap"]))

            spy_res[f"{rname}[sym]"] = _row_metrics(
                dev_rows, ps_sym, cs_sym, ls_sym, "spy_gap_excess", "spy_gap_bucket", null_locs_spy
            )
            tlt_res[f"{rname}[sym]"] = _row_metrics(
                dev_rows, pt_sym, ct_sym, lt_sym, "tlt_gap_excess", "tlt_gap_bucket", null_locs_tlt
            )

    # Best SFT vs Bayes GLS statistical tests & stacking
    sessions = [r["session"] for r in dev_rows]
    paired_tests: dict[str, dict] = {}
    stack_summary: dict = {}
    if sft_names:
        best_sft = min(sft_names, key=lambda n: spy_res[n]["rps"])
        best_sc = spy_res[best_sft]
        for ref_name in ("null_emp", "bayes_hier_gls_2022", "bayes_hier_gls_exp"):
            ref = spy_res[ref_name]
            paired_tests[f"{best_sft}_vs_{ref_name}"] = {
                "clark_west": clark_west_test([float(r["spy_gap_excess"]) for r in dev_rows], best_sc["locs"], ref["locs"]),
                "dm_rps": diebold_mariano_test(best_sc["row_rps"], ref["row_rps"]),
                "dm_nll": diebold_mariano_test(best_sc["row_nll"], ref["row_nll"]),
                "boot_rps": paired_session_bootstrap(sessions, best_sc["row_rps"], ref["row_rps"]),
            }

        for ref_name in ("bayes_hier_gls_2022", "bayes_hier_gls_exp"):
            ref = spy_res[ref_name]
            p_50, c_50, l_50 = [], [], []
            for pa, pb in zip(best_sc["probs"], ref["probs"]):
                mix = {b: 0.5 * pa[b] + 0.5 * pb[b] for b in MOVE_BUCKETS}
                s = sum(mix.values())
                mix = {b: v / s for b, v in mix.items()}
                p_50.append(mix)
                c_50.append(_prob_to_call_bucket(mix))
                l_50.append(expected_from_probs(mix, centroids["spy_gap"]))
            spy_res[f"blend50({best_sft},{ref_name[:8]})"] = _row_metrics(
                dev_rows, p_50, c_50, l_50, "spy_gap_excess", "spy_gap_bucket", null_locs_spy
            )

            # LOSO Yao stacking
            yb = [r["spy_gap_bucket"] for r in dev_rows]
            lp_mat = np.column_stack(
                [
                    [math.log(max(p[b], 1e-12)) for p, b in zip(best_sc["probs"], yb)],
                    [math.log(max(p[b], 1e-12)) for p, b in zip(ref["probs"], yb)],
                ]
            )
            p_loso, c_loso, l_loso, w_llm = [], [], [], []
            for j in range(len(dev_rows)):
                idx_tr = [k for k in range(len(dev_rows)) if k != j]
                w = yao_stacking_weights(lp_mat[idx_tr])
                w_llm.append(w[0])
                mix = {b: w[0] * best_sc["probs"][j][b] + w[1] * ref["probs"][j][b] for b in MOVE_BUCKETS}
                s = sum(mix.values())
                mix = {b: v / s for b, v in mix.items()}
                p_loso.append(mix)
                c_loso.append(_prob_to_call_bucket(mix))
                l_loso.append(expected_from_probs(mix, centroids["spy_gap"]))
            loso_name = f"yao_loso({best_sft},{ref_name[:8]})"
            spy_res[loso_name] = _row_metrics(
                dev_rows, p_loso, c_loso, l_loso, "spy_gap_excess", "spy_gap_bucket", null_locs_spy
            )
            stack_summary[ref_name] = {
                "best_sft": best_sft,
                "mean_loso_llm_weight": round(sum(w_llm) / len(w_llm), 4),
                "boot_loso_vs_ref_rps": paired_session_bootstrap(
                    sessions, spy_res[loso_name]["row_rps"], ref["row_rps"]
                ),
            }

    subgroups_spy = {
        k: _subgroup_stats(dev_rows, sc, "spy_gap_excess", "spy_gap_bucket")
        for k, sc in spy_res.items()
        if not k.startswith("null")
    }

    def _strip(d: dict) -> dict:
        return {k: {mk: mv for mk, mv in v.items() if mk not in ("row_nll", "row_rps", "locs", "probs")} for k, v in d.items()}

    report = {
        "eval_split": "dev_2024_2025",
        "eval_n": len(dev_rows),
        "total_estimated_cost_usd_uncached": round(total_cost_usd, 4),
        "spy_gap": _strip(spy_res),
        "tlt_gap": _strip(tlt_res),
        "day_vol": vol_res,
        "subgroups_spy_gap": subgroups_spy,
        "paired_tests": paired_tests,
        "stacking": stack_summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== BLIND DEV_2024_2025 COMPARISON (n={len(dev_rows)} sessions, test sealed) | Est spend=${total_cost_usd:.4f} ===")
    for title, tbl in (("SPY_GAP", report["spy_gap"]), ("TLT_GAP", report["tlt_gap"])):
        print(f"\n--- {title} ---")
        print(f"{'model':<34} {'spear':>6} {'R2_CT':>7} {'RPS':>6} {'NLL':>6} {'Brier':>6} {'dir_nf':>7} {'acc_cal':>7} {'mF1':>6}")
        for mname, sc in tbl.items():
            sp_s = f"{sc['spearman']:+6.3f}" if sc["spearman"] is not None else "   n/a"
            ac_s = f"{sc['acc_when_called']*100:6.1f}%" if sc["acc_when_called"] is not None else "    n/a"
            print(
                f"{mname:<34} {sp_s} {sc['r2_ct']*100:+6.2f}% {sc['rps']:6.4f} {sc['nll']:6.3f} "
                f"{sc['brier']:6.3f} {sc['dir_nf']*100:6.1f}% {ac_s} {sc['macro_f1']:6.3f}"
            )

    print("\n--- DAY_VOL ---")
    print(f"{'model':<34} {'acc':>6} {'mF1':>6} {'NLL':>6} {'RPS':>6} {'mono':>6}")
    for mname, sc in vol_res.items():
        mn = "  yes" if sc["monotone"] is True else ("   no" if sc["monotone"] is False else "  n/a")
        print(f"{mname:<34} {sc['accuracy']*100:5.1f}% {sc['macro_f1']:6.3f} {sc['nll']:6.3f} {sc['rps']:6.4f} {mn}")

    if paired_tests:
        print("\n--- PAIRED TESTS ---")
        for k, v in paired_tests.items():
            print(f"  {k}: CW_p={v['clark_west']['p_one_sided']:.4f}, DM_rps_p={v['dm_rps']['p_two_sided']:.4f}, DM_nll_p={v['dm_nll']['p_two_sided']:.4f}, P(SFT<ref RPS)={v['boot_rps']['prob_a_better']:.3f}")
    if stack_summary:
        print("\n--- LOSO YAO STACKING ---")
        for k, v in stack_summary.items():
            print(f"  vs {k}: {v}")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
