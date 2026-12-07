"""Unified benchmark aggregator across econometric baselines, zero-shot audits, and all post-training recipes.

Strictly evaluates non-test splits only (es_2023 n=76, dev_2024_2025 n=142, val_2026 n=31).
Never touches sealed test.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from news_impact.audit_v3 import (  # noqa: E402
    fit_es_temperatures,
    load_extended_macro_v3_split,
)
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
    CACHE_DIR,
    RUNS_DIR,
    ZERO_SHOT_SUFFIX,
    _prob_to_call_bucket,
    _train_priors,
)

OUT_PATH = ROOT / "data" / "evals" / "macro_v3_master_report.json"


def _score_move(
    rows: list[dict],
    probs: list[dict[str, float]],
    calls: list[str],
    locs: list[float],
    target_key: str,
    bucket_key: str,
    bench_locs: list[float] | None = None,
) -> dict[str, Any]:
    yb = [r[bucket_key] for r in rows]
    yx = [float(r[target_key]) for r in rows]
    da = direction_accuracy_non_flat(yb, calls)
    row_nll = [-math.log(max(float(p[b]), 1e-12)) for p, b in zip(probs, yb)]
    row_rps = [float(ranked_probability_score([b], [p], MOVE_BUCKETS)) for p, b in zip(probs, yb)]
    sp = spearman_rank_corr(locs, yx)
    return {
        "n": len(rows),
        "spearman": round(float(sp), 4) if sp is not None else None,
        "r2_ct": round(float(campbell_thompson_r2(yx, locs, bench_locs)), 5) if bench_locs is not None else 0.0,
        "rps": round(float(ranked_probability_score(yb, probs, MOVE_BUCKETS)), 5),
        "nll": round(float(multiclass_log_loss(yb, probs, MOVE_BUCKETS)), 4),
        "brier": round(float(multiclass_brier(yb, probs, MOVE_BUCKETS)), 4),
        "dir_nf": round(float(da["accuracy"]), 4) if da["accuracy"] is not None else None,
        "acc_called": round(float(da["accuracy_when_called"]), 4) if da["accuracy_when_called"] is not None else None,
        "n_called": int(da["n_pred_non_flat"]),
        "macro_f1": round(float(macro_f1(yb, calls, MOVE_BUCKETS)), 4),
        "row_nll": row_nll,
        "row_rps": row_rps,
        "locs": locs,
        "probs": probs,
    }


def _score_vol(rows: list[dict], probs: list[dict[str, float]]) -> dict[str, Any]:
    yv = [r["spy_day_vol_bucket"] for r in rows]
    yrv = [float(r["spy_day_gk_rv"]) for r in rows]
    calls = [max(VOL_BUCKETS, key=lambda k: p[k]) for p in probs]
    row_nll = [-math.log(max(float(p[y]), 1e-12)) for p, y in zip(probs, yv)]
    row_rps = [float(ranked_probability_score([y], [p], VOL_BUCKETS)) for p, y in zip(probs, yv)]
    mrv = {
        vb: (sum(yrv[i] for i, c in enumerate(calls) if c == vb) / sum(1 for c in calls if c == vb))
        if any(c == vb for c in calls)
        else None
        for vb in VOL_BUCKETS
    }
    return {
        "n": len(rows),
        "accuracy": round(sum(1 for a, b in zip(yv, calls) if a == b) / len(yv), 4),
        "macro_f1": round(float(macro_f1(yv, calls, VOL_BUCKETS)), 4),
        "rps": round(float(ranked_probability_score(yv, probs, VOL_BUCKETS)), 5),
        "nll": round(float(multiclass_log_loss(yv, probs, VOL_BUCKETS)), 4),
        "brier": round(float(multiclass_brier(yv, probs, VOL_BUCKETS)), 4),
        "monotone": None if any(v is None for v in mrv.values()) else bool(mrv["low"] < mrv["mid"] < mrv["high"]),
        "row_nll": row_nll,
        "row_rps": row_rps,
        "probs": probs,
    }


def _load_jsonl_cache(path: Path) -> dict[str, dict]:
    mp: dict[str, dict] = {}
    if not path.exists():
        return mp
    for ln in path.read_text().splitlines():
        if ln.strip():
            o = json.loads(ln)
            if "key" in o:
                mp[o["key"]] = o
    return mp


def _match_entries(
    cache_path: Path,
    model_or_path: str,
    split_tag: str,
    rows: list[dict],
    append_zs: bool,
) -> list[dict] | None:
    mp = _load_jsonl_cache(cache_path)
    if not mp:
        return None
    sigs = [
        None,  # legacy train_macro_v3.py key format without mode_sig
        f"zs={int(append_zs)}:lp=1:gr=1:mt=96:ef=0:pf=1",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=96:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=0:mt=96:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=384:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=256:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=128:ef=0:pf=1",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=128:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=1:mt=64:ef=0",
        f"zs={int(append_zs)}:lp=1:gr=0:mt=128:ef=0",
    ]
    for sig in sigs:
        out = []
        ok = True
        for r in rows:
            p = r["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if append_zs else "")
            raw = f"{model_or_path}\n{split_tag}\n{p}" if sig is None else f"{model_or_path}\n{split_tag}\n{sig}\n{p}"
            k = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            if k not in mp:
                ok = False
                break
            out.append(mp[k])
        if ok:
            return out
    return None


def _fit_econ_split(bundle: dict, split_tag: str) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    tr22 = bundle["train_rows"]
    es23 = bundle["es_rows"]
    dev = bundle["eval_sets"]["dev_2024_2025"]
    v26 = bundle["eval_sets"]["val_2026"]
    th = bundle["thresholds"]
    pool = tr22 + es23 + dev + v26
    rows = es23 if split_tag == "es_2023" else (dev if split_tag == "dev_2024_2025" else v26)

    def _exp_pred(tkey: str, skey: str | None, mth: dict, kw: dict):
        years = sorted({r["session"][:4] for r in rows})
        idx_map = {}
        r2i = {id(r): i for i, r in enumerate(rows)}
        for yr in years:
            sub = [r for r in rows if r["session"].startswith(f"{yr}-")]
            past = [r for r in pool if r["session"] < f"{yr}-01-01"]
            mdl = BayesianMacroModel(**kw).fit(past, target_key=tkey, scale_key=skey)
            prs, locs = mdl.predict_buckets(sub, mth)
            for r, p, l in zip(sub, prs, locs):
                idx_map[r2i[id(r)]] = (p, l, _prob_to_call_bucket(p))
        return (
            [idx_map[i][0] for i in range(len(rows))],
            [idx_map[i][1] for i in range(len(rows))],
            [idx_map[i][2] for i in range(len(rows))],
        )

    spy_d, tlt_d, vol_d = {}, {}, {}
    pn_s, ln_s, cn_s = _exp_pred("spy_gap_excess", None, th["spy_gap"], {"mode": "null"})
    spy_d["null_emp"] = _score_move(rows, pn_s, cn_s, ln_s, "spy_gap_excess", "spy_gap_bucket")
    pn_t, ln_t, cn_t = _exp_pred("tlt_gap_excess", None, th["tlt_gap"], {"mode": "null"})
    tlt_d["null_emp"] = _score_move(rows, pn_t, cn_t, ln_t, "tlt_gap_excess", "tlt_gap_bucket")

    ms22 = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(tr22, "spy_gap_excess", "vix_daily_sigma")
    ps22, ls22 = ms22.predict_buckets(rows, th["spy_gap"])
    spy_d["bayes_hier_gls_2022"] = _score_move(rows, ps22, [_prob_to_call_bucket(p) for p in ps22], ls22, "spy_gap_excess", "spy_gap_bucket", ln_s)
    mt22 = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(tr22, "tlt_gap_excess", "tlt_rv_20d")
    pt22, lt22 = mt22.predict_buckets(rows, th["tlt_gap"])
    tlt_d["bayes_hier_gls_2022"] = _score_move(rows, pt22, [_prob_to_call_bucket(p) for p in pt22], lt22, "tlt_gap_excess", "tlt_gap_bucket", ln_t)

    for nm, kw in (
        ("bayes_hier_gls_exp", {"mode": "hier", "heteroskedastic": True}),
        ("bayes_hier_regime_exp", {"mode": "hier_regime", "heteroskedastic": True}),
    ):
        ps, ls, cs = _exp_pred("spy_gap_excess", "vix_daily_sigma", th["spy_gap"], kw)
        spy_d[nm] = _score_move(rows, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", ln_s)
        pt, lt, ct = _exp_pred("tlt_gap_excess", "tlt_rv_20d", th["tlt_gap"], kw)
        tlt_d[nm] = _score_move(rows, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", ln_t)

    # Vol expanding HAR-VIX
    v_probs: list[dict[str, float]] = [{} for _ in rows]
    r2i = {id(r): i for i, r in enumerate(rows)}
    for yr in sorted({r["session"][:4] for r in rows}):
        sub = [r for r in rows if r["session"].startswith(f"{yr}-")]
        past = [r for r in pool if r["session"] < f"{yr}-01-01"]
        vm = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(past, "spy_day_gk_rv")
        out = vm.predict(sub, th["day_vol"], "spy_day_gk_rv", "spy_day_vol_bucket")
        for r, vp in zip(sub, out["probs"]):
            v_probs[r2i[id(r)]] = vp
    vol_d["har_vix_exp"] = _score_vol(rows, v_probs)
    return spy_d, tlt_d, vol_d


def _entries_to_probs(entries: list[dict], temps: dict[str, float], centroids: dict):
    ps, cs, ls = [], [], []
    pt, ct, lt = [], [], []
    pv = []
    for e in entries:
        if e.get("lp_spy_gap"):
            p1 = softmax_from_logprobs(e["lp_spy_gap"], MOVE_BUCKETS, temps["spy_gap"])
            p2 = softmax_from_logprobs(e["lp_tlt_gap"], MOVE_BUCKETS, temps["tlt_gap"])
            p3 = softmax_from_logprobs(e["lp_day_vol"], VOL_BUCKETS, temps["day_vol"])
            c1 = _prob_to_call_bucket(p1)
            c2 = _prob_to_call_bucket(p2)
        else:
            gb, tb, vb = e["greedy"]["gap"], e["greedy"]["tlt_gap"], e["greedy"]["day_vol"]
            p1 = {b: (1.0 if b == gb else 0.0) for b in MOVE_BUCKETS}
            p2 = {b: (1.0 if b == tb else 0.0) for b in MOVE_BUCKETS}
            p3 = {v: (1.0 if v == vb else 0.0) for v in VOL_BUCKETS}
            c1, c2 = gb, tb
        ps.append(p1); cs.append(c1); ls.append(expected_from_probs(p1, centroids["spy_gap"]))
        pt.append(p2); ct.append(c2); lt.append(expected_from_probs(p2, centroids["tlt_gap"]))
        pv.append(p3)
    return (ps, cs, ls), (pt, ct, lt), pv


def _subgroups(rows: list[dict], sc: dict, tkey: str, bkey: str) -> dict[str, dict]:
    masks = {
        "inflation": [r["primary_family"] == "inflation" for r in rows],
        "labor": [r["primary_family"] == "labor" for r in rows],
        "growth_activity": [r["primary_family"] == "growth_activity" for r in rows],
        "prior_CPI>=3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) >= 3.0 for r in rows],
        "corr_60d>0": [(r["features"].get("spy_tlt_corr_60d") or 0.0) > 0.0 for r in rows],
    }
    yb = [r[bkey] for r in rows]
    yx = [float(r[tkey]) for r in rows]
    out = {}
    for nm, m in masks.items():
        idxs = [i for i, k in enumerate(m) if k]
        if len(idxs) < 4:
            continue
        sp = spearman_rank_corr([sc["locs"][i] for i in idxs], [yx[i] for i in idxs])
        rps = ranked_probability_score([yb[i] for i in idxs], [sc["probs"][i] for i in idxs], MOVE_BUCKETS)
        out[nm] = {"n": len(idxs), "spearman": round(float(sp), 4) if sp is not None else None, "rps": round(float(rps), 5)}
    return out


def _strip(tbl: dict[str, dict]) -> dict[str, dict]:
    drop = {"row_nll", "row_rps", "locs", "probs"}
    return {k: {mk: mv for mk, mv in v.items() if mk not in drop} for k, v in tbl.items()}


def main() -> None:
    bundles = {
        pm: load_extended_macro_v3_split("dev_2024_2025", pm, also_eval_val2026=True)
        for pm in ("v3", "v3_bayes", "v3_nodate", "v3_bayes_nodate", "v3_zonly", "v3_bayes_zonly")
    }
    b0 = bundles["v3"]
    centroids = b0["centroids"]
    split_rows = {
        "es_2023": b0["es_rows"],
        "dev_2024_2025": b0["eval_sets"]["dev_2024_2025"],
        "val_2026": b0["eval_sets"]["val_2026"],
    }

    spy_all: dict[str, dict[str, dict]] = {}
    tlt_all: dict[str, dict[str, dict]] = {}
    vol_all: dict[str, dict[str, dict]] = {}
    for st in ("es_2023", "dev_2024_2025", "val_2026"):
        spy_all[st], tlt_all[st], vol_all[st] = _fit_econ_split(b0, st)

    cost_ledger: dict[str, float] = {}
    meta_ledger: dict[str, dict] = {}

    # 1) Zero-shot exact logprobs audits with wide T fit strictly on es_2023.
    counterfactuals: dict[str, dict] = {}
    for af in sorted((ROOT / "data" / "evals").glob("audit_*_v3.json")):
        ad = json.loads(af.read_text())
        cost_ledger[af.stem] = float(ad.get("estimated_cost_usd_uncached", 0.0))
        counterfactuals.update(ad.get("counterfactuals", {}))
        for mid, mode_map in ad.get("models", {}).items():
            tag = mid.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
            short = "small" if "small" in tag else ("mini" if "mini" in tag else "qwen9b")
            for pm in mode_map:
                rn = f"zs_lp_{tag}_{pm}"
                label = f"zs_{short}_{pm}[Tcal]"
                b = bundles[pm]
                es_e = _match_entries(CACHE_DIR / f"{rn}_es_2023.jsonl", mid, "es_2023", b["es_rows"], True)
                if not es_e:
                    continue
                temps = fit_es_temperatures(b["es_rows"], es_e, max_temp=25.0)
                meta_ledger[label] = {"family": "zero_shot_lp", "model": mid, "prompt_mode": pm, "temps": temps}
                for st in ("es_2023", "dev_2024_2025", "val_2026"):
                    rs = b["es_rows"] if st == "es_2023" else b["eval_sets"][st]
                    ent = _match_entries(CACHE_DIR / f"{rn}_{st}.jsonl", mid, st, rs, True)
                    if not ent:
                        continue
                    (ps, cs, ls), (pt, ct, lt), pv = _entries_to_probs(ent, temps, centroids)
                    spy_all[st][label] = _score_move(rs, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", spy_all[st]["null_emp"]["locs"])
                    tlt_all[st][label] = _score_move(rs, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", tlt_all[st]["null_emp"]["locs"])
                    vol_all[st][label] = _score_vol(rs, pv)

    # 2) All post-training runs under data/evals/macro_v3_runs/*/summary.json
    if RUNS_DIR.exists():
        for sp in sorted(RUNS_DIR.glob("*/summary.json")):
            s = json.loads(sp.read_text())
            rn = s["run_name"]
            mode = s["mode"]
            cost_ledger[rn] = float(s.get("estimated_cost_usd_uncached", 0.0))
            if mode == "zero_shot":
                continue  # superseded by exact logprobs zero-shot entries (still tracked in cost_ledger).
            pm = s.get("prompt_mode", "v3")
            b = bundles[pm]

            if mode == "rl_grpo_probs":
                meta_ledger[rn] = {"family": mode, "model": s["model_id"], "prompt_mode": pm, "best_step": s.get("best_step")}
                for st in ("es_2023", "dev_2024_2025", "val_2026"):
                    pp = CACHE_DIR / f"{rn}_{st}_probs.json"
                    if not pp.exists():
                        continue
                    pd_obj = json.loads(pp.read_text())
                    rs = b["es_rows"] if st == "es_2023" else b["eval_sets"][st]
                    ps, pt, pv = pd_obj["probs_spy"], pd_obj["probs_tlt"], pd_obj["probs_vol"]
                    cs = [_prob_to_call_bucket(p) for p in ps]
                    ct = [_prob_to_call_bucket(p) for p in pt]
                    ls = [expected_from_probs(p, centroids["spy_gap"]) for p in ps]
                    lt = [expected_from_probs(p, centroids["tlt_gap"]) for p in pt]
                    spy_all[st][rn] = _score_move(rs, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", spy_all[st]["null_emp"]["locs"])
                    tlt_all[st][rn] = _score_move(rs, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", tlt_all[st]["null_emp"]["locs"])
                    vol_all[st][rn] = _score_vol(rs, pv)
                continue

            ckpt = s.get("best_tinker_path")
            if not ckpt:
                continue
            append_zs = bool(s.get("append_zs_suffix", False))
            es_e = _match_entries(CACHE_DIR / f"{rn}_es_2023.jsonl", ckpt, "es_2023", b["es_rows"], append_zs)
            temps = fit_es_temperatures(b["es_rows"], es_e, max_temp=25.0) if es_e else {"spy_gap": 1.0, "tlt_gap": 1.0, "day_vol": 1.0}
            meta_ledger[rn] = {
                "family": mode,
                "model": s["model_id"],
                "prompt_mode": pm,
                "best_step": s.get("best_step"),
                "temps_es": temps if es_e else None,
                "tinker_path": ckpt,
            }
            for st in ("es_2023", "dev_2024_2025", "val_2026"):
                rs = b["es_rows"] if st == "es_2023" else b["eval_sets"][st]
                ent = _match_entries(CACHE_DIR / f"{rn}_{st}.jsonl", ckpt, st, rs, append_zs)
                if not ent:
                    continue
                (ps, cs, ls), (pt, ct, lt), pv = _entries_to_probs(ent, {"spy_gap": 1.0, "tlt_gap": 1.0, "day_vol": 1.0}, centroids)
                spy_all[st][rn] = _score_move(rs, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", spy_all[st]["null_emp"]["locs"])
                tlt_all[st][rn] = _score_move(rs, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", tlt_all[st]["null_emp"]["locs"])
                vol_all[st][rn] = _score_vol(rs, pv)
                if es_e:
                    lbl_t = f"{rn}[Tcal]"
                    (ps2, cs2, ls2), (pt2, ct2, lt2), pv2 = _entries_to_probs(ent, temps, centroids)
                    spy_all[st][lbl_t] = _score_move(rs, ps2, cs2, ls2, "spy_gap_excess", "spy_gap_bucket", spy_all[st]["null_emp"]["locs"])
                    tlt_all[st][lbl_t] = _score_move(rs, pt2, ct2, lt2, "tlt_gap_excess", "tlt_gap_bucket", tlt_all[st]["null_emp"]["locs"])
                    vol_all[st][lbl_t] = _score_vol(rs, pv2)

    # 3) Held-out es_2023 simplex stacking (selection and weights fit on es_2023 n=76).
    # Filter by actual `prompt_mode` metadata so date-masked RL/distill runs are included.
    date_masked_modes = {"v3_nodate", "v3_bayes_nodate", "v3_zonly", "v3_bayes_zonly"}

    def _is_date_masked_model(key: str) -> bool:
        base_k = key[:-6] if key.endswith("[Tcal]") else key
        pm = (meta_ledger.get(key) or meta_ledger.get(base_k) or {}).get("prompt_mode")
        return pm in date_masked_modes

    stack_info: dict[str, Any] = {}
    nodate_cands = [
        k for k in spy_all["es_2023"]
        if _is_date_masked_model(k) and k in spy_all["dev_2024_2025"] and k in spy_all["val_2026"]
    ]
    if nodate_cands:
        # Pair best date-masked model (selected strictly on es_2023 RPS) with bayes_hier_gls_exp.
        for tgt_name, tbl_all, bkey, xkey, ref_nm, labels in (
            ("spy_gap", spy_all, "spy_gap_bucket", "spy_gap_excess", "bayes_hier_gls_exp", MOVE_BUCKETS),
            ("tlt_gap", tlt_all, "tlt_gap_bucket", "tlt_gap_excess", "bayes_hier_gls_exp", MOVE_BUCKETS),
            ("day_vol", vol_all, "spy_day_vol_bucket", "spy_day_gk_rv", "har_vix_exp", VOL_BUCKETS),
        ):
            best_es = min(nodate_cands, key=lambda k: tbl_all["es_2023"][k]["rps"])
            es_yb = [r[bkey] for r in split_rows["es_2023"]]
            lp_mat = np.column_stack(
                [
                    [math.log(max(p[y], 1e-12)) for p, y in zip(tbl_all["es_2023"][best_es]["probs"], es_yb)],
                    [math.log(max(p[y], 1e-12)) for p, y in zip(tbl_all["es_2023"][ref_nm]["probs"], es_yb)],
                ]
            )
            w_es = yao_stacking_weights(lp_mat)
            ens_name = f"yao_es({best_es[:18]},econ)"
            stack_info[tgt_name] = {"selected_on_es2023": best_es, "w_llm": round(w_es[0], 4), "w_econ": round(w_es[1], 4)}
            for st in ("es_2023", "dev_2024_2025", "val_2026"):
                mix_p = []
                for pa, pb in zip(tbl_all[st][best_es]["probs"], tbl_all[st][ref_nm]["probs"]):
                    m = {lb: w_es[0] * pa[lb] + w_es[1] * pb[lb] for lb in labels}
                    s = sum(m.values())
                    mix_p.append({lb: v / s for lb, v in m.items()})
                if tgt_name == "day_vol":
                    tbl_all[st][ens_name] = _score_vol(split_rows[st], mix_p)
                else:
                    mc = [_prob_to_call_bucket(p) for p in mix_p]
                    ml = [expected_from_probs(p, centroids[tgt_name]) for p in mix_p]
                    tbl_all[st][ens_name] = _score_move(split_rows[st], mix_p, mc, ml, xkey, bkey, tbl_all[st]["null_emp"]["locs"])

    # 4) Paired tests on blind dev_2024_2025 (n=142) vs null_emp and bayes_hier_gls_exp.
    dev_sess = [r["session"] for r in split_rows["dev_2024_2025"]]
    dev_y_spy = [float(r["spy_gap_excess"]) for r in split_rows["dev_2024_2025"]]
    dev_y_tlt = [float(r["tlt_gap_excess"]) for r in split_rows["dev_2024_2025"]]
    paired_dev: dict[str, dict] = {"spy_gap": {}, "tlt_gap": {}, "day_vol": {}}
    for nm, sc in spy_all["dev_2024_2025"].items():
        if nm == "null_emp":
            continue
        ref = spy_all["dev_2024_2025"]["bayes_hier_gls_exp"]
        nul = spy_all["dev_2024_2025"]["null_emp"]
        rec_p: dict[str, float | None] = {
            "vs_null_cw_p": round(clark_west_test(dev_y_spy, sc["locs"], nul["locs"])["p_one_sided"], 4),
            "vs_null_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], nul["row_rps"])["p_two_sided"], 4),
        }
        if nm != "bayes_hier_gls_exp":
            rec_p.update(
                {
                    "vs_bayes_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], ref["row_rps"])["p_two_sided"], 4),
                    "vs_bayes_dm_nll_p": round(diebold_mariano_test(sc["row_nll"], ref["row_nll"])["p_two_sided"], 4),
                    "vs_bayes_boot_p_better": round(paired_session_bootstrap(dev_sess, sc["row_rps"], ref["row_rps"])["prob_a_better"], 4),
                }
            )
        paired_dev["spy_gap"][nm] = rec_p
    for nm, sc in tlt_all["dev_2024_2025"].items():
        if nm == "null_emp":
            continue
        ref = tlt_all["dev_2024_2025"]["bayes_hier_gls_exp"]
        nul = tlt_all["dev_2024_2025"]["null_emp"]
        rec_p = {
            "vs_null_cw_p": round(clark_west_test(dev_y_tlt, sc["locs"], nul["locs"])["p_one_sided"], 4),
            "vs_null_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], nul["row_rps"])["p_two_sided"], 4),
        }
        if nm != "bayes_hier_gls_exp":
            rec_p.update(
                {
                    "vs_bayes_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], ref["row_rps"])["p_two_sided"], 4),
                    "vs_bayes_dm_nll_p": round(diebold_mariano_test(sc["row_nll"], ref["row_nll"])["p_two_sided"], 4),
                    "vs_bayes_boot_p_better": round(paired_session_bootstrap(dev_sess, sc["row_rps"], ref["row_rps"])["prob_a_better"], 4),
                }
            )
        paired_dev["tlt_gap"][nm] = rec_p
    for nm, sc in vol_all["dev_2024_2025"].items():
        if nm == "har_vix_exp":
            continue
        ref = vol_all["dev_2024_2025"]["har_vix_exp"]
        paired_dev["day_vol"][nm] = {
            "vs_har_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], ref["row_rps"])["p_two_sided"], 4),
            "vs_har_boot_p_better": round(paired_session_bootstrap(dev_sess, sc["row_rps"], ref["row_rps"])["prob_a_better"], 4),
        }

    # 5) Reproducible prior-copying & selective-override audit for verbalized-prob models (dev_2024_2025 & val_2026).
    def _round_2dp_norm(p: dict[str, float], labels: tuple[str, ...]) -> dict[str, float]:
        raw = {k: round(float(p[k]), 2) for k in labels}
        s = sum(raw.values())
        return {k: raw[k] / s for k in labels}

    prior_copy_audit: dict[str, dict[str, Any]] = {}
    prob_models = [k for k, m in sorted(meta_ledger.items()) if m.get("family") == "rl_grpo_probs"]
    for st in ("dev_2024_2025", "val_2026"):
        rs = split_rows[st]
        sess_st = [r["session"] for r in rs]
        st_out: dict[str, Any] = {"n": len(rs), "rounding_2dp_diff_rps": {}, "models": {}}
        for tgt_k, tbl, ref_nm, bkey, xkey, labs in (
            ("spy_gap", spy_all[st], "bayes_hier_gls_exp", "spy_gap_bucket", "spy_gap_excess", MOVE_BUCKETS),
            ("tlt_gap", tlt_all[st], "bayes_hier_gls_exp", "tlt_gap_bucket", "tlt_gap_excess", MOVE_BUCKETS),
            ("day_vol", vol_all[st], "har_vix_exp", "spy_day_vol_bucket", None, VOL_BUCKETS),
        ):
            yb = [r[bkey] for r in rs]
            yx = [float(r[xkey]) for r in rs] if xkey else None
            bp_exact = tbl[ref_nm]["probs"]
            bp_2dp = [_round_2dp_norm(p, labs) for p in bp_exact]
            rr_ex = [float(ranked_probability_score([yb[i]], [bp_exact[i]], labs)) for i in range(len(rs))]
            rr_2d = [float(ranked_probability_score([yb[i]], [bp_2dp[i]], labs)) for i in range(len(rs))]
            st_out["rounding_2dp_diff_rps"][tgt_k] = round((sum(rr_2d) - sum(rr_ex)) / len(rs), 6)
            for pm_name in prob_models:
                if pm_name not in tbl:
                    continue
                lp = tbl[pm_name]["probs"]
                l1_ex = [sum(abs(a[k] - b[k]) for k in labs) for a, b in zip(lp, bp_exact)]
                l1_2d = [sum(abs(a[k] - b[k]) for k in labs) for a, b in zip(lp, bp_2dp)]
                ov_ex = [i for i, d in enumerate(l1_ex) if d > 0.025]
                ov_2d = [i for i, d in enumerate(l1_2d) if d > 0.025]
                rr_l = tbl[pm_name]["row_rps"]
                rho_all = rho_ov_ex = rho_ov_2d = None
                if yx is not None:
                    devs = [expected_from_probs(lp[i], centroids[tgt_k]) - expected_from_probs(bp_exact[i], centroids[tgt_k]) for i in range(len(rs))]
                    r_a = spearman_rank_corr(devs, yx)
                    rho_all = round(float(r_a), 4) if r_a is not None else None
                    if len(ov_ex) >= 3:
                        r_oe = spearman_rank_corr([devs[i] for i in ov_ex], [yx[i] for i in ov_ex])
                        rho_ov_ex = round(float(r_oe), 4) if r_oe is not None else None
                    if len(ov_2d) >= 3:
                        r_o2 = spearman_rank_corr([devs[i] for i in ov_2d], [yx[i] for i in ov_2d])
                        rho_ov_2d = round(float(r_o2), 4) if r_o2 is not None else None
                st_out["models"].setdefault(pm_name, {})[tgt_k] = {
                    "mean_l1_exact": round(sum(l1_ex) / len(l1_ex), 4),
                    "mean_l1_2dp": round(sum(l1_2d) / len(l1_2d), 4),
                    "copy_exact_le_0025": len(rs) - len(ov_ex),
                    "copy_2dp_le_0025": len(rs) - len(ov_2d),
                    "n_override_exact": len(ov_ex),
                    "override_wins_exact": sum(1 for i in ov_ex if rr_l[i] < rr_ex[i]),
                    "n_override_2dp": len(ov_2d),
                    "override_wins_2dp": sum(1 for i in ov_2d if rr_l[i] < rr_2d[i]),
                    "delta_rps_exact": round((sum(rr_l) - sum(rr_ex)) / len(rs), 5),
                    "delta_rps_vs_2dp": round((sum(rr_l) - sum(rr_2d)) / len(rs), 5),
                    "dm_p_exact": round(diebold_mariano_test(rr_l, rr_ex)["p_two_sided"], 4),
                    "dm_p_vs_2dp": round(diebold_mariano_test(rr_l, rr_2d)["p_two_sided"], 4),
                    "boot_p_better_exact": round(paired_session_bootstrap(sess_st, rr_l, rr_ex)["prob_a_better"], 4),
                    "rho_all": rho_all,
                    "rho_override_exact": rho_ov_ex,
                    "rho_override_2dp": rho_ov_2d,
                }
        prior_copy_audit[st] = st_out

    sub_dev_spy = {
        nm: _subgroups(split_rows["dev_2024_2025"], sc, "spy_gap_excess", "spy_gap_bucket")
        for nm, sc in spy_all["dev_2024_2025"].items()
    }
    sub_dev_tlt = {
        nm: _subgroups(split_rows["dev_2024_2025"], sc, "tlt_gap_excess", "tlt_gap_bucket")
        for nm, sc in tlt_all["dev_2024_2025"].items()
    }

    report = {
        "test_set_status": "SEALED (data/labels_macro_v3/test.jsonl untouched)",
        "total_estimated_cost_usd_uncached": round(sum(cost_ledger.values()), 4),
        "cost_ledger_usd_uncached": {k: round(v, 4) for k, v in sorted(cost_ledger.items())},
        "model_meta": meta_ledger,
        "counterfactuals": counterfactuals,
        "es2023_causal_stacking": stack_info,
        "splits": {
            st: {"spy_gap": _strip(spy_all[st]), "tlt_gap": _strip(tlt_all[st]), "day_vol": _strip(vol_all[st])}
            for st in ("es_2023", "dev_2024_2025", "val_2026")
        },
        "paired_tests_dev_2024_2025": paired_dev,
        "prior_copy_audit": prior_copy_audit,
        "subgroups_dev_spy": sub_dev_spy,
        "subgroups_dev_tlt": sub_dev_tlt,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== MASTER REPORT (test SEALED) | Total est uncached spend: ${report['total_estimated_cost_usd_uncached']:.4f} ===")
    for st in ("dev_2024_2025", "val_2026"):
        print(f"\n==================== {st.upper()} (n={len(split_rows[st])}) ====================")
        for title, key in (("SPY_GAP", "spy_gap"), ("TLT_GAP", "tlt_gap")):
            print(f"\n--- {title} (sorted by RPS) ---")
            print(f"{'model':<38} {'spear':>6} {'R2_CT':>7} {'RPS':>7} {'NLL':>6} {'Brier':>6} {'dir_nf':>7} {'acc_cal':>7} {'mF1':>6}")
            items = sorted(report["splits"][st][key].items(), key=lambda kv: kv[1]["rps"])
            for mn, sc in items:
                sp_s = f"{sc['spearman']:+6.3f}" if sc["spearman"] is not None else "   n/a"
                dn_s = f"{sc['dir_nf']*100:6.1f}%" if sc["dir_nf"] is not None else "    n/a"
                ac_s = f"{sc['acc_called']*100:6.1f}%" if sc["acc_called"] is not None else "    n/a"
                print(f"{mn:<38} {sp_s} {sc['r2_ct']*100:+6.2f}% {sc['rps']:7.5f} {sc['nll']:6.3f} {sc['brier']:6.3f} {dn_s} {ac_s} {sc['macro_f1']:6.3f}")
        print(f"\n--- DAY_VOL (sorted by RPS) ---")
        print(f"{'model':<38} {'acc':>6} {'mF1':>6} {'RPS':>7} {'NLL':>6} {'mono':>5}")
        for mn, sc in sorted(report["splits"][st]["day_vol"].items(), key=lambda kv: kv[1]["rps"]):
            mo = "  yes" if sc["monotone"] is True else ("   no" if sc["monotone"] is False else "  n/a")
            print(f"{mn:<38} {sc['accuracy']*100:5.1f}% {sc['macro_f1']:6.3f} {sc['rps']:7.5f} {sc['nll']:6.3f} {mo}")
    print(f"\nCausal es_2023 Yao stacking: {json.dumps(stack_info)}")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
