"""One-shot frozen evaluation of pre-registered macro_v3 finalists on sealed test.jsonl.

Requires explicit opt-in flags `--confirm-sealed-test` and `--confirm-vendor-terms`.
Never prints individual test rows, dates, headlines, or credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from news_impact.audit_v3 import (  # noqa: E402
    assistant_text_prefix_ids,
    evaluate_split_with_logprobs,
    format_nodate_user_text,
    make_renderer,
)
from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS, spearman_rank_corr  # noqa: E402
from news_impact.bayes_macro import (  # noqa: E402
    BayesianHarVixVolModel,
    BayesianMacroModel,
    campbell_thompson_r2,
    clark_west_test,
    diebold_mariano_test,
    paired_session_bootstrap,
)
from news_impact.labels import fit_move_thresholds, move_bucket  # noqa: E402
from news_impact.post_train_v3 import PROB_RL_SUFFIX, parse_prob_rl_response  # noqa: E402
from news_impact.stats_eval import expected_from_probs, ranked_probability_score  # noqa: E402
from news_impact.train_macro_v3 import (  # noqa: E402
    CACHE_DIR,
    MODEL_PRICING_PER_M,
    RUNS_DIR,
    V3_DIR,
    _inject_bayes_lines,
    _prob_to_call_bucket,
    _retag_rows_with_thresholds,
    estimate_and_check_cost,
    load_macro_v3_split,
)
from news_impact.train_sft import _retry_rpc, file_sha256  # noqa: E402
from scripts.compare_all_v3 import _entries_to_probs, _score_move, _score_vol, _strip, _subgroups  # noqa: E402

OUT_PATH = ROOT / "data" / "evals" / "macro_v3_sealed_test.json"
MAX_SEALED_TEST_COST_USD = 2.00

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("available_at", re.compile(r"Available at")),
    ("iso_date", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("slash_date", re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
    ("year_202x", re.compile(r"\b202[0-9]\b(?!\s*(?:K|M|B)\b)")),
    ("month_suffix", re.compile(r"\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:/\d{2})?\)")),
    ("quarter_suffix", re.compile(r"\(Q[1-4]\)")),
)

FROZEN_SLATE: tuple[dict[str, Any], ...] = (
    {
        "name": "small_rl_cispo_probs_bayes",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": True,
        "prompt_mode": "v3_bayes_nodate",
        "summary_dir": "small_rl_cispo_probs_bayes",
        "role": "primary",
    },
    {
        "name": "small_rl_cispo_probs_bayes_zonly",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": True,
        "prompt_mode": "v3_bayes_zonly",
        "summary_dir": "small_rl_cispo_probs_bayes",
        "role": "primary_zonly_audit",
    },
    {
        "name": "zs_small_probs_nodate",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": False,
        "prompt_mode": "v3_nodate",
        "summary_dir": "zs_small_probs_nodate",
        "role": "comparator",
    },
    {
        "name": "zs_small_probs_zonly",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": False,
        "prompt_mode": "v3_zonly",
        "summary_dir": "zs_small_probs_zonly",
        "role": "comparator_zonly",
    },
    {
        "name": "zs_small_probs_bayes_nodate",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": False,
        "prompt_mode": "v3_bayes_nodate",
        "summary_dir": "zs_small_probs_bayes_nodate",
        "role": "comparator",
    },
    {
        "name": "zs_small_probs_bayes_zonly",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": False,
        "prompt_mode": "v3_bayes_zonly",
        "summary_dir": "zs_small_probs_bayes_zonly",
        "role": "comparator_zonly",
    },
    {
        "name": "mini_rl_cispo_probs",
        "kind": "probs",
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "uses_checkpoint": True,
        "prompt_mode": "v3_nodate",
        "summary_dir": "mini_rl_cispo_probs",
        "role": "comparator_mini",
    },
    {
        "name": "small_sft_bayes_nodate_lr2e5",
        "kind": "logprobs",
        "model_id": "thinkingmachines/Inkling-2-Small",
        "uses_checkpoint": True,
        "prompt_mode": "v3_bayes_nodate",
        "summary_dir": "small_sft_bayes_nodate_lr2e5",
        "role": "comparator_sft",
    },
    {
        "name": "qwen_sft_bayes_nodate_lr4e5",
        "kind": "logprobs",
        "model_id": "Qwen/Qwen3.5-9B",
        "uses_checkpoint": True,
        "prompt_mode": "v3_bayes_nodate",
        "summary_dir": "qwen_sft_bayes_nodate_lr4e5",
        "role": "comparator_qwen",
    },
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="One-shot sealed test evaluation on data/labels_macro_v3/test.jsonl.")
    ap.add_argument("--confirm-sealed-test", action="store_true", help="Required explicit opt-in to evaluate test.jsonl.")
    ap.add_argument("--confirm-vendor-terms", action="store_true", help="Required confirmation of vendor/API terms.")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing macro_v3_sealed_test.json.")
    ap.add_argument("--checkpoint", action="append", default=[], help="Optional NAME=URI override for a slate checkpoint.")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=96)
    return ap.parse_args(argv)


def parse_checkpoint_overrides(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected NAME=URI for --checkpoint, got: {raw}")
        name, uri = raw.split("=", 1)
        out[name.strip()] = uri.strip()
    return out


def resolve_tinker_path(spec: dict[str, Any], overrides: dict[str, str]) -> str | None:
    if not spec.get("uses_checkpoint"):
        return None
    if spec["name"] in overrides:
        return overrides[spec["name"]]
    if spec["summary_dir"] in overrides:
        return overrides[spec["summary_dir"]]
    summary_path = RUNS_DIR / spec["summary_dir"] / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing {summary_path}; pass --checkpoint {spec['name']}=<sampler_uri>."
        )
    summary_obj = json.loads(summary_path.read_text())
    path = summary_obj.get("best_tinker_path")
    if not path:
        raise KeyError(
            f"Missing 'best_tinker_path' in {summary_path}; pass --checkpoint {spec['name']}=<sampler_uri>."
        )
    return str(path)


def find_prompt_date_leaks(prompts: list[str]) -> list[str]:
    """Return rule identifiers for any date, year, or period-suffix leaks across prompts."""
    hits: list[str] = []
    for idx, text in enumerate(prompts):
        for tag, pat in LEAK_PATTERNS:
            if pat.search(text):
                hits.append(f"row[{idx}]:{tag}")
    return hits


def _round_2dp_norm(probs: dict[str, float], labels: tuple[str, ...]) -> dict[str, float]:
    raw = {k: round(float(probs[k]), 2) for k in labels}
    s = sum(raw.values())
    return {k: raw[k] / s for k in labels}


def _load_past_pools() -> tuple[list[dict], list[dict], list[dict]]:
    tr_all = [json.loads(ln) for ln in (V3_DIR / "train.jsonl").read_text().splitlines() if ln.strip()]
    va_all = [json.loads(ln) for ln in (V3_DIR / "val.jsonl").read_text().splitlines() if ln.strip()]
    tr_non_burn = [r for r in tr_all if not r.get("burn_in")]
    va_surp = [r for r in va_all if r.get("has_surprise")]

    past_2022 = [copy.deepcopy(r) for r in tr_non_burn if r["session"] < "2023-01-01"]
    past_2025 = [copy.deepcopy(r) for r in tr_non_burn if r["session"] < "2026-01-01"]
    past_2026_05 = [copy.deepcopy(r) for r in (tr_non_burn + va_surp)]
    if len(past_2022) != 493 or len(past_2025) != 711 or len(past_2026_05) != 742:
        raise RuntimeError(
            f"Unexpected historical pool counts: 2022={len(past_2022)}, 2025={len(past_2025)}, 2026_05={len(past_2026_05)}"
        )
    if any(r["session"] >= "2026-06-01" for r in past_2026_05):
        raise RuntimeError("Pre-test fitting pool contains rows >= 2026-06-01.")
    return past_2022, past_2025, past_2026_05


def _load_and_retag_sealed_test(
    spy_th: dict[str, float],
    tlt_th: dict[str, float],
    vol_th: dict[str, float],
) -> tuple[list[dict], int]:
    test_path = V3_DIR / "test.jsonl"
    raw_rows = [json.loads(ln) for ln in test_path.read_text().splitlines() if ln.strip()]
    test_rows = [copy.deepcopy(r) for r in raw_rows if r.get("has_surprise")]
    if len(test_rows) != 50:
        raise RuntimeError(f"Expected 50 has_surprise rows in test.jsonl, found {len(test_rows)}.")
    if any(r["session"] < "2026-06-01" for r in test_rows):
        raise RuntimeError("Found session < 2026-06-01 inside sealed test.jsonl!")
    _retag_rows_with_thresholds(test_rows, spy_th, tlt_th, vol_th)
    return test_rows, len(raw_rows)


def _fit_econ_and_bayes_prompts(
    test_rows: list[dict],
    past_2022: list[dict],
    past_2025: list[dict],
    past_2026_05: list[dict],
    spy_th: dict[str, float],
    tlt_th: dict[str, float],
    vol_th: dict[str, float],
) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict], list[list[str]], dict[str, Any] | None]:
    spy_d: dict[str, dict] = {}
    tlt_d: dict[str, dict] = {}
    vol_d: dict[str, dict] = {}

    m_null_s = BayesianMacroModel(mode="null").fit(past_2026_05, "spy_gap_excess", None)
    pn_s, ln_s = m_null_s.predict_buckets(test_rows, spy_th)
    spy_d["null_emp"] = _score_move(test_rows, pn_s, [_prob_to_call_bucket(p) for p in pn_s], ln_s, "spy_gap_excess", "spy_gap_bucket")

    m_null_t = BayesianMacroModel(mode="null").fit(past_2026_05, "tlt_gap_excess", None)
    pn_t, ln_t = m_null_t.predict_buckets(test_rows, tlt_th)
    tlt_d["null_emp"] = _score_move(test_rows, pn_t, [_prob_to_call_bucket(p) for p in pn_t], ln_t, "tlt_gap_excess", "tlt_gap_bucket")

    bayes_lines_per_row: list[list[str]] = []
    specs = (
        ("bayes_hier_gls_2026_05", past_2026_05, "hier", True),
        ("bayes_hier_regime_2026_05", past_2026_05, "hier_regime", False),
        ("bayes_hier_gls_2025", past_2025, "hier", False),
        ("bayes_hier_gls_2022", past_2022, "hier", False),
    )
    primary_sp: list[dict[str, float]] = []
    primary_tp: list[dict[str, float]] = []
    primary_sd: list[tuple[float, float, float]] = []
    primary_td: list[tuple[float, float, float]] = []

    for nm, pool, mode, save_dist in specs:
        ms = BayesianMacroModel(mode=mode, heteroskedastic=True).fit(pool, "spy_gap_excess", "vix_daily_sigma")
        ps, ls = ms.predict_buckets(test_rows, spy_th)
        spy_d[nm] = _score_move(test_rows, ps, [_prob_to_call_bucket(p) for p in ps], ls, "spy_gap_excess", "spy_gap_bucket", ln_s)
        mt = BayesianMacroModel(mode=mode, heteroskedastic=True).fit(pool, "tlt_gap_excess", "tlt_rv_20d")
        pt, lt = mt.predict_buckets(test_rows, tlt_th)
        tlt_d[nm] = _score_move(test_rows, pt, [_prob_to_call_bucket(p) for p in pt], lt, "tlt_gap_excess", "tlt_gap_bucket", ln_t)
        if save_dist:
            primary_sp, primary_tp = ps, pt
            primary_sd = ms.predict_dist(test_rows)
            primary_td = mt.predict_dist(test_rows)

    primary_vp: list[dict[str, float]] = []
    for nm, pool, save_v in (("har_vix_2026_05", past_2026_05, True), ("har_vix_2025", past_2025, False)):
        mv = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(pool, "spy_day_gk_rv")
        vp = mv.predict(test_rows, vol_th, "spy_day_gk_rv", "spy_day_vol_bucket")["probs"]
        vol_d[nm] = _score_vol(test_rows, vp)
        if save_v:
            primary_vp = vp

    for sd, sp, td, tp, vp in zip(primary_sd, primary_sp, primary_td, primary_tp, primary_vp):
        bayes_lines_per_row.append(
            [
                (
                    f"Causal Bayesian econ prior (SPY gap): loc={sd[1]:+0.5f}, scale={sd[2]:0.5f}, "
                    f"P(db/d/f/u/ub)={sp['down_big']:.2f}/{sp['down']:.2f}/{sp['flat']:.2f}/{sp['up']:.2f}/{sp['up_big']:.2f}"
                ),
                (
                    f"Causal Bayesian econ prior (TLT gap): loc={td[1]:+0.5f}, scale={td[2]:0.5f}, "
                    f"P(db/d/f/u/ub)={tp['down_big']:.2f}/{tp['down']:.2f}/{tp['flat']:.2f}/{tp['up']:.2f}/{tp['up_big']:.2f}"
                ),
                f"Causal Bayesian HAR-VIX prior (day vol): P(low/mid/high)={vp['low']:.2f}/{vp['mid']:.2f}/{vp['high']:.2f}",
            ]
        )

    placebo = None
    if all(r.get("spy_o2c_excess") is not None for r in test_rows):
        o2c_th = fit_move_thresholds([float(r["spy_o2c_excess"]) for r in past_2022])
        o2c_rows = [copy.deepcopy(r) | {"spy_o2c_bucket": move_bucket(float(r["spy_o2c_excess"]), o2c_th)} for r in test_rows]
        mn_o = BayesianMacroModel(mode="null").fit(past_2026_05, "spy_o2c_excess", None)
        pno, lno = mn_o.predict_buckets(o2c_rows, o2c_th)
        mb_o = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(past_2026_05, "spy_o2c_excess", "vix_daily_sigma")
        pbo, lbo = mb_o.predict_buckets(o2c_rows, o2c_th)
        yx_o = [float(r["spy_o2c_excess"]) for r in o2c_rows]
        yb_o = [r["spy_o2c_bucket"] for r in o2c_rows]
        cw_o = clark_west_test(yx_o, lbo, lno)
        sp_o = spearman_rank_corr(lbo, yx_o)
        placebo = {
            "n": len(o2c_rows),
            "spearman": round(float(sp_o), 4) if sp_o is not None else None,
            "r2_ct": round(float(campbell_thompson_r2(yx_o, lbo, lno)), 5),
            "cw_p_one_sided": round(float(cw_o["p_one_sided"]), 4),
            "rps_bayes": round(float(ranked_probability_score(yb_o, pbo, MOVE_BUCKETS)), 5),
            "rps_null": round(float(ranked_probability_score(yb_o, pno, MOVE_BUCKETS)), 5),
        }

    return spy_d, tlt_d, vol_d, bayes_lines_per_row, placebo


def _build_prompt_sets(test_rows: list[dict], bayes_lines: list[list[str]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for pm, z_only, use_bayes in (
        ("v3_nodate", False, False),
        ("v3_zonly", True, False),
        ("v3_bayes_nodate", False, True),
        ("v3_bayes_zonly", True, True),
    ):
        rows_pm = copy.deepcopy(test_rows)
        for idx, r in enumerate(rows_pm):
            r["messages"] = [
                {"role": "user", "content": format_nodate_user_text(r, z_only=z_only)},
                r["messages"][1],
            ]
            if use_bayes:
                _inject_bayes_lines(r, bayes_lines[idx])
        leaks = find_prompt_date_leaks([r["messages"][0]["content"] for r in rows_pm])
        if leaks:
            raise RuntimeError(f"Pre-flight prompt leak check failed on {pm}: {leaks[:5]}")
        out[pm] = rows_pm
    return out


def _estimate_slate_costs(prompt_sets: dict[str, list[dict]], max_tokens: int) -> tuple[float, dict[str, float]]:
    from tml_renderers import chat
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    renderer_cache: dict[str, Any] = {}
    per_run: dict[str, float] = {}
    total = 0.0
    for spec in FROZEN_SLATE:
        mid = spec["model_id"]
        if mid not in renderer_cache:
            renderer_cache[mid] = make_renderer(mid, effort=0)
        renderer, family = renderer_cache[mid]
        rows = prompt_sets[spec["prompt_mode"]]
        suffix = PROB_RL_SUFFIX if spec["kind"] == "probs" else ""
        prefill_toks = 0
        for r in rows:
            spans, _ = renderer.render_for_completion(
                [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": r["messages"][0]["content"] + suffix})]
            )
            ids = token_spans_to_tinker_model_input(spans).to_ints()
            if spec["kind"] == "probs":
                ids = assistant_text_prefix_ids(renderer, family, ids)
            prefill_toks += len(ids)
        if spec["kind"] == "probs":
            sample_toks = len(rows) * max_tokens
            eff_prefill = prefill_toks
        else:
            # 1 greedy call + 13 compute_logprobs candidate calls (~10 suffix tokens each).
            eff_prefill = prefill_toks * 14 + len(rows) * 13 * 10
            sample_toks = len(rows) * max_tokens
        c = estimate_and_check_cost(mid, eff_prefill, sample_toks, 0, allow_paid=True, max_cost_usd=MAX_SEALED_TEST_COST_USD)
        per_run[spec["name"]] = c
        total += c
    total = round(total, 4)
    if total > MAX_SEALED_TEST_COST_USD + 1e-9:
        raise SystemExit(f"Combined sealed test cost ${total:.4f} exceeds cap ${MAX_SEALED_TEST_COST_USD:.2f}")
    return total, per_run


async def _eval_probs_run(
    spec: dict[str, Any],
    tinker_path: str | None,
    rows: list[dict],
    *,
    max_tokens: int,
    concurrency: int,
) -> dict[str, Any]:
    import tinker
    from tml_renderers import chat, tinker as tml_tinker

    run_name = spec["name"]
    model_id = spec["model_id"]
    renderer, family = make_renderer(model_id, effort=0)
    tok = renderer.tokenizer
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None

    row_keys = [
        hashlib.sha256(
            f"{tinker_path or model_id}\ntest_2026_h2\n{spec['prompt_mode']}\n{r['messages'][0]['content'] + PROB_RL_SUFFIX}".encode("utf-8")
        ).hexdigest()
        for r in rows
    ]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"sealed_test_{run_name}_probs.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("keys") == row_keys:
            return cached

    sc = tinker.ServiceClient(display_name=f"lopjlb-sealed-{run_name}")
    sampler = await (
        sc.create_sampling_client(model_path=tinker_path)
        if tinker_path
        else sc.create_sampling_client(base_model=model_id)
    )
    sem = asyncio.Semaphore(max(1, concurrency))
    started = time.monotonic()

    async def _one(r: dict) -> tuple[dict[str, dict[str, float]] | None, int]:
        prompt = r["messages"][0]["content"] + PROB_RL_SUFFIX
        spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})])
        pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
        s_in = tinker.ModelInput.from_ints(assistant_text_prefix_ids(renderer, family, pids))
        async with sem:
            res = await _retry_rpc(
                lambda: sampler.sample(
                    prompt=s_in,
                    num_samples=1,
                    sampling_params=tinker.types.SamplingParams(max_tokens=max_tokens, temperature=0, stop=stop_list),
                )
            )
        seq = res.sequences[0]
        return parse_prob_rl_response(tok.decode(seq.tokens)), len(seq.tokens)

    outs = await asyncio.gather(*(_one(r) for r in rows))
    wall = round(time.monotonic() - started, 3)
    unif_m = {b: 0.2 for b in MOVE_BUCKETS}
    unif_v = {v: 1.0 / 3.0 for v in VOL_BUCKETS}
    sp, tp, vp = [], [], []
    ok = ctoks = 0
    for parsed, nt in outs:
        ctoks += nt
        if parsed is not None:
            ok += 1
            sp.append(parsed["spy"]); tp.append(parsed["tlt"]); vp.append(parsed["vol"])
        else:
            sp.append(unif_m); tp.append(unif_m); vp.append(unif_v)
    fail_rate = round((len(rows) - ok) / len(rows), 4)
    if fail_rate > 0.10:
        raise RuntimeError(f"Unexpected high parse_fail_rate={fail_rate:.2%} on {run_name}; aborting.")
    payload = {
        "keys": row_keys,
        "probs_spy": sp,
        "probs_tlt": tp,
        "probs_vol": vp,
        "parse_fail_rate": fail_rate,
        "completion_tokens": ctoks,
        "thinking_tokens": 0,
        "wall_s": wall,
    }
    cache_path.write_text(json.dumps(payload) + "\n")
    return payload


def _compute_prior_audit(
    rows: list[dict],
    spy_tbl: dict[str, dict],
    tlt_tbl: dict[str, dict],
    vol_tbl: dict[str, dict],
    prob_models: list[str],
    centroids: dict[str, dict[str, float]],
) -> dict[str, Any]:
    sess = [r["session"] for r in rows]
    out: dict[str, Any] = {"n": len(rows), "rounding_2dp_diff_rps": {}, "models": {}}
    for tgt_k, tbl, ref_nm, bkey, xkey, labs in (
        ("spy_gap", spy_tbl, "bayes_hier_gls_2026_05", "spy_gap_bucket", "spy_gap_excess", MOVE_BUCKETS),
        ("tlt_gap", tlt_tbl, "bayes_hier_gls_2026_05", "tlt_gap_bucket", "tlt_gap_excess", MOVE_BUCKETS),
        ("day_vol", vol_tbl, "har_vix_2026_05", "spy_day_vol_bucket", None, VOL_BUCKETS),
    ):
        yb = [r[bkey] for r in rows]
        yx = [float(r[xkey]) for r in rows] if xkey else None
        bp_ex = tbl[ref_nm]["probs"]
        bp_2d = [_round_2dp_norm(p, labs) for p in bp_ex]
        rr_ex = [float(ranked_probability_score([yb[i]], [bp_ex[i]], labs)) for i in range(len(rows))]
        rr_2d = [float(ranked_probability_score([yb[i]], [bp_2d[i]], labs)) for i in range(len(rows))]
        out["rounding_2dp_diff_rps"][tgt_k] = round((sum(rr_2d) - sum(rr_ex)) / len(rows), 6)
        for pm_name in prob_models:
            lp = tbl[pm_name]["probs"]
            l1_ex = [sum(abs(a[k] - b[k]) for k in labs) for a, b in zip(lp, bp_ex)]
            l1_2d = [sum(abs(a[k] - b[k]) for k in labs) for a, b in zip(lp, bp_2d)]
            ov_ex = [i for i, d in enumerate(l1_ex) if d > 0.025]
            ov_2d = [i for i, d in enumerate(l1_2d) if d > 0.025]
            rr_l = tbl[pm_name]["row_rps"]
            rho_all = rho_ov_ex = rho_ov_2d = None
            if yx is not None:
                devs = [expected_from_probs(lp[i], centroids[tgt_k]) - expected_from_probs(bp_ex[i], centroids[tgt_k]) for i in range(len(rows))]
                r_a = spearman_rank_corr(devs, yx)
                rho_all = round(float(r_a), 4) if r_a is not None else None
                if len(ov_ex) >= 3:
                    r_oe = spearman_rank_corr([devs[i] for i in ov_ex], [yx[i] for i in ov_ex])
                    rho_ov_ex = round(float(r_oe), 4) if r_oe is not None else None
                if len(ov_2d) >= 3:
                    r_o2 = spearman_rank_corr([devs[i] for i in ov_2d], [yx[i] for i in ov_2d])
                    rho_ov_2d = round(float(r_o2), 4) if r_o2 is not None else None
            out["models"].setdefault(pm_name, {})[tgt_k] = {
                "mean_l1_exact": round(sum(l1_ex) / len(l1_ex), 4),
                "mean_l1_2dp": round(sum(l1_2d) / len(l1_2d), 4),
                "copy_exact_le_0025": len(rows) - len(ov_ex),
                "copy_2dp_le_0025": len(rows) - len(ov_2d),
                "n_override_exact": len(ov_ex),
                "override_wins_exact": sum(1 for i in ov_ex if rr_l[i] < rr_ex[i]),
                "n_override_2dp": len(ov_2d),
                "override_wins_2dp": sum(1 for i in ov_2d if rr_l[i] < rr_2d[i]),
                "delta_rps_exact": round((sum(rr_l) - sum(rr_ex)) / len(rows), 5),
                "delta_rps_vs_2dp": round((sum(rr_l) - sum(rr_2d)) / len(rows), 5),
                "dm_p_exact": round(diebold_mariano_test(rr_l, rr_ex)["p_two_sided"], 4),
                "dm_p_vs_2dp": round(diebold_mariano_test(rr_l, rr_2d)["p_two_sided"], 4),
                "boot_p_better_exact": round(paired_session_bootstrap(sess, rr_l, rr_ex)["prob_a_better"], 4),
                "rho_all": rho_all,
                "rho_override_exact": rho_ov_ex,
                "rho_override_2dp": rho_ov_2d,
            }
    return out


def _release_window_subgroups(rows: list[dict], tbl: dict[str, dict], tkey: str, bkey: str) -> dict[str, Any]:
    pre_idxs = [i for i, r in enumerate(rows) if r["session"] < "2026-11-01"]
    nov_idxs = [i for i, r in enumerate(rows) if r["session"] >= "2026-11-01"]
    yb = [r[bkey] for r in rows]
    yx = [float(r[tkey]) for r in rows]
    out: dict[str, Any] = {}
    for nm, sc in tbl.items():
        rec: dict[str, Any] = {}
        for wname, idxs in (("pre_nov_2026", pre_idxs), ("nov_2026", nov_idxs)):
            if len(idxs) < 5:
                rec[wname] = {"n": len(idxs), "spearman": None, "rps": None}
            else:
                sp = spearman_rank_corr([sc["locs"][i] for i in idxs], [yx[i] for i in idxs])
                rps = ranked_probability_score([yb[i] for i in idxs], [sc["probs"][i] for i in idxs], MOVE_BUCKETS)
                rec[wname] = {"n": len(idxs), "spearman": round(float(sp), 4) if sp is not None else None, "rps": round(float(rps), 5)}
        out[nm] = rec
    return out


async def main_async(args: argparse.Namespace) -> None:
    if not args.confirm_sealed_test or not args.confirm_vendor_terms:
        raise SystemExit("Blocked: pass BOTH --confirm-sealed-test and --confirm-vendor-terms to run sealed test eval.")
    if OUT_PATH.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing {OUT_PATH}; pass --overwrite only if intended.")

    bundle = load_macro_v3_split("dev_2024_2025", "v3", also_eval_val2026=True)
    spy_th = bundle["thresholds"]["spy_gap"]
    tlt_th = bundle["thresholds"]["tlt_gap"]
    vol_th = bundle["thresholds"]["day_vol"]
    centroids = bundle["centroids"]

    past_2022, past_2025, past_2026_05 = _load_past_pools()
    test_rows, raw_test_n = _load_and_retag_sealed_test(spy_th, tlt_th, vol_th)
    pre_nov_n = sum(1 for r in test_rows if r["session"] < "2026-11-01")
    nov_plus_n = sum(1 for r in test_rows if r["session"] >= "2026-11-01")
    print(f"[sealed-test] loaded n={len(test_rows)} (raw={raw_test_n}) pre_nov={pre_nov_n} nov_plus={nov_plus_n}", flush=True)

    spy_tbl, tlt_tbl, vol_tbl, bayes_lines, placebo = _fit_econ_and_bayes_prompts(
        test_rows, past_2022, past_2025, past_2026_05, spy_th, tlt_th, vol_th
    )
    prompt_sets = _build_prompt_sets(test_rows, bayes_lines)
    total_est_cost, per_run_cost = _estimate_slate_costs(prompt_sets, args.max_tokens)

    overrides = parse_checkpoint_overrides(args.checkpoint)
    resolved_paths = {spec["name"]: resolve_tinker_path(spec, overrides) for spec in FROZEN_SLATE}

    meta: dict[str, dict[str, Any]] = {}
    prob_models: list[str] = []
    for spec in FROZEN_SLATE:
        nm = spec["name"]
        rows_pm = prompt_sets[spec["prompt_mode"]]
        tinker_path = resolved_paths[nm]
        if spec["kind"] == "probs":
            prob_models.append(nm)
            res = await _eval_probs_run(spec, tinker_path, rows_pm, max_tokens=args.max_tokens, concurrency=args.concurrency)
            ps, pt, vp = res["probs_spy"], res["probs_tlt"], res["probs_vol"]
            cs = [_prob_to_call_bucket(p) for p in ps]
            ct = [_prob_to_call_bucket(p) for p in pt]
            ls = [expected_from_probs(p, centroids["spy_gap"]) for p in ps]
            lt = [expected_from_probs(p, centroids["tlt_gap"]) for p in pt]
            spy_tbl[nm] = _score_move(test_rows, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", spy_tbl["null_emp"]["locs"])
            tlt_tbl[nm] = _score_move(test_rows, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", tlt_tbl["null_emp"]["locs"])
            vol_tbl[nm] = _score_vol(test_rows, vp)
            meta[nm] = {
                "role": spec["role"],
                "kind": "probs",
                "model_id": spec["model_id"],
                "tinker_path": tinker_path,
                "prompt_mode": spec["prompt_mode"],
                "parse_fail_rate": res["parse_fail_rate"],
                "completion_tokens": res["completion_tokens"],
                "thinking_tokens": res["thinking_tokens"],
                "wall_s": res["wall_s"],
                "est_cost_usd_uncached": per_run_cost[nm],
            }
        else:
            sum_obj = json.loads((RUNS_DIR / spec["summary_dir"] / "summary.json").read_text())
            temps = sum_obj["es_temps"]
            entries, wall = await evaluate_split_with_logprobs(
                tinker_path or spec["model_id"],
                spec["model_id"],
                rows_pm,
                run_name=f"sealed_test_{nm}",
                split_tag="test_2026_h2",
                append_zs_suffix=False,
                compute_lp=True,
                sample_greedy=True,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
            fail_rate = round(sum(1 for e in entries if not e.get("parsed_ok")) / len(entries), 4)
            ctoks = sum(int(e.get("completion_tokens", 0)) for e in entries)
            ttoks = sum(int(e.get("thinking_tokens", 0)) for e in entries)
            for suffix, t_use in (("", {"spy_gap": 1.0, "tlt_gap": 1.0, "day_vol": 1.0}), ("[Tcal]", temps)):
                lbl = f"{nm}{suffix}"
                (ps, cs, ls), (pt, ct, lt), pv = _entries_to_probs(entries, t_use, centroids)
                spy_tbl[lbl] = _score_move(test_rows, ps, cs, ls, "spy_gap_excess", "spy_gap_bucket", spy_tbl["null_emp"]["locs"])
                tlt_tbl[lbl] = _score_move(test_rows, pt, ct, lt, "tlt_gap_excess", "tlt_gap_bucket", tlt_tbl["null_emp"]["locs"])
                vol_tbl[lbl] = _score_vol(test_rows, pv)
            meta[nm] = {
                "role": spec["role"],
                "kind": "logprobs",
                "model_id": spec["model_id"],
                "tinker_path": tinker_path,
                "prompt_mode": spec["prompt_mode"],
                "frozen_es_temps": temps,
                "parse_fail_rate": fail_rate,
                "completion_tokens": ctoks,
                "thinking_tokens": ttoks,
                "wall_s": wall,
                "est_cost_usd_uncached": per_run_cost[nm],
            }

    sess = [r["session"] for r in test_rows]
    yx_spy = [float(r["spy_gap_excess"]) for r in test_rows]
    yx_tlt = [float(r["tlt_gap_excess"]) for r in test_rows]
    paired: dict[str, dict[str, Any]] = {"spy_gap": {}, "tlt_gap": {}, "day_vol": {}}
    for tgt_k, tbl, yx, ref_nm in (
        ("spy_gap", spy_tbl, yx_spy, "bayes_hier_gls_2026_05"),
        ("tlt_gap", tlt_tbl, yx_tlt, "bayes_hier_gls_2026_05"),
    ):
        nul, ref = tbl["null_emp"], tbl[ref_nm]
        for nm, sc in tbl.items():
            if nm == "null_emp":
                continue
            rec: dict[str, Any] = {
                "vs_null_cw_p": round(clark_west_test(yx, sc["locs"], nul["locs"])["p_one_sided"], 4),
                "vs_null_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], nul["row_rps"])["p_two_sided"], 4),
            }
            if nm != ref_nm:
                rec.update(
                    {
                        "vs_bayes_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], ref["row_rps"])["p_two_sided"], 4),
                        "vs_bayes_dm_nll_p": round(diebold_mariano_test(sc["row_nll"], ref["row_nll"])["p_two_sided"], 4),
                        "vs_bayes_boot_p_better": round(paired_session_bootstrap(sess, sc["row_rps"], ref["row_rps"])["prob_a_better"], 4),
                    }
                )
            paired[tgt_k][nm] = rec

    vref = vol_tbl["har_vix_2026_05"]
    for nm, sc in vol_tbl.items():
        if nm == "har_vix_2026_05":
            continue
        paired["day_vol"][nm] = {
            "vs_har_dm_rps_p": round(diebold_mariano_test(sc["row_rps"], vref["row_rps"])["p_two_sided"], 4),
            "vs_har_boot_p_better": round(paired_session_bootstrap(sess, sc["row_rps"], vref["row_rps"])["prob_a_better"], 4),
        }

    prior_audit = _compute_prior_audit(test_rows, spy_tbl, tlt_tbl, vol_tbl, prob_models, centroids)
    subgroup_counts = {
        "inflation": sum(1 for r in test_rows if r["primary_family"] == "inflation"),
        "labor": sum(1 for r in test_rows if r["primary_family"] == "labor"),
        "growth_activity": sum(1 for r in test_rows if r["primary_family"] == "growth_activity"),
        "prior_CPI>=3.0%": sum(1 for r in test_rows if (r["features"].get("prior_cpi_yoy") or 0.0) >= 3.0),
        "corr_60d>0": sum(1 for r in test_rows if (r["features"].get("spy_tlt_corr_60d") or 0.0) > 0.0),
    }
    sub_spy = {nm: _subgroups(test_rows, sc, "spy_gap_excess", "spy_gap_bucket") for nm, sc in spy_tbl.items()}
    sub_tlt = {nm: _subgroups(test_rows, sc, "tlt_gap_excess", "tlt_gap_bucket") for nm, sc in tlt_tbl.items()}
    rel_spy = _release_window_subgroups(test_rows, spy_tbl, "spy_gap_excess", "spy_gap_bucket")
    rel_tlt = _release_window_subgroups(test_rows, tlt_tbl, "tlt_gap_excess", "tlt_gap_bucket")

    report = {
        "test_set_status": "EVALUATED_ONCE_FROZEN (data/labels_macro_v3/test.jsonl frozen; v1/v2 tests remain SEALED)",
        "split_counts": {
            "train_inner_n": len(past_2022),
            "pre_2026_n": len(past_2025),
            "past_2026_05_n": len(past_2026_05),
            "test_raw_n": raw_test_n,
            "test_has_surprise_n": len(test_rows),
            "pre_nov_2026_n": pre_nov_n,
            "nov_plus_2026_n": nov_plus_n,
        },
        "subgroup_counts": subgroup_counts,
        "lineage_sha256": bundle["lineage_sha256"] | {"test_jsonl": file_sha256(V3_DIR / "test.jsonl")},
        "thresholds": bundle["thresholds"],
        "centroids": centroids,
        "leak_audit": {pm: 0 for pm in ("v3_nodate", "v3_zonly", "v3_bayes_nodate", "v3_bayes_zonly")},
        "estimated_cost_usd_uncached": total_est_cost,
        "cost_breakdown_by_run": per_run_cost,
        "model_meta": meta,
        "metrics": {"spy_gap": _strip(spy_tbl), "tlt_gap": _strip(tlt_tbl), "day_vol": _strip(vol_tbl)},
        "placebo_spy_o2c": placebo,
        "paired_tests": paired,
        "prior_copy_audit": prior_audit,
        "subgroups_spy": sub_spy,
        "subgroups_tlt": sub_tlt,
        "release_window_subgroups": {"spy_gap": rel_spy, "tlt_gap": rel_tlt},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== SEALED TEST (n={len(test_rows)}) | est_uncached=${total_est_cost:.4f} ===")
    for title, key, pkey in (("SPY_GAP", "spy_gap", "spy_gap"), ("TLT_GAP", "tlt_gap", "tlt_gap")):
        print(f"\n--- {title} (sorted by RPS) ---")
        print(f"{'model':<36} {'spear':>6} {'R2_CT':>7} {'RPS':>7} {'NLL':>6} {'Brier':>6} {'dir_nf':>7} {'CW_0':>6} {'DM_b':>6} {'P>b':>5}")
        for mn, sc in sorted(report["metrics"][key].items(), key=lambda kv: kv[1]["rps"]):
            pr = paired[pkey].get(mn, {})
            sp_s = f"{sc['spearman']:+6.3f}" if sc["spearman"] is not None else "   n/a"
            dn_s = f"{sc['dir_nf']*100:6.1f}%" if sc["dir_nf"] is not None else "    n/a"
            cw_s = f"{pr['vs_null_cw_p']:6.3f}" if "vs_null_cw_p" in pr else "     -"
            dm_s = f"{pr['vs_bayes_dm_rps_p']:6.3f}" if "vs_bayes_dm_rps_p" in pr else "   ref"
            pb_s = f"{pr['vs_bayes_boot_p_better']:5.2f}" if "vs_bayes_boot_p_better" in pr else "    -"
            print(f"{mn:<36} {sp_s} {sc['r2_ct']*100:+6.2f}% {sc['rps']:7.5f} {sc['nll']:6.3f} {sc['brier']:6.3f} {dn_s} {cw_s} {dm_s} {pb_s}")
    print("\n--- DAY_VOL (sorted by RPS) ---")
    print(f"{'model':<36} {'acc':>6} {'mF1':>6} {'RPS':>7} {'NLL':>6} {'DM_h':>6} {'P>h':>5} {'mono':>5}")
    for mn, sc in sorted(report["metrics"]["day_vol"].items(), key=lambda kv: kv[1]["rps"]):
        pr = paired["day_vol"].get(mn, {})
        dm_s = f"{pr['vs_har_dm_rps_p']:6.3f}" if "vs_har_dm_rps_p" in pr else "   ref"
        pb_s = f"{pr['vs_har_boot_p_better']:5.2f}" if "vs_har_boot_p_better" in pr else "    -"
        mo = "  yes" if sc["monotone"] is True else ("   no" if sc["monotone"] is False else "  n/a")
        print(f"{mn:<36} {sc['accuracy']*100:5.1f}% {sc['macro_f1']:6.3f} {sc['rps']:7.5f} {sc['nll']:6.3f} {dm_s} {pb_s} {mo}")
    print(f"\nPlacebo SPY o2c: {json.dumps(placebo)}")
    print(f"Saved: {OUT_PATH}")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
