"""Offline Bayesian and opt-in Tinker CLI demo for FinancialJuice macro headlines."""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from news_impact.audit import PROB_RL_SUFFIX, format_masked_prompt, parse_prob_rl_response
from news_impact.bayes import BayesianHarVixVolModel, BayesianMacroModel
from news_impact.dataset import FAMILY_PRIORITY, MOVE_BUCKETS, V3_DIR, VOL_BUCKETS, classify_macro_family, economic_sign, fit_move_thresholds, fit_vol_thresholds, load_jsonl, normalize_event_name
from news_impact.metrics import expected_from_probs, fit_bucket_centroids
from news_impact.rl_train import assistant_text_prefix_ids, make_renderer, retry_rpc

_NUM, _UNIT = r"[+-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", r"%|[KMBTkmbt]"
FJ_LINE_RE = re.compile(
    rf"^\s*(?:U\.?S\.?\s+)?(?P<event>.+?)\s+Actual\s*:?\s*(?P<actual>{_NUM})\s*(?P<a_unit>{_UNIT})?\s*\(\s*(?:(?:Forecast|Est(?:imate)?|Consensus|Exp(?:ected)?)\s*:?\s*(?P<forecast>{_NUM}|-)\s*(?P<f_unit>{_UNIT})?)?(?:\s*,?\s*Previous\s*:?\s*(?P<previous>{_NUM}|-)\s*(?P<p_unit>{_UNIT})?)?(?:\s*,\s*Revised(?:\s+(?P<rev_prep>from|to))?\s*:?\s*(?P<revised>{_NUM}|-)\s*(?P<r_unit>{_UNIT})?)?[^)]*\)",
    re.IGNORECASE,
)
FJ_SERIES_ALIASES: dict[str, str] = {
    "cpi yoy": "Inflation Rate YoY", "cpi mom": "Inflation Rate MoM", "core cpi yoy": "Core Inflation Rate YoY", "core cpi mom": "Core Inflation Rate MoM",
    "ppi yoy": "PPI YoY", "ppi mom": "Producer Price Index MoM", "producer price index mom": "Producer Price Index MoM", "core ppi yoy": "Core PPI YoY", "core ppi mom": "Core PPI MoM",
    "pce price index yoy": "PCE Price Index YoY", "pce price index mom": "PCE Price Index MoM", "core pce price index yoy": "Core PCE Price Index YoY", "core pce price index mom": "Core PCE Price Index MoM", "core pce yoy": "Core PCE Price Index YoY", "core pce mom": "Core PCE Price Index MoM",
    "nonfarm payrolls": "Non Farm Payrolls", "non-farm payrolls": "Non Farm Payrolls", "non farm payrolls": "Non Farm Payrolls", "private nonfarm payrolls": "Nonfarm Payrolls Private", "private payrolls": "Nonfarm Payrolls Private",
    "unemployment rate": "Unemployment Rate", "average hourly earnings mom": "Average Hourly Earnings MoM", "average hourly earnings yoy": "Average Hourly Earnings YoY",
    "initial jobless claims": "Initial Jobless Claims", "continuing jobless claims": "Continuing Jobless Claims", "adp employment change": "ADP Employment Change",
    "retail sales mom": "Retail Sales MoM", "core retail sales mom": "Retail Sales Ex Autos MoM", "retail sales control group mom": "Retail Sales Control Group MoM",
    "durable goods orders mom": "Durable Goods Orders MoM", "durable goods ex transport mom": "Durable Goods Orders Ex Transp MoM", "durable goods orders ex transportation mom": "Durable Goods Orders Ex Transp MoM", "core durable goods orders mom": "Durable Goods Orders Ex Transp MoM",
    "personal income mom": "Personal Income MoM", "personal spending mom": "Personal Spending MoM", "trade balance": "Balance of Trade", "balance of trade": "Balance of Trade", "goods trade balance": "Goods Trade Balance",
    "gdp qoq": "GDP Growth Rate QoQ", "gdp growth rate qoq": "GDP Growth Rate QoQ", "gdp price index qoq": "GDP Price Index QoQ",
    "housing starts": "Housing Starts", "housing starts mom": "Housing Starts MoM", "building permits": "Building Permits", "building permits mom": "Building Permits MoM",
    "philadelphia fed manufacturing index": "Philadelphia Fed Manufacturing Index", "philly fed manufacturing index": "Philadelphia Fed Manufacturing Index", "ny empire state manufacturing index": "NY Empire State Manufacturing Index",
}
UNIT_SCALE = {"k": 1.0, "m": 1000.0, "b": 1_000_000.0, "t": 1_000_000_000.0}


def _convert_scale_unit(val: float | None, from_u: str | None, to_u: str | None) -> float | None:
    if val is None or not from_u or not to_u:
        return val
    fu, tu = from_u.lower(), to_u.lower()
    return val * (UNIT_SCALE[fu] / UNIT_SCALE[tu]) if fu != tu and fu in UNIT_SCALE and tu in UNIT_SCALE else val


def canonicalize_fj_event(raw_event: str) -> str:
    s = re.sub(r"^\s*(?:US|U\.S\.)\s+", "", raw_event.strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s*\((?:Prelim|Final|Adv|Advance|Flash|Rev|Revised)\)\s*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", normalize_event_name(s)).strip(" :-")
    return FJ_SERIES_ALIASES.get(s.lower(), s)


def align_unit_values(act: float, au: str | None, est: float | None, eu: str | None, prev: float | None, pu: str | None, rev: float | None = None, ru: str | None = None) -> tuple[float, float | None, float | None, float | None, str | None]:
    present = [u.lower() for v, u in ((act, au), (est, eu), (prev, pu), (rev, ru)) if v is not None and u and u.lower() in UNIT_SCALE]
    if not present:
        return act, est, prev, rev, au or eu or pu or ru
    target = min(set(present), key=lambda k: UNIT_SCALE[k]).upper()
    return float(_convert_scale_unit(act, au or target, target)), _convert_scale_unit(est, eu or target, target), _convert_scale_unit(prev, pu or target, target), _convert_scale_unit(rev, ru or target, target), target


def parse_financialjuice_line(line: str) -> dict[str, Any] | None:
    m = FJ_LINE_RE.match(re.sub(r"\s+", " ", (line or "").strip()))
    if not m or (m.group("forecast") is None and m.group("previous") is None):
        return None
    def _pu(ns: str | None, us: str | None, ref: str | None) -> tuple[float | None, str | None]:
        return (None, ref) if (not ns or ns.strip() == "-") else (float(ns.replace(",", "").replace("$", "")), us.upper() if us else ref)
    a_val, a_u = _pu(m.group("actual"), m.group("a_unit"), None)
    f_val, f_u = _pu(m.group("forecast"), m.group("f_unit"), a_u)
    p_val, p_u = _pu(m.group("previous"), m.group("p_unit"), a_u or f_u)
    r_val, r_u = _pu(m.group("revised"), m.group("r_unit"), p_u or a_u)
    if a_val is None:
        return None
    a_val, f_val, p_val, r_val, unit = align_unit_values(a_val, a_u, f_val, f_u, p_val, p_u, r_val, r_u)
    rp = (m.group("rev_prep") or "").lower()
    prev_eff = (p_val if rp == "from" else r_val) if r_val is not None else p_val
    ek = canonicalize_fj_event(m.group("event"))
    return {"event": m.group("event").strip(), "event_key": ek, "impact": "High", "family": classify_macro_family(ek), "economic_sign": economic_sign(ek), "actual": a_val, "estimate": f_val, "previous": prev_eff, "unit": unit, "surprise": (a_val - f_val) if f_val is not None else None}


def load_hist_stats(train_rows: list[dict], cutoff_session: str = "2026-06-01") -> tuple[dict[str, tuple[float, float, int]], dict[str, str | None]]:
    raw_by_ek: dict[str, list[tuple[float, str | None]]] = {}
    for r in train_rows:
        if r.get("session", "") >= cutoff_session:
            continue
        for it in r.get("items", []):
            if it.get("event_key") and it.get("surprise") is not None and math.isfinite(float(it["surprise"])):
                raw_by_ek.setdefault(it["event_key"], []).append((float(it["surprise"]), str(it["unit"]).upper() if it.get("unit") else None))
    stats, units = {}, {}
    for ek, pairs in raw_by_ek.items():
        uc = Counter(u for _, u in pairs if u and u.lower() in UNIT_SCALE)
        modal_u = uc.most_common(1)[0][0] if uc else (Counter(u for _, u in pairs if u).most_common(1)[0][0] if any(u for _, u in pairs) else None)
        vals = [float(_convert_scale_unit(s, u, modal_u)) if (modal_u and modal_u.lower() in UNIT_SCALE and u and u.lower() in UNIT_SCALE) else s for s, u in pairs]
        units[ek] = modal_u
        if len(vals) >= 6 and (sd := statistics.stdev(vals)) > 1e-12:
            stats[ek] = (statistics.fmean(vals), sd, len(vals))
    return stats, units


def build_demo_row(events: list[dict[str, Any]], args: argparse.Namespace, hist_stats: tuple[dict, dict]) -> dict[str, Any]:
    surp_stats, unit_map = hist_stats
    enriched = []
    for ev in events:
        e = dict(ev)
        tu, su = unit_map.get(e["event_key"]), e.get("unit")
        if tu and su and tu.lower() in UNIT_SCALE and su.lower() in UNIT_SCALE and tu.lower() != su.lower():
            for k in ("actual", "estimate", "previous", "surprise"):
                e[k] = _convert_scale_unit(e.get(k), su, tu)
            e["unit"] = tu.upper()
        st = surp_stats.get(e["event_key"])
        e["surprise_z"] = max(-5.0, min(5.0, (float(e["surprise"]) - st[0]) / st[1])) if (e.get("surprise") is not None and st) else None
        enriched.append(e)
    def _fz(fam: str) -> float:
        items = [(float(x["economic_sign"]) * float(x["surprise_z"]), 1.0) for x in enriched if x["family"] == fam and x["surprise_z"] is not None]
        return sum(v * w for v, w in items) / sum(w for _, w in items) if items else 0.0
    az = [abs(float(x["surprise_z"])) for x in enriched if x["surprise_z"] is not None]
    fams = {x["family"] for x in enriched}
    pfam = next((f for f in FAMILY_PRIORITY if f in fams), enriched[0]["family"])
    return {
        "session": "demo", "primary_family": pfam, "items": enriched,
        "features": {
            "et_clock": "08:30", "weekday": "Fri", "inf_z": _fz("inflation"), "lab_z": _fz("labor"), "gro_z": _fz("growth_activity"), "hou_z": _fz("housing"),
            "max_abs_z": max(az) if az else 0.0, "bundle_count": len(enriched), "vix_close": args.vix,
            "vix_daily_sigma": args.vix / (100.0 * math.sqrt(252.0)), "tlt_rv_20d": args.tlt_rv_20d, "vvix_close": args.vvix, "vix_chg_5d": 0.0,
            "tnx_close": args.tnx, "tnx_chg_20d_bps": 0.0, "spy_tlt_corr_60d": args.corr60d, "prior_cpi_yoy": args.prior_cpi,
            "spy_ret_1d": args.spy_ret_1d, "spy_gk_rv_1d": args.gk_1d, "spy_gk_rv_5d": args.gk_5d, "spy_gk_rv_20d": args.gk_20d,
        },
    }


def score_offline(row: dict[str, Any], train_rows: list[dict]) -> dict[str, Any]:
    spy_th, tlt_th, vol_th = fit_move_thresholds([float(r["spy_gap_excess"]) for r in train_rows]), fit_move_thresholds([float(r["tlt_gap_excess"]) for r in train_rows]), fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in train_rows])
    ms = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(train_rows, "spy_gap_excess", "vix_daily_sigma")
    mt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(train_rows, "tlt_gap_excess", "tlt_rv_20d")
    mv = BayesianHarVixVolModel(mode="har_vix").fit(train_rows, "spy_day_gk_rv")
    sd, sp = ms.predict_dist([row])[0], ms.predict_buckets([row], spy_th)[0][0]
    td, tp = mt.predict_dist([row])[0], mt.predict_buckets([row], tlt_th)[0][0]
    vp = mv.predict([row], vol_th)["probs"][0]
    lines = [
        f"Causal Bayesian econ prior (SPY gap): loc={sd[1]:+0.5f}, scale={sd[2]:0.5f}, P(db/d/f/u/ub)={sp['down_big']:.2f}/{sp['down']:.2f}/{sp['flat']:.2f}/{sp['up']:.2f}/{sp['up_big']:.2f}",
        f"Causal Bayesian econ prior (TLT gap): loc={td[1]:+0.5f}, scale={td[2]:0.5f}, P(db/d/f/u/ub)={tp['down_big']:.2f}/{tp['down']:.2f}/{tp['flat']:.2f}/{tp['up']:.2f}/{tp['up_big']:.2f}",
        f"Causal Bayesian HAR-VIX prior (day vol): P(low/mid/high)={vp['low']:.2f}/{vp['mid']:.2f}/{vp['high']:.2f}",
    ]
    cents = {"spy_gap": fit_bucket_centroids(train_rows, "spy_gap_bucket", "spy_gap_excess"), "tlt_gap": fit_bucket_centroids(train_rows, "tlt_gap_bucket", "tlt_gap_excess")}
    return {"train_n": len(train_rows), "spy_gap_probs": sp, "tlt_gap_probs": tp, "day_vol_probs": vp, "spy_loc_bps": sd[1] * 1e4, "tlt_loc_bps": td[1] * 1e4, "lines": lines, "centroids": cents}


async def score_row_tinker_probs(row: dict[str, Any], model_or_path: str, base_model_id: str, centroids: dict, bayes_lines: list[str] | None = None) -> dict[str, Any]:
    import tinker
    from tml_renderers import chat, tinker as tml_tinker
    renderer, family = make_renderer(base_model_id)
    prompt = format_masked_prompt(row, bayes_lines=bayes_lines) + PROB_RL_SUFFIX
    spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})])
    s_in = tinker.ModelInput.from_ints(assistant_text_prefix_ids(renderer, family, tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()))
    sc = tinker.ServiceClient()
    sampler = await (sc.create_sampling_client(model_path=model_or_path) if model_or_path.startswith("tinker://") else sc.create_sampling_client(base_model=model_or_path))
    stop = renderer.stop()
    res = await retry_rpc(lambda: sampler.sample(prompt=s_in, num_samples=1, sampling_params=tinker.types.SamplingParams(max_tokens=96, temperature=0, stop=stop if isinstance(stop, list) else None)))
    parsed = parse_prob_rl_response(renderer.tokenizer.decode(res.sequences[0].tokens))
    if parsed is None:
        raise RuntimeError("Invalid 3-line probability vector output.")
    return {"spy_gap_probs": parsed["spy"], "tlt_gap_probs": parsed["tlt"], "day_vol_probs": parsed["vol"], "spy_ev_bps": expected_from_probs(parsed["spy"], centroids["spy_gap"]) * 1e4, "tlt_ev_bps": expected_from_probs(parsed["tlt"], centroids["tlt_gap"]) * 1e4}


def main() -> None:
    ap = argparse.ArgumentParser(description="Score FinancialJuice macro headlines offline or via opt-in Tinker checkpoint.")
    ap.add_argument("--line", action="append", required=True, help="FinancialJuice headline (repeatable).")
    for name, dval in (("vix", 16.0), ("tnx", 4.2), ("corr60d", 0.2), ("prior-cpi", 2.6), ("vvix", 92.0), ("spy-ret-1d", 0.0), ("gk-1d", 0.006), ("gk-5d", 0.006), ("gk-20d", 0.006), ("tlt-rv-20d", 0.0085)):
        ap.add_argument(f"--{name}", type=float, default=dval)
    ap.add_argument("--tinker-path", default="")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    ap.add_argument("--include-bayes-prior", action="store_true")
    ap.add_argument("--confirm-vendor-terms", action="store_true")
    args = ap.parse_args()
    events = [ev for ln in args.line if (ev := parse_financialjuice_line(ln)) is not None]
    if not events:
        raise SystemExit("No parseable FinancialJuice headlines supplied.")
    train_rows = [r for r in (load_jsonl(V3_DIR / "train.jsonl") + load_jsonl(V3_DIR / "val.jsonl")) if not r.get("burn_in")]
    row = build_demo_row(events, args, load_hist_stats(train_rows))
    off = score_offline(row, train_rows)
    for it in row["items"]:
        print(f"Event: {it['event_key']} ({it['family']}) | actual={it['actual']} est={it['estimate']} unit={it['unit']} | z={it['surprise_z']}")
    print(f"Offline Bayesian (n={off['train_n']}): SPY loc={off['spy_loc_bps']:+.1f}bps {[round(off['spy_gap_probs'][b], 3) for b in MOVE_BUCKETS]} (sum={sum(off['spy_gap_probs'].values()):.3f})")
    print(f"Offline Bayesian (n={off['train_n']}): TLT loc={off['tlt_loc_bps']:+.1f}bps {[round(off['tlt_gap_probs'][b], 3) for b in MOVE_BUCKETS]} (sum={sum(off['tlt_gap_probs'].values()):.3f})")
    print(f"Offline HAR-VIX day vol: {[round(off['day_vol_probs'][v], 3) for v in VOL_BUCKETS]} (sum={sum(off['day_vol_probs'].values()):.3f})")
    if args.tinker_path:
        if not args.confirm_vendor_terms:
            raise SystemExit("Pass --confirm-vendor-terms to allow live Tinker inference.")
        live = asyncio.run(score_row_tinker_probs(row, args.tinker_path, args.model, off["centroids"], off["lines"] if args.include_bayes_prior else None))
        print(f"Tinker ({args.tinker_path}): SPY ev={live['spy_ev_bps']:+.1f}bps {[round(live['spy_gap_probs'][b], 3) for b in MOVE_BUCKETS]}")


if __name__ == "__main__":
    main()
