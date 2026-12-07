"""CLI demo for US macro release parsing (incl. FinancialJuice RSS format) and signal scoring.

Research signal only. Not an auto-trader and not investment advice.
Supports:
  - Direct line input (`--line "US CPI YoY (Oct) Actual 2.6% (Forecast 2.6%, Previous 2.4%)"`)
  - Optional FinancialJuice RSS XML file (`--rss-file`) or live URL (`--rss-url`, explicit opt-in)
  - Causal historical surprise z-score standardization against local `data/labels_macro_v3/train.jsonl`
  - Bayesian Student-t hierarchical econometric forecast (offline, zero API cost)
  - Optional live Tinker checkpoint scoring (`--tinker-path` + `--model` + `--confirm-vendor-terms`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from news_impact.audit_v3 import (  # noqa: E402
    assistant_text_prefix_ids,
    encode_text_tokens,
    end_of_message_token_id,
    format_nodate_user_text,
    make_renderer,
)
from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS  # noqa: E402
from news_impact.bayes_macro import BayesianHarVixVolModel, BayesianMacroModel  # noqa: E402
from news_impact.labels import direction_from_bucket, fit_move_thresholds, fit_vol_thresholds, normalize_event_name  # noqa: E402
from news_impact.macro_v3 import FAMILY_PRIORITY, classify_macro_family, economic_sign  # noqa: E402
from news_impact.post_train_v3 import PROB_RL_SUFFIX, parse_prob_rl_response  # noqa: E402
from news_impact.stats_eval import expected_from_probs, fit_bucket_centroids, softmax_from_logprobs  # noqa: E402
from news_impact.train_macro_v3 import V3_DIR, ZERO_SHOT_SUFFIX, _inject_bayes_lines  # noqa: E402
from news_impact.train_sft import _retry_rpc  # noqa: E402

_NUM_PAT = r"[+-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_UNIT_PAT = r"%|[KMBTkmbt]"

# Matches FinancialJuice RSS headlines such as:
#   "US CPI YoY Actual 3.1% (Forecast 2.9%, Previous 3.4%)"
#   "US CPI YoY Actual: 2.9% (Forecast: 2.7%, Previous: 2.6%)"
#   "US Nonfarm Payrolls (Nov) Actual 227K (Forecast 200K, Previous 12K, Revised 36K)"
#   "US Nonfarm Payrolls (Nov) Actual 227K (Forecast 200K, Previous 36K, Revised from 12K)"
#   "US Nonfarm Payrolls Actual 1,250K (Forecast 900K, Previous 850K)"
#   "US Trade Balance Actual -$70.5B (Forecast -$72.0B, Previous -$68.1B)"
FJ_LINE_RE = re.compile(
    rf"^\s*(?:U\.?S\.?\s+)?(?P<event>.+?)\s+Actual\s*:?\s*(?P<actual>{_NUM_PAT})\s*(?P<a_unit>{_UNIT_PAT})?\s*"
    rf"\(\s*"
    rf"(?:(?:Forecast|Est(?:imate)?|Consensus|Exp(?:ected)?)\s*:?\s*(?P<forecast>{_NUM_PAT}|-)\s*(?P<f_unit>{_UNIT_PAT})?)?"
    rf"(?:\s*,?\s*Previous\s*:?\s*(?P<previous>{_NUM_PAT}|-)\s*(?P<p_unit>{_UNIT_PAT})?)?"
    rf"(?:\s*,\s*Revised(?:\s+(?P<rev_prep>from|to))?\s*:?\s*(?P<revised>{_NUM_PAT}|-)\s*(?P<r_unit>{_UNIT_PAT})?)?"
    rf"[^)]*\)",
    re.IGNORECASE,
)

# Canonical mapping from FinancialJuice short series names to FMP macro_v3 `event_key`s.
FJ_SERIES_ALIASES: dict[str, str] = {
    "cpi yoy": "Inflation Rate YoY",
    "cpi mom": "Inflation Rate MoM",
    "core cpi yoy": "Core Inflation Rate YoY",
    "core cpi mom": "Core Inflation Rate MoM",
    "ppi yoy": "PPI YoY",
    "ppi mom": "Producer Price Index MoM",
    "producer price index mom": "Producer Price Index MoM",
    "core ppi yoy": "Core PPI YoY",
    "core ppi mom": "Core PPI MoM",
    "pce price index yoy": "PCE Price Index YoY",
    "pce price index mom": "PCE Price Index MoM",
    "core pce price index yoy": "Core PCE Price Index YoY",
    "core pce price index mom": "Core PCE Price Index MoM",
    "core pce yoy": "Core PCE Price Index YoY",
    "core pce mom": "Core PCE Price Index MoM",
    "nonfarm payrolls": "Non Farm Payrolls",
    "non-farm payrolls": "Non Farm Payrolls",
    "non farm payrolls": "Non Farm Payrolls",
    "private nonfarm payrolls": "Nonfarm Payrolls Private",
    "private payrolls": "Nonfarm Payrolls Private",
    "unemployment rate": "Unemployment Rate",
    "average hourly earnings mom": "Average Hourly Earnings MoM",
    "average hourly earnings yoy": "Average Hourly Earnings YoY",
    "initial jobless claims": "Initial Jobless Claims",
    "continuing jobless claims": "Continuing Jobless Claims",
    "adp employment change": "ADP Employment Change",
    "retail sales mom": "Retail Sales MoM",
    "core retail sales mom": "Retail Sales Ex Autos MoM",
    "retail sales control group mom": "Retail Sales Control Group MoM",
    "durable goods orders mom": "Durable Goods Orders MoM",
    "durable goods ex transport mom": "Durable Goods Orders Ex Transp MoM",
    "durable goods orders ex transportation mom": "Durable Goods Orders Ex Transp MoM",
    "core durable goods orders mom": "Durable Goods Orders Ex Transp MoM",
    "personal income mom": "Personal Income MoM",
    "personal spending mom": "Personal Spending MoM",
    "trade balance": "Balance of Trade",
    "balance of trade": "Balance of Trade",
    "goods trade balance": "Goods Trade Balance",
    "gdp qoq": "GDP Growth Rate QoQ",
    "gdp growth rate qoq": "GDP Growth Rate QoQ",
    "gdp price index qoq": "GDP Price Index QoQ",
    "housing starts": "Housing Starts",
    "housing starts mom": "Housing Starts MoM",
    "building permits": "Building Permits",
    "building permits mom": "Building Permits MoM",
    "philadelphia fed manufacturing index": "Philadelphia Fed Manufacturing Index",
    "philly fed manufacturing index": "Philadelphia Fed Manufacturing Index",
    "ny empire state manufacturing index": "NY Empire State Manufacturing Index",
}

UNIT_SCALE = {"k": 1.0, "m": 1000.0, "b": 1_000_000.0, "t": 1_000_000_000.0}


def _convert_scale_unit(val: float | None, from_unit: str | None, to_unit: str | None) -> float | None:
    if val is None or not from_unit or not to_unit:
        return val
    fu, tu = from_unit.lower(), to_unit.lower()
    if fu == tu:
        return val
    if fu in UNIT_SCALE and tu in UNIT_SCALE:
        return val * (UNIT_SCALE[fu] / UNIT_SCALE[tu])
    return val


def canonicalize_fj_event(raw_event: str) -> str:
    """Normalize a FinancialJuice macro series name to FMP `event_key` convention."""
    s = re.sub(r"^\s*(?:US|U\.S\.)\s+", "", raw_event.strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s*\((?:Prelim|Final|Adv|Advance|Flash|Rev|Revised)\)\s*", " ", s, flags=re.IGNORECASE)
    s = normalize_event_name(s)
    s = re.sub(r"\s+", " ", s).strip(" :-")
    return FJ_SERIES_ALIASES.get(s.lower(), s)


def _parse_num_unit(num_s: str | None, unit_s: str | None, ref_unit: str | None) -> tuple[float | None, str | None]:
    if not num_s or num_s.strip() == "-":
        return None, ref_unit
    cleaned = num_s.replace(",", "").replace("$", "").strip()
    val = float(cleaned)
    u = unit_s.upper() if unit_s else ref_unit
    return val, u


def _align_unit_values(
    act: float,
    au: str | None,
    est: float | None,
    eu: str | None,
    prev: float | None,
    pu: str | None,
    rev: float | None = None,
    ru: str | None = None,
) -> tuple[float, float | None, float | None, float | None, str | None]:
    """Align K/M/B/T units across all four fields onto a shared scale (smallest scale unit when mixed)."""
    present = [
        u.lower()
        for v, u in ((act, au), (est, eu), (prev, pu), (rev, ru))
        if v is not None and u and u.lower() in UNIT_SCALE
    ]
    if not present:
        return act, est, prev, rev, au or eu or pu or ru
    uniq = set(present)
    if len(uniq) == 1:
        u_out = next(iter(uniq)).upper()
        return act, est, prev, rev, u_out
    # Pick the smallest present unit (e.g. K when mixing K and M) to keep exact ratios across all 4 fields.
    target = min(uniq, key=lambda k: UNIT_SCALE[k]).upper()
    return (
        float(_convert_scale_unit(act, au or target, target)),
        _convert_scale_unit(est, eu or target, target),
        _convert_scale_unit(prev, pu or target, target),
        _convert_scale_unit(rev, ru or target, target),
        target,
    )


def parse_financialjuice_line(line: str) -> dict[str, Any] | None:
    """Parse a single FinancialJuice-style macro headline into a structured release dict."""
    if not line or not line.strip():
        return None
    cleaned = re.sub(r"\s+", " ", line.strip())
    m = FJ_LINE_RE.match(cleaned)
    if not m:
        return None
    if m.group("forecast") is None and m.group("previous") is None:
        return None
    raw_ev = m.group("event").strip()
    a_val, a_u = _parse_num_unit(m.group("actual"), m.group("a_unit"), None)
    f_val, f_u = _parse_num_unit(m.group("forecast"), m.group("f_unit"), a_u)
    p_val, p_u = _parse_num_unit(m.group("previous"), m.group("p_unit"), a_u or f_u)
    r_val, r_u = _parse_num_unit(m.group("revised"), m.group("r_unit"), p_u or a_u)
    if a_val is None:
        return None
    a_val, f_val, p_val, r_val, unit = _align_unit_values(a_val, a_u, f_val, f_u, p_val, p_u, r_val, r_u)
    rev_prep = (m.group("rev_prep") or "").lower()
    if r_val is not None and rev_prep == "from":
        # "Previous 36K, Revised from 12K": 36K is already the revised prior; 12K is the unrevised prior.
        prev_eff, prev_unrev = p_val, r_val
    elif r_val is not None:
        # "Previous 12K, Revised [to] 36K": 36K is the revised prior; 12K is the unrevised prior.
        prev_eff, prev_unrev = r_val, p_val
    else:
        prev_eff, prev_unrev = p_val, p_val
    ek = canonicalize_fj_event(raw_ev)
    fam = classify_macro_family(ek)
    return {
        "event": raw_ev,
        "event_key": ek,
        "impact": "High",
        "family": fam,
        "economic_sign": economic_sign(ek),
        "actual": a_val,
        "estimate": f_val,
        "previous": prev_eff,
        "previous_unrevised": prev_unrev,
        "unit": unit,
        "surprise": (a_val - f_val) if f_val is not None else None,
    }


def parse_financialjuice_rss_xml(xml_text: str) -> list[dict[str, Any]]:
    """Extract all parseable US macro release items from a FinancialJuice RSS XML feed."""
    root = ET.fromstring(xml_text)
    parsed: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        if not title:
            continue
        # Only accept explicitly US-prefixed items in RSS feeds to avoid non-US macro prints.
        if not re.match(r"^(?:US|U\.S\.)\s+", title, flags=re.IGNORECASE):
            continue
        rec = parse_financialjuice_line(title)
        if rec is not None:
            rec["pub_date"] = pub_date
            parsed.append(rec)
    return parsed


def select_latest_rss_cluster(items: list[dict[str, Any]], window_seconds: int = 300) -> list[dict[str, Any]]:
    """Keep only items belonging to the most recent RSS release timestamp cluster (within window_seconds)."""
    if len(items) <= 1:
        return list(items)
    dated: list[tuple[float, dict[str, Any]]] = []
    for it in items:
        pd = str(it.get("pub_date") or "").strip()
        if not pd:
            continue
        try:
            dt = parsedate_to_datetime(pd)
            dated.append((dt.timestamp(), it))
        except (TypeError, ValueError):
            continue
    if not dated:
        return list(items)
    max_ts = max(ts for ts, _ in dated)
    return [it for ts, it in dated if max_ts - ts <= window_seconds]


def load_historical_surprise_stats_with_units(
    train_jsonl: Path = V3_DIR / "train.jsonl",
    cutoff_session: str = "2026-01-01",
) -> tuple[dict[str, tuple[float, float, int]], dict[str, str | None]]:
    """Compute strictly pre-cutoff unit-aligned (mean, std, n) and modal unit per `event_key`."""
    raw_by_ek: dict[str, list[tuple[float, str | None]]] = {}
    if not train_jsonl.exists():
        return {}, {}
    for ln in train_jsonl.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("session", "") >= cutoff_session:
            continue
        for it in r.get("items", []):
            s = it.get("surprise")
            ek = it.get("event_key")
            u = it.get("unit")
            if ek and s is not None and math.isfinite(float(s)):
                raw_by_ek.setdefault(ek, []).append((float(s), str(u).upper() if u else None))

    stats: dict[str, tuple[float, float, int]] = {}
    units: dict[str, str | None] = {}
    for ek, pairs in raw_by_ek.items():
        u_counts = Counter(u for _, u in pairs if u and u.lower() in UNIT_SCALE)
        modal_u: str | None = u_counts.most_common(1)[0][0] if u_counts else None
        if modal_u is None:
            non_null = Counter(u for _, u in pairs if u)
            modal_u = non_null.most_common(1)[0][0] if non_null else None
        vals: list[float] = []
        for s_val, u in pairs:
            if modal_u and modal_u.lower() in UNIT_SCALE and u and u.lower() in UNIT_SCALE:
                vals.append(float(_convert_scale_unit(s_val, u, modal_u)))
            else:
                vals.append(s_val)
        units[ek] = modal_u
        if len(vals) >= 6:
            sd = statistics.stdev(vals)
            if sd > 1e-12:
                stats[ek] = (statistics.fmean(vals), sd, len(vals))
    return stats, units


def load_historical_surprise_stats(
    train_jsonl: Path = V3_DIR / "train.jsonl",
    cutoff_session: str = "2026-01-01",
) -> dict[str, tuple[float, float, int]]:
    """Compute strictly pre-cutoff unit-aligned (mean, std, n) of raw surprises per `event_key`."""
    stats, _ = load_historical_surprise_stats_with_units(train_jsonl=train_jsonl, cutoff_session=cutoff_session)
    return stats


def build_demo_row(
    items: list[dict[str, Any]],
    surp_stats: dict[str, tuple[float, float, int]],
    *,
    unit_map: dict[str, str | None] | None = None,
    vix_close: float = 16.5,
    vix_pctile: float = 0.50,
    tnx_close: float = 4.25,
    tnx_chg_20d_bps: float = 0.0,
    spy_tlt_corr_60d: float = 0.25,
    prior_cpi_yoy: float = 2.7,
    spy_ret_1d: float = 0.0,
    spy_ret_20d: float = 0.01,
    spy_gk_rv_5d: float = 0.006,
    spy_gk_rv_20d: float = 0.006,
    et_clock: str = "08:30",
    weekday: str = "Wed",
) -> dict[str, Any]:
    """Assemble a macro_v3-compatible row dict from parsed release items + t-1 regime inputs."""
    enriched = []
    for it in items:
        e = dict(it)
        target_u = (unit_map or {}).get(e["event_key"])
        src_u = e.get("unit")
        if target_u and src_u and target_u.lower() in UNIT_SCALE and src_u.lower() in UNIT_SCALE and target_u.lower() != src_u.lower():
            e["actual"] = _convert_scale_unit(e.get("actual"), src_u, target_u)
            e["estimate"] = _convert_scale_unit(e.get("estimate"), src_u, target_u)
            e["previous"] = _convert_scale_unit(e.get("previous"), src_u, target_u)
            if e.get("previous_unrevised") is not None:
                e["previous_unrevised"] = _convert_scale_unit(e.get("previous_unrevised"), src_u, target_u)
            e["surprise"] = _convert_scale_unit(e.get("surprise"), src_u, target_u)
            e["unit"] = target_u.upper()
        surp = e.get("surprise")
        st = surp_stats.get(e["event_key"])
        if surp is not None and st is not None:
            z = (float(surp) - st[0]) / st[1]
            e["surprise_z"] = max(-5.0, min(5.0, z))
            e["hist_n"] = st[2]
        else:
            e["surprise_z"] = None
            e["hist_n"] = st[2] if st else 0
        enriched.append(e)

    def _fam_z(fam: str) -> float:
        num = 0.0
        den = 0.0
        for x in enriched:
            if x["family"] != fam or x["surprise_z"] is None:
                continue
            w = 1.0 if x.get("impact", "High") == "High" else 0.5
            num += w * float(x["economic_sign"]) * float(x["surprise_z"])
            den += w
        return num / den if den > 0.0 else 0.0

    abs_zs = [abs(float(x["surprise_z"])) for x in enriched if x["surprise_z"] is not None]
    fams_present = {x["family"] for x in enriched}
    primary_fam = next((fp for fp in FAMILY_PRIORITY if fp in fams_present), enriched[0]["family"] if enriched else "growth_activity")
    row = {
        "session": "demo",
        "primary_family": primary_fam,
        "items": enriched,
        "features": {
            "et_clock": et_clock,
            "weekday": weekday,
            "inf_z": _fam_z("inflation"),
            "lab_z": _fam_z("labor"),
            "gro_z": _fam_z("growth_activity"),
            "hou_z": _fam_z("housing"),
            "max_abs_z": max(abs_zs) if abs_zs else 0.0,
            "bundle_count": len(enriched),
            "vix_close": vix_close,
            "vix_daily_sigma": vix_close / (100.0 * math.sqrt(252.0)),
            "tlt_rv_20d": 0.0085,
            "vix_pctile_252d": vix_pctile,
            "vvix_close": 92.0,
            "vix_chg_5d": 0.0,
            "tnx_close": tnx_close,
            "tnx_chg_20d_bps": tnx_chg_20d_bps,
            "spy_tlt_corr_60d": spy_tlt_corr_60d,
            "prior_cpi_yoy": prior_cpi_yoy,
            "spy_ret_1d": spy_ret_1d,
            "spy_ret_20d": spy_ret_20d,
            "spy_gk_rv_1d": spy_gk_rv_5d,
            "spy_gk_rv_5d": spy_gk_rv_5d,
            "spy_gk_rv_20d": spy_gk_rv_20d,
        },
    }
    prompt = format_nodate_user_text(row, z_only=False)
    row["messages"] = [{"role": "user", "content": prompt}, {"role": "assistant", "content": ""}]
    return row


def score_row_bayesian(row: dict[str, Any], train_jsonl: Path = V3_DIR / "train.jsonl") -> dict[str, Any]:
    """Fit BayesianMacroModel + BayesianHarVixVolModel strictly on train.jsonl (never test) and score row."""
    tr_all = [json.loads(ln) for ln in train_jsonl.read_text().splitlines() if ln.strip()]
    tr = [r for r in tr_all if not r.get("burn_in")]
    spy_th = fit_move_thresholds([float(r["spy_gap_excess"]) for r in tr])
    tlt_th = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in tr])
    vol_th = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in tr])

    m_spy = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(tr, "spy_gap_excess", "vix_daily_sigma")
    m_tlt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(tr, "tlt_gap_excess", "tlt_rv_20d")
    m_vol = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(tr, "spy_day_gk_rv")

    sd = m_spy.predict_dist([row])[0]
    td = m_tlt.predict_dist([row])[0]
    sp, sl = m_spy.predict_buckets([row], spy_th)
    tp, tl = m_tlt.predict_buckets([row], tlt_th)
    vp = m_vol.predict([row], vol_th, "spy_day_gk_rv", "spy_day_vol_bucket")["probs"][0]
    centroids = {
        "spy_gap": fit_bucket_centroids(tr, "spy_gap_bucket", "spy_gap_excess"),
        "tlt_gap": fit_bucket_centroids(tr, "tlt_gap_bucket", "tlt_gap_excess"),
    }
    return {
        "train_n": len(tr),
        "spy_gap_loc_bps": round(sl[0] * 1e4, 2),
        "spy_gap_scale": float(sd[2]),
        "spy_gap_probs": {b: round(sp[0][b], 4) for b in MOVE_BUCKETS},
        "tlt_gap_loc_bps": round(tl[0] * 1e4, 2),
        "tlt_gap_scale": float(td[2]),
        "tlt_gap_probs": {b: round(tp[0][b], 4) for b in MOVE_BUCKETS},
        "day_vol_probs": {v: round(vp[v], 4) for v in VOL_BUCKETS},
        "thresholds": {"spy_gap": spy_th, "tlt_gap": tlt_th, "day_vol": vol_th},
        "centroids": centroids,
    }


def inject_demo_bayes_prior(row: dict[str, Any], bayes: dict[str, Any]) -> None:
    """Inject causal Bayesian prior lines matching the `v3_bayes_nodate` prompt schema."""
    sp, tp, vp = bayes["spy_gap_probs"], bayes["tlt_gap_probs"], bayes["day_vol_probs"]
    sloc = bayes["spy_gap_loc_bps"] / 1e4
    tloc = bayes["tlt_gap_loc_bps"] / 1e4
    extra = [
        (
            f"Causal Bayesian econ prior (SPY gap): loc={sloc:+0.5f}, scale={bayes['spy_gap_scale']:0.5f}, "
            f"P(db/d/f/u/ub)={sp['down_big']:.2f}/{sp['down']:.2f}/{sp['flat']:.2f}/{sp['up']:.2f}/{sp['up_big']:.2f}"
        ),
        (
            f"Causal Bayesian econ prior (TLT gap): loc={tloc:+0.5f}, scale={bayes['tlt_gap_scale']:0.5f}, "
            f"P(db/d/f/u/ub)={tp['down_big']:.2f}/{tp['down']:.2f}/{tp['flat']:.2f}/{tp['up']:.2f}/{tp['up_big']:.2f}"
        ),
        f"Causal Bayesian HAR-VIX prior (day vol): P(low/mid/high)={vp['low']:.2f}/{vp['mid']:.2f}/{vp['high']:.2f}",
    ]
    _inject_bayes_lines(row, extra)


async def score_row_tinker_probs(
    row: dict[str, Any],
    model_or_path: str,
    base_model_id: str,
    centroids: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Single-call verbalized probability scoring (compatible with `small_rl_cispo_probs_bayes`)."""
    import tinker
    from tml_renderers import chat, tinker as tml_tinker

    renderer, family = make_renderer(base_model_id, effort=0)
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None
    prompt = row["messages"][0]["content"] + PROB_RL_SUFFIX
    spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})])
    s_in = tinker.ModelInput.from_ints(
        assistant_text_prefix_ids(renderer, family, tml_tinker.token_spans_to_tinker_model_input(spans).to_ints())
    )
    sc = tinker.ServiceClient(display_name="lopjlb-demo-cli-probs")
    sampler = (
        await sc.create_sampling_client(model_path=model_or_path)
        if model_or_path.startswith("tinker://")
        else await sc.create_sampling_client(base_model=model_or_path)
    )
    res = await _retry_rpc(
        lambda: sampler.sample(
            prompt=s_in,
            num_samples=1,
            sampling_params=tinker.types.SamplingParams(max_tokens=96, temperature=0, stop=stop_list),
        )
    )
    seq = res.sequences[0]
    parsed = parse_prob_rl_response(renderer.tokenizer.decode(seq.tokens))
    if parsed is None:
        raise RuntimeError("Model did not emit valid 3-line probability vectors.")
    ps, pt, pv = parsed["spy"], parsed["tlt"], parsed["vol"]
    return {
        "mode": "probs",
        "model_or_path": model_or_path,
        "completion_tokens": len(seq.tokens),
        "spy_gap_probs": {b: round(ps[b], 4) for b in MOVE_BUCKETS},
        "spy_gap_ev_bps": round(expected_from_probs(ps, centroids["spy_gap"]) * 1e4, 2),
        "tlt_gap_probs": {b: round(pt[b], 4) for b in MOVE_BUCKETS},
        "tlt_gap_ev_bps": round(expected_from_probs(pt, centroids["tlt_gap"]) * 1e4, 2),
        "day_vol_probs": {v: round(pv[v], 4) for v in VOL_BUCKETS},
    }


async def score_row_tinker(
    row: dict[str, Any],
    model_or_path: str,
    base_model_id: str,
    temps: dict[str, float],
    centroids: dict[str, dict[str, float]],
    *,
    append_zs_suffix: bool = True,
) -> dict[str, Any]:
    """Score one demo row via exact prefix-free compute_logprobs on Tinker."""
    import tinker
    from tml_renderers import chat, tinker as tml_tinker

    renderer, family = make_renderer(base_model_id, effort=0)
    end_id = end_of_message_token_id(renderer, family)
    prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if append_zs_suffix else "")
    spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})])
    base_ids = assistant_text_prefix_ids(renderer, family, tml_tinker.token_spans_to_tinker_model_input(spans).to_ints())

    sc = tinker.ServiceClient(display_name="lopjlb-demo-cli")
    sampler = (
        await sc.create_sampling_client(model_path=model_or_path)
        if model_or_path.startswith("tinker://")
        else await sc.create_sampling_client(base_model=model_or_path)
    )

    async def _lp(prefix: list[int], cand: list[int]) -> float:
        mi = tinker.ModelInput.from_ints(prefix + cand)
        out = await _retry_rpc(lambda m=mi, n=len(cand): sampler.compute_logprobs(m, prompt_logprobs_last_n=n))
        tail = out[-len(cand) :]
        if len(tail) != len(cand) or any(x is None for x in tail):
            raise RuntimeError(f"Unexpected None in compute_logprobs tail: {tail}")
        return sum(float(x) for x in tail)

    lp_s = dict(
        zip(
            MOVE_BUCKETS,
            await asyncio.gather(
                *(_lp(base_ids, encode_text_tokens(renderer, family, f"gap_direction: {direction_from_bucket(b)}\ngap: {b}\n")) for b in MOVE_BUCKETS)
            ),
        )
    )
    spy_pick = max(MOVE_BUCKETS, key=lambda b: lp_s[b])
    tlt_pref = base_ids + encode_text_tokens(renderer, family, f"gap_direction: {direction_from_bucket(spy_pick)}\ngap: {spy_pick}\n")
    lp_t = dict(
        zip(
            MOVE_BUCKETS,
            await asyncio.gather(
                *(_lp(tlt_pref, encode_text_tokens(renderer, family, f"tlt_direction: {direction_from_bucket(b)}\ntlt_gap: {b}\n")) for b in MOVE_BUCKETS)
            ),
        )
    )
    tlt_pick = max(MOVE_BUCKETS, key=lambda b: lp_t[b])
    vol_pref = tlt_pref + encode_text_tokens(renderer, family, f"tlt_direction: {direction_from_bucket(tlt_pick)}\ntlt_gap: {tlt_pick}\nday_vol:")
    lp_v = dict(
        zip(
            VOL_BUCKETS,
            await asyncio.gather(*(_lp(vol_pref, encode_text_tokens(renderer, family, f" {v}") + [end_id]) for v in VOL_BUCKETS)),
        )
    )
    ps = softmax_from_logprobs(lp_s, MOVE_BUCKETS, temps["spy_gap"])
    pt = softmax_from_logprobs(lp_t, MOVE_BUCKETS, temps["tlt_gap"])
    pv = softmax_from_logprobs(lp_v, VOL_BUCKETS, temps["day_vol"])
    return {
        "mode": "logprobs",
        "append_zs_suffix": append_zs_suffix,
        "model_or_path": model_or_path,
        "temps": temps,
        "spy_gap_probs": {b: round(ps[b], 4) for b in MOVE_BUCKETS},
        "spy_gap_ev_bps": round(expected_from_probs(ps, centroids["spy_gap"]) * 1e4, 2),
        "tlt_gap_probs": {b: round(pt[b], 4) for b in MOVE_BUCKETS},
        "tlt_gap_ev_bps": round(expected_from_probs(pt, centroids["tlt_gap"]) * 1e4, 2),
        "day_vol_probs": {v: round(pv[v], 4) for v in VOL_BUCKETS},
    }


def _round_prob_dict(probs: dict[str, float], labels: tuple[str, ...], digits: int = 4) -> dict[str, float]:
    s = sum(float(probs[k]) for k in labels)
    norm = {k: (float(probs[k]) / s if s > 0 else 1.0 / len(labels)) for k in labels}
    return {k: round(norm[k], digits) for k in labels}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LOPJLB News Impact macro release CLI demo (research signal only).")
    p.add_argument("--line", action="append", default=[], help="Macro line(s) in FinancialJuice format.")
    p.add_argument("--rss-file", type=Path, help="Local FinancialJuice RSS XML file.")
    p.add_argument("--rss-url", help="Optional live RSS URL (e.g. https://www.financialjuice.com/feed.ashx?xy=rss).")
    p.add_argument("--all-rss-items", action="store_true", help="Bundle all parsed RSS items instead of latest timestamp cluster.")
    p.add_argument("--vix", type=float, default=16.5)
    p.add_argument("--tnx", type=float, default=4.25)
    p.add_argument("--corr60d", type=float, default=0.25)
    p.add_argument("--prior-cpi", type=float, default=2.7)
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    p.add_argument("--tinker-path", help="Optional tinker:// sampler path or base model id for live scoring.")
    p.add_argument("--scoring-mode", choices=("probs", "logprobs"), default="probs")
    p.add_argument("--no-zs-suffix", action="store_true", help="Omit ZERO_SHOT_SUFFIX in logprobs mode (for SFT checkpoints).")
    p.add_argument("--include-bayes-prior", action="store_true", help="Include causal Bayesian prior lines in prompt.")
    p.add_argument("--temp-spy", type=float, default=1.0)
    p.add_argument("--temp-tlt", type=float, default=1.0)
    p.add_argument("--temp-vol", type=float, default=1.0)
    p.add_argument("--confirm-vendor-terms", action="store_true")
    p.add_argument("--blend-weight-llm", type=float, default=0.5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    items: list[dict[str, Any]] = []
    for ln in args.line:
        rec = parse_financialjuice_line(ln)
        if rec is None:
            raise SystemExit("Could not parse macro line (expected 'US <Event> Actual X (Forecast Y, Previous Z)').")
        items.append(rec)
    rss_items: list[dict[str, Any]] = []
    if args.rss_file:
        rss_items.extend(parse_financialjuice_rss_xml(args.rss_file.read_text()))
    if args.rss_url:
        import httpx

        resp = httpx.get(args.rss_url, timeout=15.0, headers={"User-Agent": "lopjlb-news-impact-demo/0.1"})
        resp.raise_for_status()
        rss_items.extend(parse_financialjuice_rss_xml(resp.text))
    rss_total = len(rss_items)
    if rss_items and not args.all_rss_items:
        rss_items = select_latest_rss_cluster(rss_items)
    items.extend(rss_items)
    if not items:
        raise SystemExit("Provide at least one --line, --rss-file, or --rss-url.")

    stats, unit_map = load_historical_surprise_stats_with_units()
    row = build_demo_row(
        items,
        stats,
        unit_map=unit_map,
        vix_close=args.vix,
        tnx_close=args.tnx,
        spy_tlt_corr_60d=args.corr60d,
        prior_cpi_yoy=args.prior_cpi,
    )
    bayes = score_row_bayesian(row)
    result: dict[str, Any] = {
        "disclaimer": "Research signal only. Not an auto-trader and not investment advice.",
        "primary_family": row["primary_family"],
        "n_parsed_items": len(row["items"]),
        "parsed_items": [
            {
                "event_key": it["event_key"],
                "family": it["family"],
                "surprise": round(it["surprise"], 4) if it["surprise"] is not None else None,
                "surprise_z": round(it["surprise_z"], 3) if it["surprise_z"] is not None else None,
                "unit": it["unit"],
                "hist_n": it["hist_n"],
            }
            for it in row["items"]
        ],
        "bayesian": {k: v for k, v in bayes.items() if k not in ("centroids", "thresholds")},
    }
    if rss_total:
        result["rss_items_total_parsed"] = rss_total
        result["rss_items_selected"] = len(rss_items)
    if args.tinker_path:
        if not args.confirm_vendor_terms:
            raise SystemExit("Live Tinker inference requires --confirm-vendor-terms.")
        if args.include_bayes_prior:
            inject_demo_bayes_prior(row, bayes)
        if args.scoring_mode == "probs":
            llm = asyncio.run(score_row_tinker_probs(row, args.tinker_path, args.model, bayes["centroids"]))
        else:
            temps = {"spy_gap": args.temp_spy, "tlt_gap": args.temp_tlt, "day_vol": args.temp_vol}
            llm = asyncio.run(
                score_row_tinker(
                    row,
                    args.tinker_path,
                    args.model,
                    temps,
                    bayes["centroids"],
                    append_zs_suffix=not args.no_zs_suffix,
                )
            )
        w = max(0.0, min(1.0, args.blend_weight_llm))
        raw_bs = {b: w * llm["spy_gap_probs"][b] + (1.0 - w) * bayes["spy_gap_probs"][b] for b in MOVE_BUCKETS}
        raw_bt = {b: w * llm["tlt_gap_probs"][b] + (1.0 - w) * bayes["tlt_gap_probs"][b] for b in MOVE_BUCKETS}
        raw_bv = {v: w * llm["day_vol_probs"][v] + (1.0 - w) * bayes["day_vol_probs"][v] for v in VOL_BUCKETS}
        blend_spy = _round_prob_dict(raw_bs, MOVE_BUCKETS)
        blend_tlt = _round_prob_dict(raw_bt, MOVE_BUCKETS)
        blend_vol = _round_prob_dict(raw_bv, VOL_BUCKETS)
        result["tinker_llm"] = llm
        result["blend"] = {
            "weight_llm": w,
            "spy_gap_probs": blend_spy,
            "spy_gap_ev_bps": round(expected_from_probs(blend_spy, bayes["centroids"]["spy_gap"]) * 1e4, 2),
            "tlt_gap_probs": blend_tlt,
            "tlt_gap_ev_bps": round(expected_from_probs(blend_tlt, bayes["centroids"]["tlt_gap"]) * 1e4, 2),
            "day_vol_probs": blend_vol,
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
