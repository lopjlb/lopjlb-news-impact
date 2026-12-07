"""Contamination masking, leak checks, counterfactual flips, and probability RL parsing."""

from __future__ import annotations

import copy
import math
import re

from news_impact.dataset import MOVE_BUCKETS, VOL_BUCKETS, normalize_event_name
from news_impact.metrics import ranked_probability_score

PROB_RL_SUFFIX = (
    "\nReply with exactly three lines of calibrated probabilities summing to 1.00 (no extra text):\n"
    "spy_probs: p_down_big,p_down,p_flat,p_up,p_up_big\n"
    "tlt_probs: p_down_big,p_down,p_flat,p_up,p_up_big\n"
    "vol_probs: p_low,p_mid,p_high"
)

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("available_at", re.compile(r"Available at")),
    ("iso_date", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("slash_date", re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
    ("year_202x", re.compile(r"\b202[0-9]\b(?!\s*(?:K|M|B)\b)")),
    ("month_suffix", re.compile(r"\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:/\d{2})?\)")),
    ("quarter_suffix", re.compile(r"\(Q[1-4]\)")),
)

_PROB_PREFIX_RE = re.compile(r"^\s*(spy_probs|tlt_probs|vol_probs)\s*[:=]", re.IGNORECASE)
_PROB_LINE_RE = re.compile(r"^\s*(spy_probs|tlt_probs|vol_probs)\s*[:=]\s*([0-9.,\s]+?)\s*$", re.IGNORECASE)


def _fmt_opt(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "na"
    return f"{{:{'+' if signed else ''}.{digits}f}}".format(val)


def _round_step(val: float | None, step: float) -> float | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return round(float(val) / step) * step


def _fmt_val(val: float | None, unit: str | None) -> str:
    if val is None:
        return "na"
    txt = f"{val:.4g}"
    return (f"{txt}{unit}" if unit == "%" else f"{txt} {unit}") if unit else txt


def format_masked_prompt(row: dict, *, z_only: bool = False, bayes_lines: list[str] | None = None) -> str:
    """Render date-masked (`v3_nodate` / `v3_zonly`) prompt with optional Bayesian priors."""
    f = row["features"]
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Release slot: {f.get('et_clock', '08:30')} ET, {f.get('weekday', 'Weekday')} (date masked)",
        "Window: next regular-hours open (09:30 ET)",
        f"Primary family: {row['primary_family']} ({len(row['items'])} concurrent prints)",
        "Scheduled macro bundle:",
    ]
    for it in row["items"]:
        ek = it.get("event_key") or normalize_event_name(str(it.get("event") or ""))
        if z_only:
            lines.append(f"- [{it['impact']}/{it['family']}] {ek}: surprise_z={_fmt_opt(_round_step(it.get('surprise_z'), 0.1), 1, signed=True)}")
        else:
            lines.append(
                f"- [{it['impact']}/{it['family']}] {ek}: actual={_fmt_val(it.get('actual'), it.get('unit'))}, "
                f"estimate={_fmt_val(it.get('estimate'), it.get('unit'))}, "
                f"prev={_fmt_val(it.get('previous'), it.get('unit'))}, z={_fmt_opt(it.get('surprise_z'), 3, signed=True)}"
            )

    if z_only:
        lines.append("Causal bundle signed z: " + ", ".join(f"{k}={_fmt_opt(_round_step(f.get(f'{k}_z'), 0.1), 1, signed=True)}" for k in ("inf", "lab", "gro", "hou")))
        lines.append(
            f"Prior market/macro regime (t-1, rounded): VIX~{_fmt_opt(_round_step(f.get('vix_close'), 2.0), 0)} "
            f"(pct252~{_fmt_opt(_round_step(f.get('vix_pctile_252d'), 0.1), 1)}), TNX~{_fmt_opt(_round_step(f.get('tnx_close'), 0.5), 1)} "
            f"(20d_bps~{_fmt_opt(_round_step(f.get('tnx_chg_20d_bps'), 10.0), 0, signed=True)}), "
            f"SPY_TLT_corr60d~{_fmt_opt(_round_step(f.get('spy_tlt_corr_60d'), 0.1), 1, signed=True)}, prior_CPI_YoY~{_fmt_opt(_round_step(f.get('prior_cpi_yoy'), 0.5), 1)}"
        )
        lines.append(
            f"SPY prior state (rounded): 1d~{_fmt_opt(_round_step(f.get('spy_ret_1d'), 0.002), 3, signed=True)}, "
            f"20d~{_fmt_opt(_round_step(f.get('spy_ret_20d'), 0.01), 2, signed=True)}, "
            f"gk_rv5d~{_fmt_opt(_round_step(f.get('spy_gk_rv_5d'), 0.001), 3)}, gk_rv20d~{_fmt_opt(_round_step(f.get('spy_gk_rv_20d'), 0.001), 3)}"
        )
    else:
        lines.append("Causal bundle signed z: " + ", ".join(f"{k}={_fmt_opt(f.get(f'{k}_z'), 3, signed=True)}" for k in ("inf", "lab", "gro", "hou")))
        lines.append(
            f"Prior market/macro regime (t-1): VIX={_fmt_opt(f.get('vix_close'), 2)} (pct252={_fmt_opt(f.get('vix_pctile_252d'), 2)}), "
            f"TNX={_fmt_opt(f.get('tnx_close'), 2)} (20d_bps={_fmt_opt(f.get('tnx_chg_20d_bps'), 1, signed=True)}), "
            f"SPY_TLT_corr60d={_fmt_opt(f.get('spy_tlt_corr_60d'), 3, signed=True)}, prior_CPI_YoY={_fmt_opt(f.get('prior_cpi_yoy'), 2)}"
        )
        lines.append(
            f"SPY prior state: 1d={_fmt_opt(f.get('spy_ret_1d'), 4, signed=True)}, 20d={_fmt_opt(f.get('spy_ret_20d'), 4, signed=True)}, "
            f"gk_rv5d={_fmt_opt(f.get('spy_gk_rv_5d'), 5)}, gk_rv20d={_fmt_opt(f.get('spy_gk_rv_20d'), 5)}"
        )
    if bayes_lines:
        lines.extend(bayes_lines)
    lines.append("Predict the SPY and TLT excess open-gap buckets and the SPY daily Garman-Klass volatility bucket.")
    return "\n".join(lines)


def find_prompt_date_leaks(prompts: list[str]) -> list[str]:
    return [f"row[{i}]:{tag}" for i, text in enumerate(prompts) for tag, pat in LEAK_PATTERNS if pat.search(text)]


def flip_row_surprises(row: dict) -> dict:
    """Negate all macro surprises and standardized z-scores on a copy of row."""
    out = copy.deepcopy(row)
    for it in out["items"]:
        act, est = it.get("actual"), it.get("estimate")
        if act is not None and est is not None:
            it["actual"] = round(float(est) - (float(act) - float(est)), 6)
        for k in ("surprise", "surprise_z", "surprise_z_raw"):
            if it.get(k) is not None:
                it[k] = -float(it[k])
    for k in ("inf_z", "lab_z", "gro_z", "hou_z"):
        if out["features"].get(k) is not None:
            out["features"][k] = -float(out["features"][k])
    return out


def parse_prob_rl_response(text: str) -> dict[str, dict[str, float]] | None:
    """Parse 3-line probability vector output, enforcing sum in [0.90, 1.10] and normalizing to 1.0."""
    cleaned = re.sub(r"<\|content_thinking\|>.*?(?:<\|/content_thinking\|>|<\|end_message\|>)", "", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"(?:<\|content_thinking\|>|<think>).*$", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<\|[^|>]+?\|>", "\n", cleaned)
    found: dict[str, list[float]] = {}
    for line in cleaned.splitlines():
        s_line = line.strip().strip("`*- ")
        if not _PROB_PREFIX_RE.match(s_line):
            continue
        m = _PROB_LINE_RE.match(s_line)
        if not m:
            return None
        try:
            vals = [float(p.strip()) for p in m.group(2).split(",") if p.strip()]
        except ValueError:
            return None
        if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in vals):
            return None
        found[m.group(1).lower()] = vals
    if len(found.get("spy_probs", [])) != 5 or len(found.get("tlt_probs", [])) != 5 or len(found.get("vol_probs", [])) != 3:
        return None
    out: dict[str, dict[str, float]] = {}
    for key, labels, ok_key in (("spy_probs", MOVE_BUCKETS, "spy"), ("tlt_probs", MOVE_BUCKETS, "tlt"), ("vol_probs", VOL_BUCKETS, "vol")):
        s = sum(found[key])
        if not (0.90 <= s <= 1.10):
            return None
        clamped = {lab: max(1e-6, v / s) for lab, v in zip(labels, found[key])}
        s2 = sum(clamped.values())
        out[ok_key] = {lab: clamped[lab] / s2 for lab in labels}
    return out


def explicit_prob_rps_reward(parsed: dict[str, dict[str, float]] | None, row: dict) -> float:
    """Strictly proper composite negative ordinal RPS reward in [-0.5, 1.0]."""
    if parsed is None:
        return -0.5
    r_spy = float(ranked_probability_score([row["spy_gap_bucket"]], [parsed["spy"]], MOVE_BUCKETS))
    r_tlt = float(ranked_probability_score([row["tlt_gap_bucket"]], [parsed["tlt"]], MOVE_BUCKETS))
    r_vol = float(ranked_probability_score([row["spy_day_vol_bucket"]], [parsed["vol"]], VOL_BUCKETS))
    return 1.0 - (r_spy + r_tlt + 0.5 * r_vol) / 2.5
