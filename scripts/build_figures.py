"""Generate Connectionism-style vector SVG figures from verified local eval JSONs.

Usage:
    .venv/bin/python scripts/build_figures.py

Reads strictly from gitignored ``data/evals/*.json`` outputs (zero API calls,
zero reads of ``test.jsonl``) and writes self-contained SVGs to ``docs/figures/``.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "data" / "evals"
OUT_DIR = ROOT / "docs" / "figures"

# Editorial paper-and-ink palette inspired by Thinking Machines Connectionism.
PALETTE = {
    "bg": "#FFFFFF",
    "panel": "#FAF9F6",
    "border": "#E5E2DA",
    "grid": "#ECE9E2",
    "rule": "#C9C5BB",
    "ink": "#161615",
    "ink_mid": "#3F4147",
    "ink_muted": "#6B6E76",
    "indigo": "#2B59C3",
    "indigo_light": "#6B8FE0",
    "indigo_wash": "#E4ECFA",
    "teal": "#1B7F79",
    "teal_wash": "#DCF0EC",
    "terracotta": "#C44E2D",
    "terracotta_wash": "#F8E3DC",
    "amber": "#B87314",
    "plum": "#6D5A9A",
    "slate": "#7A7E87",
    "stone": "#DFDDD6",
}

FONT_SERIF = "'Newsreader', 'Source Serif 4', Georgia, 'Liberation Serif', serif"
FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Liberation Sans', sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, 'Liberation Mono', monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">',
        f"  <title>{esc(title)}</title>",
        "  <style>",
        f"    .t-title {{ font-family: {FONT_SERIF}; font-size: 19px; font-weight: 600; fill: {PALETTE['ink']}; letter-spacing: -0.01em; }}",
        f"    .t-kicker {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; fill: {PALETTE['indigo']}; letter-spacing: 0.08em; text-transform: uppercase; }}",
        f"    .t-sub {{ font-family: {FONT_SANS}; font-size: 12px; fill: {PALETTE['ink_muted']}; }}",
        f"    .t-panel {{ font-family: {FONT_SANS}; font-size: 12.5px; font-weight: 600; fill: {PALETTE['ink']}; }}",
        f"    .t-panelsub {{ font-family: {FONT_SANS}; font-size: 10.5px; fill: {PALETTE['ink_muted']}; }}",
        f"    .t-label {{ font-family: {FONT_SANS}; font-size: 11px; fill: {PALETTE['ink_mid']}; }}",
        f"    .t-label-b {{ font-family: {FONT_SANS}; font-size: 11px; font-weight: 600; fill: {PALETTE['ink']}; }}",
        f"    .t-tick {{ font-family: {FONT_MONO}; font-size: 10px; fill: {PALETTE['ink_muted']}; }}",
        f"    .t-val {{ font-family: {FONT_MONO}; font-size: 10px; fill: {PALETTE['ink_mid']}; }}",
        f"    .t-val-b {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; fill: {PALETTE['ink']}; }}",
        "    .halo { paint-order: stroke; stroke: #FFFFFF; stroke-width: 3.5px; stroke-linejoin: round; }",
        "    .halo-p { paint-order: stroke; stroke: #FAF9F6; stroke-width: 3.5px; stroke-linejoin: round; }",
        "    .halo-i { paint-order: stroke; stroke: #F4F7FD; stroke-width: 4.0px; stroke-linejoin: round; }",
        "    .halo-t { paint-order: stroke; stroke: #EFF8F6; stroke-width: 4.0px; stroke-linejoin: round; }",
        "    .halo-tw { paint-order: stroke; stroke: #DCF0EC; stroke-width: 3.5px; stroke-linejoin: round; }",
        f"    .t-foot {{ font-family: {FONT_SANS}; font-size: 9.6px; fill: {PALETTE['ink_muted']}; }}",
        f"    .t-leg {{ font-family: {FONT_SANS}; font-size: 10.5px; fill: {PALETTE['ink_mid']}; }}",
        "  </style>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="6" '
        f'fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1"/>',
    ]


def svg_header(
    out: list[str],
    width: int,
    kicker: str,
    title: str,
    subtitle: str,
    *,
    pad_x: int = 32,
) -> None:
    out.append(f'  <text x="{pad_x}" y="28" class="t-kicker">{esc(kicker)}</text>')
    out.append(f'  <text x="{pad_x}" y="51" class="t-title">{esc(title)}</text>')
    out.append(f'  <text x="{pad_x}" y="69" class="t-sub">{esc(subtitle)}</text>')
    out.append(
        f'  <line x1="{pad_x}" y1="81" x2="{width - pad_x}" y2="81" '
        f'stroke="{PALETTE["border"]}" stroke-width="1"/>'
    )


def svg_footer(out: list[str], width: int, height: int, left: str, right: str = "", pad_x: int = 32) -> None:
    fy = height - 18
    out.append(
        f'  <line x1="{pad_x}" y1="{height - 34}" x2="{width - pad_x}" y2="{height - 34}" '
        f'stroke="{PALETTE["border"]}" stroke-width="1"/>'
    )
    out.append(f'  <text x="{pad_x}" y="{fy}" class="t-foot">{esc(left)}</text>')
    if right:
        out.append(
            f'  <text x="{width - pad_x}" y="{fy}" text-anchor="end" class="t-foot">{esc(right)}</text>'
        )


def lin_map(v: float, d0: float, d1: float, r0: float, r1: float) -> float:
    if d1 == d0:
        return (r0 + r1) / 2.0
    return r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        raise FileNotFoundError(
            f"Missing local evaluation output {rel}. "
            "data/evals/ is gitignored; generate local eval artifacts before rebuilding figures."
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Econometric walk-forward RPS by year + subgroup Spearman rho
# ---------------------------------------------------------------------------
def build_fig1(bayes: dict[str, Any]) -> str:
    w, h = 960, 440
    out = svg_open(w, h, "Figure 1: Pre-open macro predictability across years and regimes (2017-2025)")
    svg_header(
        out,
        w,
        "Figure 1  ·  Econometric Baseline (n = 629 OOS)",
        "Macro surprise signal concentrates in inflation and positive stock-bond correlation",
        "Expanding walk-forward evaluation (2017-2025). Hierarchical VIX-GLS beats the empirical null in 9 of 9 years; post-open SPY returns sit at zero.",
    )

    # --- Left panel: yearly SPY RPS (null_emp vs bayes_hier_gls) ---
    lx0, lx1 = 74, 466
    ly0, ly1 = 136, 366
    out.append('  <text x="32" y="106" class="t-panel">A. Annual SPY gap RPS (lower is better)</text>')
    out.append('  <text x="32" y="121" class="t-panelsub">bayes_hier_gls vs empirical null across all 9 walk-forward years</text>')

    by_year = bayes["spy_gap"]["wf_by_year_hier_gls"]
    years = sorted(by_year.keys())
    ymin, ymax = 0.09, 0.24
    yticks = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24]
    for yt in yticks:
        yy = lin_map(yt, ymin, ymax, ly1, ly0)
        out.append(f'  <line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        out.append(f'  <text x="{lx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="t-tick">{yt:.2f}</text>')

    xs = [lin_map(i, 0, len(years) - 1, lx0 + 12, lx1 - 12) for i in range(len(years))]
    ys_null = [lin_map(by_year[yr]["null_rps"], ymin, ymax, ly1, ly0) for yr in years]
    ys_gls = [lin_map(by_year[yr]["rps"], ymin, ymax, ly1, ly0) for yr in years]

    # Shaded advantage polygon between null_emp and bayes_hier_gls
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_null)) + " " + " ".join(
        f"{x:.1f},{y:.1f}" for x, y in reversed(list(zip(xs, ys_gls)))
    )
    out.append(f'  <polygon points="{poly_pts}" fill="{PALETTE["teal_wash"]}" opacity="0.85"/>')

    # Vertical gain stems + lines + dots
    for x, yn, yg, yr in zip(xs, ys_null, ys_gls, years):
        out.append(f'  <line x1="{x:.1f}" y1="{yn:.1f}" x2="{x:.1f}" y2="{yg:.1f}" stroke="{PALETTE["teal"]}" stroke-width="1" opacity="0.45"/>')
        out.append(f'  <text x="{x:.1f}" y="{ly1 + 17}" text-anchor="middle" class="t-tick">{yr[2:]}</text>')
        n_yr = by_year[yr]["n"]
        out.append(f'  <text x="{x:.1f}" y="{ly1 + 29}" text-anchor="middle" class="t-tick" style="font-size:8.5px;fill:#96989F;">{n_yr}</text>')

    out.append(f'  <text x="{lx0 - 8}" y="{ly1 + 17}" text-anchor="end" class="t-tick" style="font-size:8.5px;">yr</text>')
    out.append(f'  <text x="{lx0 - 8}" y="{ly1 + 29}" text-anchor="end" class="t-tick" style="font-size:8.5px;fill:#96989F;">n</text>')

    null_path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_null))
    gls_path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_gls))
    out.append(f'  <polyline points="{null_path}" fill="none" stroke="{PALETTE["slate"]}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    out.append(f'  <polyline points="{gls_path}" fill="none" stroke="{PALETTE["teal"]}" stroke-width="2.2"/>')

    for x, yn, yg in zip(xs, ys_null, ys_gls):
        out.append(f'  <circle cx="{x:.1f}" cy="{yn:.1f}" r="3.2" fill="{PALETTE["bg"]}" stroke="{PALETTE["slate"]}" stroke-width="1.6"/>')
        out.append(f'  <circle cx="{x:.1f}" cy="{yg:.1f}" r="3.4" fill="{PALETTE["teal"]}"/>')

    # Axis baseline
    out.append(f'  <line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')

    # Inline legend (top left inside panel A), derived directly from bayes_econ_study.json
    spy_null_rps = bayes["spy_gap"]["wf_models"]["null_emp"]["rps"]
    spy_gls_rps = bayes["spy_gap"]["wf_models"]["bayes_hier_gls"]["rps"]
    n_wins = sum(1 for yr in years if by_year[yr]["rps"] < by_year[yr]["null_rps"])
    out.append(f'  <line x1="{lx0 + 8}" y1="{ly0 + 10}" x2="{lx0 + 26}" y2="{ly0 + 10}" stroke="{PALETTE["slate"]}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    out.append(f'  <circle cx="{lx0 + 17}" cy="{ly0 + 10}" r="2.7" fill="{PALETTE["bg"]}" stroke="{PALETTE["slate"]}" stroke-width="1.5"/>')
    out.append(f'  <text x="{lx0 + 32}" y="{ly0 + 13.5}" class="t-leg" style="font-size:10px;">null_emp ({spy_null_rps:.4f})</text>')
    out.append(f'  <line x1="{lx0 + 8}" y1="{ly0 + 26}" x2="{lx0 + 26}" y2="{ly0 + 26}" stroke="{PALETTE["teal"]}" stroke-width="2.2"/>')
    out.append(f'  <circle cx="{lx0 + 17}" cy="{ly0 + 26}" r="2.9" fill="{PALETTE["teal"]}"/>')
    out.append(f'  <text x="{lx0 + 32}" y="{ly0 + 29.5}" class="t-leg" style="font-size:10px;">bayes_hier_gls ({spy_gls_rps:.4f}, {n_wins}/{len(years)} wins)</text>')

    # Callout for 2022 peak
    out.append(f'  <text x="{xs[5] + 4:.1f}" y="{ys_null[5] - 11:.1f}" text-anchor="start" class="t-tick halo" style="font-size:9px;fill:{PALETTE["ink_muted"]};">2022 vol spike</text>')

    # Vertical divider between panels
    out.append(f'  <line x1="494" y1="98" x2="494" y2="392" stroke="{PALETTE["border"]}" stroke-width="1"/>')

    # --- Right panel: subgroup Spearman rho (SPY vs TLT) ---
    rx0, rx1 = 656, 862
    ry0, ry1 = 152, 366
    out.append('  <text x="514" y="106" class="t-panel">B. Rank correlation by regime &amp; family</text>')
    out.append('  <text x="514" y="121" class="t-panelsub">Walk-forward Spearman rho (bayes_hier_gls); MDE = 0.112 at n = 629</text>')

    spy_sub = bayes["spy_gap"]["wf_subgroups"]
    tlt_sub = bayes["tlt_gap"]["wf_subgroups"]
    o2c_rho = bayes["spy_o2c"]["wf_models"]["bayes_hier_gls"]["spearman"]
    o2c_bf = bayes["spy_o2c"]["val_models"]["bayes_hier_gls"]["log_bf_vs_null"]
    spy_bf = bayes["spy_gap"]["val_models"]["bayes_hier_gls"]["log_bf_vs_null"]
    spy_r2 = bayes["spy_gap"]["wf_models"]["bayes_hier_gls"]["r2_ct"] * 100.0
    tlt_bf = bayes["tlt_gap"]["val_models"]["bayes_hier_gls"]["log_bf_vs_null"]
    tlt_r2 = bayes["tlt_gap"]["wf_models"]["bayes_hier_gls"]["r2_ct"] * 100.0
    har_r2 = bayes["vol_study"]["wf_daily_gk"]["har_vix"]["r2_log_rv"] * 100.0
    wf_n = bayes["spy_o2c"]["wf_n"]
    rows = [
        (f"Inflation (n={spy_sub['family:inflation']['bayes_hier_gls']['n']})", spy_sub["family:inflation"]["bayes_hier_gls"]["spearman"], tlt_sub["family:inflation"]["bayes_hier_gls"]["spearman"], False),
        (f"Labor (n={spy_sub['family:labor']['bayes_hier_gls']['n']})", spy_sub["family:labor"]["bayes_hier_gls"]["spearman"], tlt_sub["family:labor"]["bayes_hier_gls"]["spearman"], False),
        (f"Growth / activity (n={spy_sub['family:growth_activity']['bayes_hier_gls']['n']})", spy_sub["family:growth_activity"]["bayes_hier_gls"]["spearman"], tlt_sub["family:growth_activity"]["bayes_hier_gls"]["spearman"], False),
        (f"Prior CPI >= 3.0% (n={spy_sub['prior_CPI>=3.0%']['bayes_hier_gls']['n']})", spy_sub["prior_CPI>=3.0%"]["bayes_hier_gls"]["spearman"], tlt_sub["prior_CPI>=3.0%"]["bayes_hier_gls"]["spearman"], False),
        (f"Prior CPI < 3.0% (n={spy_sub['prior_CPI<3.0%']['bayes_hier_gls']['n']})", spy_sub["prior_CPI<3.0%"]["bayes_hier_gls"]["spearman"], tlt_sub["prior_CPI<3.0%"]["bayes_hier_gls"]["spearman"], False),
        (f"corr_60d > 0 (n={spy_sub['corr_60d>0 (rates_regime)']['bayes_hier_gls']['n']})", spy_sub["corr_60d>0 (rates_regime)"]["bayes_hier_gls"]["spearman"], tlt_sub["corr_60d>0 (rates_regime)"]["bayes_hier_gls"]["spearman"], False),
        (f"corr_60d <= 0 (n={spy_sub['corr_60d<=0 (growth_regime)']['bayes_hier_gls']['n']})", spy_sub["corr_60d<=0 (growth_regime)"]["bayes_hier_gls"]["spearman"], tlt_sub["corr_60d<=0 (growth_regime)"]["bayes_hier_gls"]["spearman"], False),
        (f"SPY o2c placebo (n={wf_n})", o2c_rho, None, True),
    ]

    xmin, xmax = -0.05, 0.40
    xticks = [0.0, 0.10, 0.20, 0.30, 0.40]
    for xt in xticks:
        xx = lin_map(xt, xmin, xmax, rx0, rx1)
        is_zero = abs(xt) < 1e-9
        stroke = PALETTE["rule"] if is_zero else PALETTE["grid"]
        sw = 1.2 if is_zero else 1.0
        out.append(f'  <line x1="{xx:.1f}" y1="{ry0 - 8}" x2="{xx:.1f}" y2="{ry1}" stroke="{stroke}" stroke-width="{sw}"/>')
        lbl = f"{xt:+.2f}" if xt != 0 else "0.00"
        out.append(f'  <text x="{xx:.1f}" y="{ry1 + 17}" text-anchor="middle" class="t-tick">{lbl}</text>')

    zx = lin_map(0.0, xmin, xmax, rx0, rx1)
    step = (ry1 - ry0 - 12) / (len(rows) - 1)
    for idx, (label, s_rho, t_rho, is_placebo) in enumerate(rows):
        yc = ry0 + 6 + idx * step
        if idx in (3, 5, 7):
            out.append(f'  <line x1="514" y1="{yc - step / 2:.1f}" x2="{rx1}" y2="{yc - step / 2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        cls = "t-label-b" if is_placebo else "t-label"
        out.append(f'  <text x="{rx0 - 9}" y="{yc + 3.5:.1f}" text-anchor="end" class="{cls}" style="font-size:10.3px;">{esc(label)}</text>')
        xs_pt = lin_map(s_rho, xmin, xmax, rx0, rx1)
        if is_placebo:
            out.append(f'  <line x1="{zx:.1f}" y1="{yc:.1f}" x2="{xs_pt:.1f}" y2="{yc:.1f}" stroke="{PALETTE["slate"]}" stroke-width="2"/>')
            out.append(f'  <rect x="{xs_pt - 4:.1f}" y="{yc - 4:.1f}" width="8" height="8" transform="rotate(45 {xs_pt:.1f} {yc:.1f})" fill="{PALETTE["slate"]}"/>')
            out.append(f'  <text x="{xs_pt + 10:.1f}" y="{yc + 3.5:.1f}" class="t-tick" style="fill:{PALETTE["ink_muted"]};">{s_rho:+.3f} (log BF10 = {o2c_bf:+.2f}*)</text>')
        else:
            xt_pt = lin_map(t_rho, xmin, xmax, rx0, rx1)
            out.append(f'  <line x1="{zx:.1f}" y1="{yc - 3.5:.1f}" x2="{xs_pt:.1f}" y2="{yc - 3.5:.1f}" stroke="{PALETTE["indigo"]}" stroke-width="1.6" opacity="0.55"/>')
            out.append(f'  <line x1="{zx:.1f}" y1="{yc + 3.5:.1f}" x2="{xt_pt:.1f}" y2="{yc + 3.5:.1f}" stroke="{PALETTE["teal"]}" stroke-width="1.6" opacity="0.55"/>')
            out.append(f'  <circle cx="{xs_pt:.1f}" cy="{yc - 3.5:.1f}" r="4.1" fill="{PALETTE["indigo"]}"/>')
            out.append(f'  <circle cx="{xt_pt:.1f}" cy="{yc + 3.5:.1f}" r="4.1" fill="{PALETTE["teal"]}"/>')
            max_x = max(xs_pt, xt_pt)
            out.append(
                f'  <text x="{max_x + 7:.1f}" y="{yc + 3.2:.1f}" class="t-tick" style="font-size:8.8px;">'
                f'{s_rho:+.2f}/{t_rho:+.2f}</text>'
            )

    out.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')
    # Legend for panel B
    out.append(f'  <circle cx="662" cy="134" r="3.8" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="670" y="137.5" class="t-leg">SPY gap</text>')
    out.append(f'  <circle cx="734" cy="134" r="3.8" fill="{PALETTE["teal"]}"/>')
    out.append('  <text x="742" y="137.5" class="t-leg">TLT gap</text>')
    out.append(f'  <rect x="802" y="130.5" width="6.5" height="6.5" transform="rotate(45 805.25 133.75)" fill="{PALETTE["slate"]}"/>')
    out.append('  <text x="814" y="137.5" class="t-leg">Placebo</text>')

    train_n = bayes.get("train_non_burnin", 711)
    svg_footer(
        out,
        w,
        h,
        f"Source: bayes_econ_study.json  ·  WF R2_CT (n={wf_n}): SPY {spy_r2:+.2f}%, TLT {tlt_r2:+.2f}%, HAR-VIX {har_r2:.1f}%  ·  *Full-train log BF10 (n={train_n}): SPY {spy_bf:+.2f}, TLT {tlt_bf:+.2f}.",
        "Dots: SPY / TLT",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure 2: Contamination masking tiers + sign-flip counterfactuals
# ---------------------------------------------------------------------------
def build_fig2(master: dict[str, Any]) -> str:
    w, h = 960, 440
    out = svg_open(w, h, "Figure 2: Contamination masking and sign-flip counterfactual audit")
    svg_header(
        out,
        w,
        "Figure 2  ·  Contamination & Causality Audit",
        "Inkling-2 models flip signs causally, yet carry date and raw-level TLT sensitivity",
        "Masking tiers on dev_2024_2025 (n = 142, es_2023 temperature-calibrated logprobs) and sign-flip counterfactuals on highest-|z| sessions (n = 40).",
    )

    dev_spy = master["splits"]["dev_2024_2025"]["spy_gap"]
    dev_tlt = master["splits"]["dev_2024_2025"]["tlt_gap"]
    cf = master["counterfactuals"]

    # --- Panel A1 (SPY) and A2 (TLT) small-multiple slope plots ---
    out.append('  <text x="32" y="106" class="t-panel">A. Masking-tier Spearman rho (dev_2024_2025, n = 142)</text>')
    out.append('  <text x="32" y="121" class="t-panelsub">Removing dates cuts both targets; removing raw levels reduces TLT</text>')

    ymin, ymax = -0.10, 0.48
    yticks = [-0.10, 0.00, 0.10, 0.20, 0.30, 0.40]
    tier_labels = ["v3\n(dated)", "v3_nodate\n(slot only)", "v3_zonly\n(z-scores)"]

    series_defs = [
        ("Inkling-2-Small", PALETTE["indigo"], ["zs_small_v3[Tcal]", "zs_small_v3_nodate[Tcal]", "zs_small_v3_zonly[Tcal]"], 2.3),
        ("Inkling-2-Mini", PALETTE["amber"], ["zs_mini_v3[Tcal]", "zs_mini_v3_nodate[Tcal]", "zs_mini_v3_zonly[Tcal]"], 1.9),
        ("Qwen3.5-9B", PALETTE["slate"], ["zs_qwen9b_v3[Tcal]", "zs_qwen9b_v3_nodate[Tcal]", None], 1.7),
    ]

    sub_panels = [
        ("SPY gap", dev_spy, 72, 260, True),
        ("TLT gap", dev_tlt, 294, 482, False),
    ]
    py0, py1 = 168, 360

    for title, data_dict, x0, x1, show_yaxis in sub_panels:
        out.append(f'  <rect x="{x0}" y="{py0}" width="{x1 - x0}" height="{py1 - py0}" fill="{PALETTE["panel"]}" stroke="none"/>')
        out.append(f'  <text x="{(x0 + x1) / 2:.1f}" y="{py0 - 8}" text-anchor="middle" class="t-label-b">{esc(title)}</text>')
        for yt in yticks:
            yy = lin_map(yt, ymin, ymax, py1, py0)
            is_z = abs(yt) < 1e-9
            out.append(
                f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                f'stroke="{PALETTE["rule"] if is_z else PALETTE["grid"]}" stroke-width="{1.1 if is_z else 0.9}"/>'
            )
            if show_yaxis:
                lbl_y = "0.00" if is_z else f"{yt:+.2f}"
                out.append(f'  <text x="{x0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="t-tick">{lbl_y}</text>')

        # Bayes reference line (label placed on left edge to avoid zonly dot collision)
        b_rho = data_dict["bayes_hier_gls_exp"]["spearman"]
        by = lin_map(b_rho, ymin, ymax, py1, py0)
        out.append(f'  <line x1="{x0}" y1="{by:.1f}" x2="{x1}" y2="{by:.1f}" stroke="{PALETTE["teal"]}" stroke-width="1.2" stroke-dasharray="3,3"/>')
        out.append(f'  <text x="{x0 + 4}" y="{by + 11:.1f}" text-anchor="start" class="t-tick halo-p" style="font-size:8.2px;fill:{PALETTE["teal"]};">Bayes {b_rho:+.2f}</text>')

        txs = [lin_map(i, 0, 2, x0 + 24, x1 - 24) for i in range(3)]
        for tx, tl in zip(txs, tier_labels):
            l1, l2 = tl.split("\n")
            out.append(f'  <text x="{tx:.1f}" y="{py1 + 15}" text-anchor="middle" class="t-tick" style="font-size:9px;fill:{PALETTE["ink_mid"]};">{esc(l1)}</text>')
            out.append(f'  <text x="{tx:.1f}" y="{py1 + 26}" text-anchor="middle" class="t-tick" style="font-size:8px;">{esc(l2)}</text>')

        for name, color, keys, sw in series_defs:
            pts = []
            for tx, k in zip(txs, keys):
                if k is not None and k in data_dict:
                    v = data_dict[k]["spearman"]
                    pts.append((tx, lin_map(v, ymin, ymax, py1, py0), v))
            if len(pts) >= 2:
                pl = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
                out.append(f'  <polyline points="{pl}" fill="none" stroke="{color}" stroke-width="{sw}"/>')
            for idx_pt, (x, y, v) in enumerate(pts):
                out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}"/>')
                if name == "Inkling-2-Small":
                    dy = -9 if not (title == "SPY gap" and idx_pt == 1) else 14
                    out.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="t-tick halo-p" style="font-size:8.6px;fill:{color};font-weight:600;">{v:+.2f}</text>')
                elif name == "Inkling-2-Mini" and idx_pt == 2:
                    out.append(f'  <text x="{x:.1f}" y="{y + 14:.1f}" text-anchor="middle" class="t-tick halo-p" style="font-size:8.4px;fill:{color};">{v:+.2f}</text>')
                elif name == "Qwen3.5-9B" and idx_pt == 1:
                    out.append(f'  <text x="{x:.1f}" y="{y + 14:.1f}" text-anchor="middle" class="t-tick halo-p" style="font-size:8.4px;fill:{color};">{v:+.2f}</text>')

        out.append(f'  <line x1="{x0}" y1="{py1}" x2="{x1}" y2="{py1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')

    # Legend above panel A subplots
    leg_items = [
        ("Inkling-2-Small", PALETTE["indigo"]),
        ("Inkling-2-Mini", PALETTE["amber"]),
        ("Qwen3.5-9B (no zonly)", PALETTE["slate"]),
    ]
    lx_cur = 72
    for lbl, col in leg_items:
        out.append(f'  <circle cx="{lx_cur + 4}" cy="136" r="3.6" fill="{col}"/>')
        out.append(f'  <text x="{lx_cur + 12}" y="139.5" class="t-leg" style="font-size:10px;">{esc(lbl)}</text>')
        lx_cur += len(lbl) * 6.0 + 30

    # Vertical divider
    out.append(f'  <line x1="510" y1="98" x2="510" y2="392" stroke="{PALETTE["border"]}" stroke-width="1"/>')

    # --- Panel B: Sign-flip counterfactual audit (n=40, v3_nodate) ---
    out.append('  <text x="532" y="106" class="t-panel">B. Sign-flip counterfactuals (v3_nodate, n = 40)</text>')
    out.append('  <text x="532" y="121" class="t-panelsub">Macro directional consistency when surprise signs are negated</text>')

    models_cf = [
        ("Inkling-2-Small", "thinkingmachines/Inkling-2-Small", "594B / 17B MoE"),
        ("Inkling-2-Mini", "thinkingmachines/Inkling-2-Mini", "26.4B / 5.4B* looped MoE"),
        ("Qwen3.5-9B", "Qwen/Qwen3.5-9B", "9B dense"),
    ]
    bx0, bx1 = 668, 868
    by0, by1 = 168, 360
    for pct in [0, 25, 50, 75, 100]:
        xx = lin_map(pct, 0, 100, bx0, bx1)
        out.append(
            f'  <line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" '
            f'stroke="{PALETTE["rule"] if pct == 50 else PALETTE["grid"]}" '
            f'stroke-width="{1.0 if pct == 50 else 0.9}" '
            f'{"stroke-dasharray=\"3,3\"" if pct == 50 else ""}/>'
        )
        out.append(f'  <text x="{xx:.1f}" y="{by1 + 16}" text-anchor="middle" class="t-tick">{pct}%</text>')
    out.append(f'  <text x="{lin_map(50, 0, 100, bx0, bx1):.1f}" y="{by1 + 28}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">chance (50%)</text>')

    out.append(f'  <text x="928" y="{by0 - 8}" text-anchor="end" class="t-tick" style="font-size:9px;fill:{PALETTE["ink_mid"]};">rho(orig,flip)</text>')
    out.append(f'  <text x="{(bx0 + bx1) / 2:.1f}" y="{by0 - 8}" text-anchor="middle" class="t-tick" style="font-size:9px;fill:{PALETTE["ink_mid"]};">direction consistency</text>')

    bar_h = 18
    group_step = (by1 - by0 - 20) / 3.0
    for i, (short, key, sub) in enumerate(models_cf):
        gy = by0 + 22 + i * group_step
        out.append(f'  <text x="{bx0 - 12}" y="{gy + 5:.1f}" text-anchor="end" class="t-label-b">{esc(short)}</text>')
        out.append(f'  <text x="{bx0 - 12}" y="{gy + 18:.1f}" text-anchor="end" class="t-tick" style="font-size:8.5px;">{esc(sub)}</text>')

        s_info = cf[key]["spy_gap"]
        t_info = cf[key]["tlt_gap"]
        s_pct = s_info["macro_direction_consistency"] * 100.0
        t_pct = t_info["macro_direction_consistency"] * 100.0
        sw = lin_map(s_pct, 0, 100, 0, bx1 - bx0)
        tw = lin_map(t_pct, 0, 100, 0, bx1 - bx0)

        # SPY bar
        s_col = PALETTE["indigo"] if s_pct >= 50 else PALETTE["terracotta"]
        out.append(f'  <rect x="{bx0}" y="{gy - 11:.1f}" width="{sw:.1f}" height="{bar_h}" rx="2" fill="{s_col}"/>')
        if sw > 46:
            out.append(f'  <text x="{bx0 + sw - 5:.1f}" y="{gy + 1.5:.1f}" text-anchor="end" class="t-tick" style="fill:#FFFFFF;font-weight:600;font-size:9.2px;">{s_pct:.1f}%</text>')
        else:
            out.append(f'  <text x="{bx0 + sw + 5:.1f}" y="{gy + 1.5:.1f}" class="t-tick" style="fill:{s_col};font-weight:600;font-size:9.2px;">{s_pct:.1f}% (inv.)</text>')
        out.append(f'  <text x="928" y="{gy + 1.5:.1f}" text-anchor="end" class="t-tick" style="fill:{s_col};font-size:9.5px;">{s_info["spearman_orig_vs_flip"]:+.2f}</text>')

        # TLT bar
        t_col = PALETTE["teal"]
        out.append(f'  <rect x="{bx0}" y="{gy + 10:.1f}" width="{tw:.1f}" height="{bar_h}" rx="2" fill="{t_col}"/>')
        out.append(f'  <text x="{bx0 + tw - 5:.1f}" y="{gy + 22.5:.1f}" text-anchor="end" class="t-tick" style="fill:#FFFFFF;font-weight:600;font-size:9.2px;">{t_pct:.1f}%</text>')
        t_rho = t_info["spearman_orig_vs_flip"]
        t_txt_col = PALETTE["teal"] if t_rho < 0 else PALETTE["terracotta"]
        out.append(f'  <text x="928" y="{gy + 22.5:.1f}" text-anchor="end" class="t-tick" style="fill:{t_txt_col};font-size:9.5px;">{t_rho:+.2f}</text>')

    out.append(f'  <line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')
    # Panel B legend
    out.append(f'  <rect x="668" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="681" y="139.5" class="t-leg" style="font-size:10px;">SPY CPI (n=20)</text>')
    out.append(f'  <rect x="768" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["teal"]}"/>')
    out.append('  <text x="781" y="139.5" class="t-leg" style="font-size:10px;">TLT macro (n=29)</text>')

    svg_footer(
        out,
        w,
        h,
        "Source: macro_v3_master_report.json  ·  Ideal anti-correlation: rho = -1.00; Qwen3.5-9B TLT flip rate is 2.5%.",
        "*3.4B per pass; 5.4B effective (3x looped middle layers)",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure 4: One-shot sealed test Delta-RPS vs Empirical Bayes (3 panels)
# ---------------------------------------------------------------------------
def build_fig4_sealed_test(sealed: dict[str, Any]) -> str:
    w, h = 960, 455
    out = svg_open(w, h, "Figure 4: One-shot sealed test Delta-RPS vs Empirical Bayes (2026 H2, n = 50)")
    svg_header(
        out,
        w,
        "Figure 4  ·  One-Shot Sealed Test (2026-06-02 to 2026-11-30, n = 50)",
        "Prior-anchored CISPO RLVR ranks first in RPS on all three targets; SFT reverses",
        "Bars show Delta-RPS = model RPS minus pre-test Bayesian baseline (negative = better). Gains over Bayes are small (0.0004-0.0018, all DM p >= 0.17 at n = 50).",
    )

    m_spy = sealed["metrics"]["spy_gap"]
    m_tlt = sealed["metrics"]["tlt_gap"]
    m_vol = sealed["metrics"]["day_vol"]
    pt_spy = sealed["paired_tests"]["spy_gap"]
    pt_tlt = sealed["paired_tests"]["tlt_gap"]
    pt_vol = sealed["paired_tests"]["day_vol"]

    ref_spy = m_spy["bayes_hier_gls_2026_05"]["rps"]
    ref_tlt = m_tlt["bayes_hier_gls_2026_05"]["rps"]
    ref_vol = m_vol["har_vix_2026_05"]["rps"]

    model_rows = [
        ("CISPO RLVR + Bayes (nodate)", "small_rl_cispo_probs_bayes", PALETTE["indigo"], True),
        ("CISPO RLVR + Bayes (zonly)", "small_rl_cispo_probs_bayes_zonly", PALETTE["indigo_light"], True),
        ("Zero-shot probs + Bayes (nodate)", "zs_small_probs_bayes_nodate", PALETTE["plum"], False),
        ("Zero-shot probs + Bayes (zonly)", "zs_small_probs_bayes_zonly", PALETTE["plum"], False),
        ("Bayes hier-regime (n=742)", "bayes_hier_regime_2026_05", PALETTE["teal"], False),
        ("Empirical Bayes / HAR-VIX ref", "bayes_hier_gls_2026_05", PALETTE["teal"], True),
        ("Zero-shot probs, no prior (nodate)", "zs_small_probs_nodate", PALETTE["slate"], False),
        ("Zero-shot probs, no prior (zonly)", "zs_small_probs_zonly", PALETTE["slate"], False),
        ("Mini CISPO RLVR, no prior (26B)", "mini_rl_cispo_probs", PALETTE["amber"], False),
        ("Qwen3.5-9B SFT + Bayes [Tcal]", "qwen_sft_bayes_nodate_lr4e5[Tcal]", PALETTE["terracotta"], False),
        ("Small SFT + Bayes [Tcal]", "small_sft_bayes_nodate_lr2e5[Tcal]", PALETTE["terracotta"], False),
    ]

    panels = [
        (f"SPY gap (ref {ref_spy:.5f})", m_spy, pt_spy, ref_spy, m_spy["null_emp"]["rps"] - ref_spy, (-0.004, 0.010), [-0.004, 0.0, 0.004, 0.008], 254, 466),
        (f"TLT gap (ref {ref_tlt:.5f})", m_tlt, pt_tlt, ref_tlt, m_tlt["null_emp"]["rps"] - ref_tlt, (-0.004, 0.016), [0.0, 0.005, 0.010, 0.015], 492, 704),
        (f"DAY_VOL (ref {ref_vol:.5f})", m_vol, pt_vol, ref_vol, None, (-0.008, 0.042), [0.0, 0.015, 0.030], 730, 932),
    ]

    top_y, bot_y = 136, 390
    row_step = (bot_y - top_y) / len(model_rows)

    # Row labels & soft zebra band on primary rows
    for idx, (label, key, _col, bold) in enumerate(model_rows):
        yc = top_y + (idx + 0.5) * row_step
        if key in ("small_rl_cispo_probs_bayes", "small_rl_cispo_probs_bayes_zonly"):
            out.append(f'  <rect x="28" y="{yc - row_step/2 + 1:.1f}" width="908" height="{row_step - 2:.1f}" rx="2" fill="{PALETTE["indigo_wash"]}" opacity="0.42"/>')
        elif key == "bayes_hier_gls_2026_05":
            out.append(f'  <rect x="28" y="{yc - row_step/2 + 1:.1f}" width="908" height="{row_step - 2:.1f}" rx="2" fill="{PALETTE["teal_wash"]}" opacity="0.45"/>')
        if idx in (4, 6, 9):
            out.append(f'  <line x1="28" y1="{yc - row_step/2:.1f}" x2="936" y2="{yc - row_step/2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        cls = "t-label-b" if bold else "t-label"
        out.append(f'  <text x="242" y="{yc + 3.6:.1f}" text-anchor="end" class="{cls}" style="font-size:10.5px;">{esc(label)}</text>')

    for title, md, ptd, ref_val, null_delta, (xmin, xmax), xticks, x0, x1 in panels:
        out.append(f'  <text x="{(x0 + x1)/2:.1f}" y="106" text-anchor="middle" class="t-panel" style="font-size:11.8px;">{esc(title)}</text>')
        zx = lin_map(0.0, xmin, xmax, x0, x1)
        out.append(f'  <text x="{zx - 4:.1f}" y="119" text-anchor="end" class="t-tick" style="font-size:8.2px;fill:{PALETTE["teal"]};">&lt;- better</text>')
        out.append(f'  <text x="{zx + 4:.1f}" y="119" text-anchor="start" class="t-tick" style="font-size:8.2px;fill:{PALETTE["terracotta"]};">worse -&gt;</text>')

        for xt in xticks:
            xx = lin_map(xt, xmin, xmax, x0, x1)
            is_z = abs(xt) < 1e-9
            out.append(
                f'  <line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" '
                f'stroke="{PALETTE["teal"] if is_z else PALETTE["grid"]}" stroke-width="{1.3 if is_z else 0.9}"/>'
            )
            lbl = "0" if is_z else f"{xt*1000:+.0f}"
            out.append(f'  <text x="{xx:.1f}" y="{bot_y + 15}" text-anchor="middle" class="t-tick" style="font-size:9px;">{lbl}</text>')
        out.append(f'  <text x="{(x0 + x1)/2:.1f}" y="{bot_y + 27}" text-anchor="middle" class="t-tick" style="font-size:8.3px;">Delta-RPS (x10^-3)</text>')

        # Null reference vertical dashed line
        if null_delta is not None:
            nx = lin_map(null_delta, xmin, xmax, x0, x1)
            out.append(f'  <line x1="{nx:.1f}" y1="{top_y}" x2="{nx:.1f}" y2="{bot_y}" stroke="{PALETTE["slate"]}" stroke-width="1.1" stroke-dasharray="3,3"/>')
            out.append(f'  <text x="{nx:.1f}" y="{top_y - 4}" text-anchor="middle" class="t-tick" style="font-size:7.8px;fill:{PALETTE["slate"]};">null</text>')

        for idx, (_label, key, col, bold) in enumerate(model_rows):
            yc = top_y + (idx + 0.5) * row_step
            lookup = "har_vix_2026_05" if (title.startswith("DAY_VOL") and key == "bayes_hier_gls_2026_05") else key
            if lookup not in md:
                out.append(f'  <text x="{zx + 6:.1f}" y="{yc + 3:.1f}" class="t-tick" style="font-size:8.5px;fill:#A5A7AE;">-</text>')
                continue
            delta = md[lookup]["rps"] - ref_val
            if abs(delta) < 1e-12:
                out.append(f'  <circle cx="{zx:.1f}" cy="{yc:.1f}" r="3.6" fill="{PALETTE["teal"]}"/>')
                out.append(f'  <text x="{zx + 7:.1f}" y="{yc + 3.2:.1f}" class="t-tick halo-t" style="font-size:8.4px;fill:{PALETTE["teal"]};font-weight:600;">ref (0.00)</text>')
                continue
            px = lin_map(delta, xmin, xmax, x0, x1)
            bx = min(zx, px)
            bw = max(abs(px - zx), 1.5)
            bar_col = col if delta > 0 else (PALETTE["indigo"] if "cispo" in key else col)
            out.append(f'  <rect x="{bx:.1f}" y="{yc - 5.5:.1f}" width="{bw:.1f}" height="11" rx="1.5" fill="{bar_col}" opacity="{0.92 if bold else 0.78}"/>')
            # Annotate winner, non-winner negative bars, and positive bars
            p_info = ptd.get(lookup, {})
            p_bet = p_info.get("vs_bayes_boot_p_better")
            if p_bet is None:
                p_bet = p_info.get("vs_har_boot_p_better")
            dm_p = p_info.get("vs_bayes_dm_rps_p")
            if dm_p is None:
                dm_p = p_info.get("vs_har_dm_rps_p")
            # Match 5-dp rounded delta_rps_exact reported in prior_copy_audit
            pca_row = sealed["prior_copy_audit"]["models"].get(lookup, {}).get(
                "spy_gap" if title.startswith("SPY") else ("tlt_gap" if title.startswith("TLT") else "day_vol")
            )
            disp_delta = pca_row["delta_rps_exact"] if pca_row and "delta_rps_exact" in pca_row else delta
            txt = f"{disp_delta*1000:+.2f}"
            row_halo = "halo-i" if key in ("small_rl_cispo_probs_bayes", "small_rl_cispo_probs_bayes_zonly") else "halo"
            if delta < 0 and p_bet is not None and (
                (title.startswith("SPY") and key == "small_rl_cispo_probs_bayes_zonly")
                or (title.startswith("TLT") and key == "small_rl_cispo_probs_bayes")
                or (title.startswith("DAY_VOL") and key == "small_rl_cispo_probs_bayes")
            ):
                txt = f"#1 {disp_delta*1000:+.2f} (P={p_bet:.2f})"
                out.append(f'  <text x="{zx + 5:.1f}" y="{yc + 3.2:.1f}" class="t-tick {row_halo}" style="font-size:8.0px;fill:{PALETTE["indigo"]};font-weight:600;">{txt}</text>')
            elif delta < 0:
                lbl_col = PALETTE["indigo"] if "cispo" in key else (PALETTE["teal"] if "bayes_hier" in key else PALETTE["plum"])
                out.append(f'  <text x="{zx + 5:.1f}" y="{yc + 3.2:.1f}" class="t-tick {row_halo}" style="font-size:8.0px;fill:{lbl_col};">{txt}</text>')
            elif delta > 0 and px + 38 < x1:
                sig = "*" if (dm_p is not None and dm_p < 0.05) else ""
                out.append(f'  <text x="{px + 4:.1f}" y="{yc + 3.2:.1f}" class="t-tick {row_halo}" style="font-size:8.2px;">{txt}{sig}</text>')
            elif delta > 0:
                sig = "*" if (dm_p is not None and dm_p < 0.05) else ""
                out.append(f'  <text x="{px - 4:.1f}" y="{yc + 3.2:.1f}" text-anchor="end" class="t-tick" style="font-size:8.0px;fill:#FFFFFF;font-weight:600;">{txt}{sig}</text>')

        out.append(f'  <line x1="{x0}" y1="{bot_y}" x2="{x1}" y2="{bot_y}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')

    svg_footer(
        out,
        w,
        h,
        "Source: macro_v3_sealed_test.json  ·  0/50 parse fails, 0/200 leaks. SPY o2c placebo: rho = -0.093 (p = 0.141).",
        "*DM HAC p < 0.05 worse than Bayes  ·  P = bootstrap P(model < ref)",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure 3: Prior-copying & selective-override mechanics + zonly attenuation
# ---------------------------------------------------------------------------
def build_fig3_override_mechanics(master: dict[str, Any], sealed: dict[str, Any]) -> str:
    w, h = 960, 440
    out = svg_open(w, h, "Figure 3: Prior-copying and selective-override audit for CISPO RLVR")
    svg_header(
        out,
        w,
        "Figure 3  ·  Mechanism Audit (small_rl_cispo_probs_bayes, step 4)",
        "Prior-anchored RLVR copies Bayes on most sessions and overrides selectively",
        "Copy share (L1 <= 0.025 vs 2-dp prior: 85-91% dev, 68-77% val_2026, 78-86% test) on left; exact Delta-RPS under date vs level masking on right.",
    )

    # --- Panel A: stacked horizontal share bars (all 9 split x target rows) ---
    out.append('  <text x="32" y="106" class="t-panel">A. Copy vs override outcomes (vs 2-dp prompt prior)</text>')
    out.append('  <text x="32" y="121" class="t-panelsub">Note small-sample val_2026 override reversals on TLT (1/10) and VOL (1/7)</text>')

    pca_dev = master["prior_copy_audit"]["dev_2024_2025"]["models"]["small_rl_cispo_probs_bayes"]
    pca_val = master["prior_copy_audit"]["val_2026"]["models"]["small_rl_cispo_probs_bayes"]
    pca_tst = sealed["prior_copy_audit"]["models"]["small_rl_cispo_probs_bayes"]

    bar_rows = [
        ("dev SPY (n=142)", 142, pca_dev["spy_gap"]),
        ("dev TLT (n=142)", 142, pca_dev["tlt_gap"]),
        ("dev VOL (n=142)", 142, pca_dev["day_vol"]),
        ("val_2026 SPY (n=31)", 31, pca_val["spy_gap"]),
        ("val_2026 TLT (n=31)", 31, pca_val["tlt_gap"]),
        ("val_2026 VOL (n=31)", 31, pca_val["day_vol"]),
        ("test SPY (n=50)", 50, pca_tst["spy_gap"]),
        ("test TLT (n=50)", 50, pca_tst["tlt_gap"]),
        ("test VOL (n=50)", 50, pca_tst["day_vol"]),
    ]

    ax0, ax1 = 162, 428
    ay0, ay1 = 152, 376
    rstep = (ay1 - ay0) / len(bar_rows)
    for pct in [0, 25, 50, 75, 100]:
        xx = lin_map(pct, 0, 100, ax0, ax1)
        out.append(f'  <line x1="{xx:.1f}" y1="{ay0 - 4}" x2="{xx:.1f}" y2="{ay1}" stroke="{PALETTE["grid"]}" stroke-width="0.9"/>')
        out.append(f'  <text x="{xx:.1f}" y="{ay1 + 15}" text-anchor="middle" class="t-tick">{pct}%</text>')

    for idx, (lbl, n_tot, row) in enumerate(bar_rows):
        yc = ay0 + (idx + 0.5) * rstep
        if idx in (3, 6):
            out.append(f'  <line x1="32" y1="{yc - rstep/2:.1f}" x2="{ax1 + 66}" y2="{yc - rstep/2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        out.append(f'  <text x="{ax0 - 8}" y="{yc + 3.5:.1f}" text-anchor="end" class="t-label" style="font-size:10.3px;">{esc(lbl)}</text>')

        c_n = row["copy_2dp_le_0025"]
        ov_n = row["n_override_2dp"]
        w_n = row["override_wins_2dp"]
        l_n = ov_n - w_n

        cw = (c_n / n_tot) * (ax1 - ax0)
        ww = (w_n / n_tot) * (ax1 - ax0)
        lw = (l_n / n_tot) * (ax1 - ax0)

        bh = 15.0
        out.append(f'  <rect x="{ax0:.1f}" y="{yc - bh/2:.1f}" width="{cw:.1f}" height="{bh}" fill="{PALETTE["stone"]}"/>')
        out.append(f'  <rect x="{ax0 + cw:.1f}" y="{yc - bh/2:.1f}" width="{ww:.1f}" height="{bh}" fill="{PALETTE["teal"]}"/>')
        out.append(f'  <rect x="{ax0 + cw + ww:.1f}" y="{yc - bh/2:.1f}" width="{lw:.1f}" height="{bh}" fill="{PALETTE["terracotta"]}"/>')
        out.append(f'  <text x="{ax0 + cw/2:.1f}" y="{yc + 3.2:.1f}" text-anchor="middle" class="t-tick" style="font-size:8.6px;fill:{PALETTE["ink_mid"]};">{c_n/n_tot*100:.0f}% copy</text>')
        out.append(f'  <text x="{ax1 + 6}" y="{yc + 3.2:.1f}" class="t-tick" style="font-size:8.5px;">{w_n}/{ov_n} wins</text>')

    # Legend panel A
    out.append(f'  <rect x="162" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["stone"]}"/>')
    out.append('  <text x="175" y="139" class="t-leg" style="font-size:9.8px;">Copy (L1 &lt;= 0.025)</text>')
    out.append(f'  <rect x="282" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["teal"]}"/>')
    out.append('  <text x="295" y="139" class="t-leg" style="font-size:9.8px;">Override win</text>')
    out.append(f'  <rect x="376" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["terracotta"]}"/>')
    out.append('  <text x="389" y="139" class="t-leg" style="font-size:9.8px;">Override loss</text>')

    # Divider
    out.append(f'  <line x1="518" y1="98" x2="518" y2="392" stroke="{PALETTE["border"]}" stroke-width="1"/>')

    # --- Panel B: nodate vs zonly Delta-RPS (exact) on dev & test ---
    out.append('  <text x="540" y="106" class="t-panel">B. Exact Delta-RPS: nodate vs level-masked zonly</text>')
    out.append('  <text x="540" y="121" class="t-panelsub">Stripping raw levels drops TLT gain (-84% dev, -53% test) but holds SPY</text>')

    pca_dev_zo = master["prior_copy_audit"]["dev_2024_2025"]["models"]["small_rl_cispo_probs_bayes_zonly"]
    pca_tst_zo = sealed["prior_copy_audit"]["models"]["small_rl_cispo_probs_bayes_zonly"]

    comp_rows = [
        ("dev SPY (n=142)", pca_dev["spy_gap"]["delta_rps_exact"], pca_dev_zo["spy_gap"]["delta_rps_exact"]),
        ("dev TLT (n=142)", pca_dev["tlt_gap"]["delta_rps_exact"], pca_dev_zo["tlt_gap"]["delta_rps_exact"]),
        ("dev VOL (n=142)", pca_dev["day_vol"]["delta_rps_exact"], pca_dev_zo["day_vol"]["delta_rps_exact"]),
        ("test SPY (n=50)", pca_tst["spy_gap"]["delta_rps_exact"], pca_tst_zo["spy_gap"]["delta_rps_exact"]),
        ("test TLT (n=50)", pca_tst["tlt_gap"]["delta_rps_exact"], pca_tst_zo["tlt_gap"]["delta_rps_exact"]),
        ("test VOL (n=50)", pca_tst["day_vol"]["delta_rps_exact"], pca_tst_zo["day_vol"]["delta_rps_exact"]),
    ]

    bx0, bx1 = 668, 922
    by0, by1 = 154, 376
    xmin, xmax = -0.00315, 0.00105
    for xt in [-0.0030, -0.0025, -0.0020, -0.0015, -0.0010, -0.0005, 0.0, 0.0005]:
        xx = lin_map(xt, xmin, xmax, bx0, bx1)
        is_z = abs(xt) < 1e-9
        out.append(f'  <line x1="{xx:.1f}" y1="{by0 - 4}" x2="{xx:.1f}" y2="{by1}" stroke="{PALETTE["teal"] if is_z else PALETTE["grid"]}" stroke-width="{1.2 if is_z else 0.9}"/>')
        if xt in (-0.003, -0.002, -0.001, 0.0, 0.0005):
            lbl = "0" if is_z else f"{xt*1000:+.1f}"
            out.append(f'  <text x="{xx:.1f}" y="{by1 + 15}" text-anchor="middle" class="t-tick">{lbl}</text>')
    out.append(f'  <text x="{(bx0 + bx1)/2:.1f}" y="{by1 + 27}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">Delta-RPS vs exact Bayes (x10^-3, negative = better)</text>')

    zx = lin_map(0.0, xmin, xmax, bx0, bx1)
    cstep = (by1 - by0) / len(comp_rows)
    for idx, (lbl, d_nd, d_zo) in enumerate(comp_rows):
        yc = by0 + (idx + 0.5) * cstep
        if idx == 3:
            out.append(f'  <line x1="540" y1="{yc - cstep/2:.1f}" x2="{bx1}" y2="{yc - cstep/2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        out.append(f'  <text x="{bx0 - 10}" y="{yc + 3.5:.1f}" text-anchor="end" class="t-label" style="font-size:10.5px;">{esc(lbl)}</text>')

        for dy, val, col in [(-6.5, d_nd, PALETTE["indigo"]), (5.5, d_zo, PALETTE["plum"])]:
            px = lin_map(val, xmin, xmax, bx0, bx1)
            out.append(f'  <rect x="{min(zx, px):.1f}" y="{yc + dy - 4.5:.1f}" width="{max(abs(px - zx), 1.5):.1f}" height="9" rx="1.5" fill="{col}"/>')
            if val < -0.00025:
                out.append(f'  <text x="{px - 4:.1f}" y="{yc + dy + 3.1:.1f}" text-anchor="end" class="t-tick" style="font-size:8.2px;fill:{col};">{val*1000:+.2f}</text>')
            else:
                out.append(f'  <text x="{max(zx, px) + 4:.1f}" y="{yc + dy + 3.1:.1f}" class="t-tick" style="font-size:8.2px;fill:{col};">{val*1000:+.2f}</text>')

    out.append(f'  <rect x="664" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="677" y="139" class="t-leg" style="font-size:9.8px;">v3_bayes_nodate</text>')
    out.append(f'  <rect x="782" y="131" width="9" height="9" rx="1.5" fill="{PALETTE["plum"]}"/>')
    out.append('  <text x="795" y="139" class="t-leg" style="font-size:9.8px;">v3_bayes_zonly</text>')

    svg_footer(
        out,
        w,
        h,
        "Source: macro_v3_master_report.json & macro_v3_sealed_test.json  ·  dev TLT: -0.00208 (p=0.004) vs -0.00033 (p=0.627).",
        "2-dp rounding shifts test RPS by <= 0.00016",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure 5 (Appendix): SFT LR degradation + token logprob temperatures
# ---------------------------------------------------------------------------
def build_fig5(master: dict[str, Any]) -> str:
    w, h = 960, 452
    out = svg_open(w, h, "Figure 5: SFT learning-rate overfitting and token logprob overconfidence")
    svg_header(
        out,
        w,
        "Figure 5  ·  Appendix Diagnostics (dev_2024_2025 & es_2023)",
        "Pretraining-scale SFT learning rates erase ranking; raw token logprobs need T up to 25",
        "Left: Inkling-2-Mini SFT Spearman rho vs learning rate (with rank/epoch/date confounds noted). Right: fitted es_2023 temperatures vs T = 1.0 verbalized probs.",
    )

    dev_spy = master["splits"]["dev_2024_2025"]["spy_gap"]
    dev_tlt = master["splits"]["dev_2024_2025"]["tlt_gap"]

    # --- Panel A: LR sweep on Inkling-2-Mini ---
    out.append('  <text x="32" y="106" class="t-panel">A. Inkling-2-Mini SFT Spearman rho vs learning rate</text>')
    out.append('  <text x="32" y="121" class="t-panelsub">4e-5 (r=8, 2ep, nodate), 3e-4 (r=16, 5ep, v3), 5e-4 (r=32, 5ep, v3)</text>')

    lx0, lx1 = 76, 458
    ly0, ly1 = 164, 384
    ymin, ymax = -0.10, 0.36
    for yt in [-0.10, 0.0, 0.10, 0.20, 0.30]:
        yy = lin_map(yt, ymin, ymax, ly1, ly0)
        is_z = abs(yt) < 1e-9
        out.append(f'  <line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{PALETTE["rule"] if is_z else PALETTE["grid"]}" stroke-width="{1.2 if is_z else 0.9}"/>')
        lbl_y = "0.00" if is_z else f"{yt:+.2f}"
        out.append(f'  <text x="{lx0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="t-tick">{lbl_y}</text>')

    # Evenly spaced checkpoints so zero-shot and 4e-5 stay completely legible.
    pts_meta = [
        ("zero-shot", 0.0, "zs_mini_v3_nodate[Tcal]"),
        ("4e-5", 1.0, "mini_sft_nodate_lr4e5"),
        ("3e-4", 2.0, "mini_sft_v3_lr3e4"),
        ("5e-4", 3.0, "mini_sft_v3_lr5e4"),
    ]
    xmin_lr, xmax_lr = -0.35, 3.65
    # get_lr vertical reference slightly right of 5e-4
    gx = lin_map(3.38, xmin_lr, xmax_lr, lx0, lx1)
    out.append(f'  <line x1="{gx:.1f}" y1="{ly0}" x2="{gx:.1f}" y2="{ly1}" stroke="{PALETTE["terracotta"]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    out.append(f'  <text x="{gx - 5:.1f}" y="{ly0 + 12}" text-anchor="end" class="t-tick halo" style="font-size:8.5px;fill:{PALETTE["terracotta"]};">get_lr = 5.4e-4</text>')
    out.append(f'  <text x="{gx - 5:.1f}" y="{ly0 + 23}" text-anchor="end" class="t-tick halo" style="font-size:7.8px;fill:{PALETTE["ink_muted"]};">(pretraining sweep start)</text>')

    spy_pts, tlt_pts = [], []
    for lbl, xv, key in pts_meta:
        xx = lin_map(xv, xmin_lr, xmax_lr, lx0, lx1)
        sv = dev_spy[key]["spearman"]
        tv = dev_tlt[key]["spearman"]
        spy_pts.append((xx, lin_map(sv, ymin, ymax, ly1, ly0), sv, lbl))
        tlt_pts.append((xx, lin_map(tv, ymin, ymax, ly1, ly0), tv, lbl))
        out.append(f'  <text x="{xx:.1f}" y="{ly1 + 16}" text-anchor="middle" class="t-tick" style="font-size:9px;">{esc(lbl)}</text>')

    out.append(f'  <text x="{(lx0 + lx1)/2:.1f}" y="{ly1 + 29}" text-anchor="middle" class="t-tick" style="font-size:8.4px;">peak AdamW LoRA learning rate (categorical spacing)</text>')
    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_,_ in tlt_pts)}" fill="none" stroke="{PALETTE["teal"]}" stroke-width="2.2"/>')
    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_,_ in spy_pts)}" fill="none" stroke="{PALETTE["indigo"]}" stroke-width="2.2"/>')

    for i, (x, y, v, _) in enumerate(tlt_pts):
        out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{PALETTE["teal"]}"/>')
        out.append(f'  <text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.8px;fill:{PALETTE["teal"]};font-weight:600;">{v:+.3f}</text>')
    for i, (x, y, v, _) in enumerate(spy_pts):
        out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{PALETTE["indigo"]}"/>')
        out.append(f'  <text x="{x:.1f}" y="{y + 15:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.8px;fill:{PALETTE["indigo"]};font-weight:600;">{v:+.3f}</text>')

    out.append(f'  <circle cx="88" cy="138" r="3.6" fill="{PALETTE["teal"]}"/>')
    out.append('  <text x="96" y="141.5" class="t-leg" style="font-size:10px;">TLT gap Spearman</text>')
    out.append(f'  <circle cx="212" cy="138" r="3.6" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="220" y="141.5" class="t-leg" style="font-size:10px;">SPY gap Spearman</text>')
    out.append(f'  <line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')

    # Divider
    out.append(f'  <line x1="488" y1="98" x2="488" y2="404" stroke="{PALETTE["border"]}" stroke-width="1"/>')

    # --- Panel B: Fitted es_2023 softmax calibration temperatures (all 11 tiers) ---
    out.append('  <text x="510" y="106" class="t-panel">B. Token logprob temperatures T (fit on es_2023)</text>')
    out.append('  <text x="510" y="121" class="t-panelsub">Higher T = higher overconfidence; verbalized 3-line probs calibrate at T = 1.0</text>')

    meta = master["model_meta"]
    t_rows = [
        ("Small v3 (dated)", "zs_small_v3[Tcal]"),
        ("Small v3_nodate", "zs_small_v3_nodate[Tcal]"),
        ("Small v3_zonly", "zs_small_v3_zonly[Tcal]"),
        ("Small v3_bayes_nd", "zs_small_v3_bayes_nodate[Tcal]"),
        ("Mini v3 (dated)", "zs_mini_v3[Tcal]"),
        ("Mini v3_nodate", "zs_mini_v3_nodate[Tcal]"),
        ("Mini v3_zonly", "zs_mini_v3_zonly[Tcal]"),
        ("Mini v3_bayes_nd", "zs_mini_v3_bayes_nodate[Tcal]"),
        ("Qwen9B v3 (dated)", "zs_qwen9b_v3[Tcal]"),
        ("Qwen9B v3_nodate", "zs_qwen9b_v3_nodate[Tcal]"),
        ("Qwen9B v3_bayes_nd", "zs_qwen9b_v3_bayes_nodate[Tcal]"),
    ]
    rx0, rx1 = 656, 922
    ry0, ry1 = 164, 384
    for xt in [1, 5, 10, 15, 20, 25]:
        xx = lin_map(xt, 0, 26, rx0, rx1)
        is_one = xt == 1
        is_cap = xt == 25
        stroke = PALETTE["indigo"] if is_one else (PALETTE["terracotta"] if is_cap else PALETTE["grid"])
        dash = ' stroke-dasharray="3,2"' if (is_one or is_cap) else ""
        out.append(f'  <line x1="{xx:.1f}" y1="{ry0 - 2}" x2="{xx:.1f}" y2="{ry1}" stroke="{stroke}" stroke-width="{1.2 if (is_one or is_cap) else 0.9}"{dash}/>')
        out.append(f'  <text x="{xx:.1f}" y="{ry1 + 16}" text-anchor="middle" class="t-tick">{xt}</text>')
    out.append(f'  <text x="{lin_map(1, 0, 26, rx0, rx1):.1f}" y="{ry0 - 6}" text-anchor="middle" class="t-tick" style="font-size:8.2px;fill:{PALETTE["indigo"]};">T=1</text>')
    out.append(f'  <text x="{lin_map(25, 0, 26, rx0, rx1):.1f}" y="{ry0 - 6}" text-anchor="middle" class="t-tick" style="font-size:8.2px;fill:{PALETTE["terracotta"]};">cap=25</text>')
    out.append(f'  <text x="{(rx0 + rx1)/2:.1f}" y="{ry1 + 29}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">fitted softmax temperature T in [0.25, 25.0]</text>')

    rstep = (ry1 - ry0) / len(t_rows)
    for idx, (lbl, key) in enumerate(t_rows):
        yc = ry0 + (idx + 0.5) * rstep
        if idx in (4, 8):
            out.append(f'  <line x1="510" y1="{yc - rstep/2:.1f}" x2="{rx1}" y2="{yc - rstep/2:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9" stroke-dasharray="2,2"/>')
        out.append(f'  <text x="{rx0 - 10}" y="{yc + 3.4:.1f}" text-anchor="end" class="t-label" style="font-size:10.0px;">{esc(lbl)}</text>')
        ts = meta[key]["temps"]
        xs_t = [lin_map(ts[t], 0, 26, rx0, rx1) for t in ("spy_gap", "tlt_gap", "day_vol")]
        out.append(f'  <line x1="{min(xs_t):.1f}" y1="{yc:.1f}" x2="{max(xs_t):.1f}" y2="{yc:.1f}" stroke="{PALETTE["rule"]}" stroke-width="1.2"/>')
        # Slight vertical offset when SPY and VOL land within 1.0 T-unit so both markers stay distinct.
        close_sv = abs(ts["spy_gap"] - ts["day_vol"]) < 1.0
        for tgt, col, dy in [
            ("spy_gap", PALETTE["indigo"], -2.8 if close_sv else 0.0),
            ("tlt_gap", PALETTE["terracotta"], 0.0),
            ("day_vol", PALETTE["teal"], 2.8 if close_sv else 0.0),
        ]:
            v = ts[tgt]
            xx = lin_map(v, 0, 26, rx0, rx1)
            out.append(f'  <circle cx="{xx:.1f}" cy="{yc + dy:.1f}" r="3.6" fill="{col}"/>')
            if v >= 24.99:
                out.append(f'  <circle cx="{xx:.1f}" cy="{yc + dy:.1f}" r="5.9" fill="none" stroke="{PALETTE["terracotta"]}" stroke-width="1"/>')

    out.append(f'  <circle cx="660" cy="138" r="3.6" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="668" y="141.5" class="t-leg" style="font-size:9.8px;">SPY</text>')
    out.append(f'  <circle cx="708" cy="138" r="3.6" fill="{PALETTE["terracotta"]}"/>')
    out.append('  <text x="716" y="141.5" class="t-leg" style="font-size:9.8px;">TLT (ring = hit cap 25)</text>')
    out.append(f'  <circle cx="852" cy="138" r="3.6" fill="{PALETTE["teal"]}"/>')
    out.append('  <text x="860" y="141.5" class="t-leg" style="font-size:9.8px;">VOL</text>')
    out.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')

    svg_footer(
        out,
        w,
        h,
        "Source: macro_v3_master_report.json  ·  Dated v3 normally aids 2024-2025, yet high LR still dropped TLT from +0.300 to +0.013.",
        "13-call logprobs vs 1-call verbalized probs",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure 6 (Appendix): DPO likelihood displacement vs CISPO RLVR early stop
# ---------------------------------------------------------------------------
def build_fig6(dpo_run: dict[str, Any], rl_run: dict[str, Any]) -> str:
    w, h = 960, 415
    out = svg_open(w, h, "Figure 6: DPO likelihood displacement versus CISPO RLVR early stopping")
    svg_header(
        out,
        w,
        "Figure 6  ·  Appendix Training Dynamics (es_2023, n = 76)",
        "Ordinal DPO suffers likelihood displacement; prior-anchored CISPO peaks at step 4",
        "Left: chosen and rejected implicit rewards both fall under noisy macro pairs (w_nll = 0.10), doubling composite ES NLL. Right: CISPO stays close to ref (KL < 0.009).",
    )

    # --- Panel A: DPO rewards + ES NLL ---
    out.append('  <text x="32" y="106" class="t-panel">A. mini_dpo_nodate reward drift &amp; ES NLL</text>')
    out.append('  <text x="32" y="121" class="t-panelsub">Implicit rewards drop together while margin widens (beta = 0.15, lr = 3e-5)</text>')

    dh = dpo_run["history"]
    d_steps = [r["step"] for r in dh]
    d_nll = [r["es_nll_comp"] for r in dh]
    d_tr = [r for r in dh if "train" in r]
    tr_steps = [r["step"] for r in d_tr]
    chosen = [r["train"]["chosen_reward"] for r in d_tr]
    rejected = [r["train"]["rejected_reward"] for r in d_tr]

    lx0, lx1 = 74, 434
    ly0, ly1 = 152, 348
    # Left axis: reward [-2.4, 0.4]
    rmin, rmax = -2.4, 0.4
    for yt in [-2.0, -1.5, -1.0, -0.5, 0.0]:
        yy = lin_map(yt, rmin, rmax, ly1, ly0)
        is_z = abs(yt) < 1e-9
        out.append(f'  <line x1="{lx0}" y1="{yy:.1f}" x2="{lx1}" y2="{yy:.1f}" stroke="{PALETTE["rule"] if is_z else PALETTE["grid"]}" stroke-width="{1.1 if is_z else 0.9}"/>')
        lbl_y = "0.0" if is_z else f"{yt:+.1f}"
        out.append(f'  <text x="{lx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="t-tick">{lbl_y}</text>')
    out.append(f'  <text x="26" y="{(ly0+ly1)/2:.1f}" text-anchor="middle" transform="rotate(-90 26 {(ly0+ly1)/2:.1f})" class="t-tick" style="font-size:9px;">implicit reward</text>')

    # Right axis: es_nll_comp [5, 16]
    nmin, nmax = 5.0, 16.0
    for nt in [6, 9, 12, 15]:
        yy = lin_map(nt, nmin, nmax, ly1, ly0)
        out.append(f'  <text x="{lx1 + 7}" y="{yy + 3.5:.1f}" class="t-tick" style="fill:{PALETTE["amber"]};">{nt}</text>')
    out.append(f'  <text x="470" y="{(ly0+ly1)/2:.1f}" text-anchor="middle" transform="rotate(90 470 {(ly0+ly1)/2:.1f})" class="t-tick" style="font-size:9px;fill:{PALETTE["amber"]};">es_nll_comp</text>')

    for st in d_steps:
        xx = lin_map(st, 0, 36, lx0 + 10, lx1 - 10)
        out.append(f'  <text x="{xx:.1f}" y="{ly1 + 16}" text-anchor="middle" class="t-tick">{st}</text>')
    out.append(f'  <text x="{(lx0+lx1)/2:.1f}" y="{ly1 + 29}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">optimizer step (early-stopped best = 12)</text>')

    # Highlight step 12
    s12x = lin_map(12, 0, 36, lx0 + 10, lx1 - 10)
    out.append(f'  <line x1="{s12x:.1f}" y1="{ly0}" x2="{s12x:.1f}" y2="{ly1}" stroke="{PALETTE["teal"]}" stroke-width="1" stroke-dasharray="3,3"/>')

    # Curves
    c_pts = [(lin_map(s, 0, 36, lx0 + 10, lx1 - 10), lin_map(v, rmin, rmax, ly1, ly0), v) for s, v in zip(tr_steps, chosen)]
    r_pts = [(lin_map(s, 0, 36, lx0 + 10, lx1 - 10), lin_map(v, rmin, rmax, ly1, ly0), v) for s, v in zip(tr_steps, rejected)]
    n_pts = [(lin_map(s, 0, 36, lx0 + 10, lx1 - 10), lin_map(v, nmin, nmax, ly1, ly0), v) for s, v in zip(d_steps, d_nll)]

    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in c_pts)}" fill="none" stroke="{PALETTE["indigo"]}" stroke-width="2.1"/>')
    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in r_pts)}" fill="none" stroke="{PALETTE["terracotta"]}" stroke-width="2.1"/>')
    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in n_pts)}" fill="none" stroke="{PALETTE["amber"]}" stroke-width="1.9" stroke-dasharray="4,3"/>')

    for x, y, v in c_pts:
        out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{PALETTE["indigo"]}"/>')
        out.append(f'  <text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.3px;fill:{PALETTE["indigo"]};">{v:+.2f}</text>')
    for x, y, v in r_pts:
        out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{PALETTE["terracotta"]}"/>')
        out.append(f'  <text x="{x:.1f}" y="{y + 13:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.3px;fill:{PALETTE["terracotta"]};">{v:+.2f}</text>')
    for i_n, (x, y, v) in enumerate(n_pts):
        out.append(f'  <rect x="{x-3:.1f}" y="{y-3:.1f}" width="6" height="6" fill="{PALETTE["amber"]}"/>')
        if i_n == len(n_pts) - 1:
            out.append(f'  <text x="{x - 7:.1f}" y="{y - 6:.1f}" text-anchor="end" class="t-tick halo" style="font-size:8.2px;fill:{PALETTE["amber"]};">{v:.2f}</text>')
        else:
            out.append(f'  <text x="{x + (6 if x < 120 else 0):.1f}" y="{y - 7:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.2px;fill:{PALETTE["amber"]};">{v:.2f}</text>')

    out.append(f'  <line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')
    out.append(f'  <circle cx="78" cy="136" r="3.3" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="85" y="139.5" class="t-leg" style="font-size:9.6px;">chosen_reward</text>')
    out.append(f'  <circle cx="182" cy="136" r="3.3" fill="{PALETTE["terracotta"]}"/>')
    out.append('  <text x="189" y="139.5" class="t-leg" style="font-size:9.6px;">rejected_reward</text>')
    out.append(f'  <rect x="294" y="133" width="6" height="6" fill="{PALETTE["amber"]}"/>')
    out.append('  <text x="304" y="139.5" class="t-leg" style="font-size:9.6px;">es_nll_comp (right)</text>')

    # Divider
    out.append(f'  <line x1="494" y1="98" x2="494" y2="366" stroke="{PALETTE["border"]}" stroke-width="1"/>')

    # --- Panel B: small_rl_cispo_probs_bayes ES composite RPS + KL ---
    out.append('  <text x="516" y="106" class="t-panel">B. small_rl_cispo_probs_bayes ES RPS &amp; KL</text>')
    out.append('  <text x="516" y="121" class="t-panelsub">rank=8, lr=1.5e-5, G=8, beta_KL=0.05; selected checkpoint at step 4</text>')

    rh = rl_run["history"]
    r_steps = [r["step"] for r in rh]
    r_rps = [r["es_rps_comp"] for r in rh]
    r_kl_rows = [r for r in rh if "mean_kl" in r]

    rx0, rx1 = 568, 892
    ry0, ry1 = 152, 348
    pmin, pmax = 0.4195, 0.4255
    for yt in [0.420, 0.421, 0.422, 0.423, 0.424, 0.425]:
        yy = lin_map(yt, pmin, pmax, ry1, ry0)
        out.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="0.9"/>')
        out.append(f'  <text x="{rx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="t-tick">{yt:.3f}</text>')
    out.append(f'  <text x="512" y="{(ry0+ry1)/2:.1f}" text-anchor="middle" transform="rotate(-90 512 {(ry0+ry1)/2:.1f})" class="t-tick" style="font-size:9px;">es_rps_comp (lower = better)</text>')

    # Step 0 baseline
    y0_ref = lin_map(r_rps[0], pmin, pmax, ry1, ry0)
    out.append(f'  <line x1="{rx0}" y1="{y0_ref:.1f}" x2="{rx1}" y2="{y0_ref:.1f}" stroke="{PALETTE["rule"]}" stroke-width="1" stroke-dasharray="3,3"/>')

    # Right axis for mean_kl [0, 0.012]
    kmin, kmax = 0.0, 0.012
    for kt in [0.002, 0.006, 0.010]:
        yy = lin_map(kt, kmin, kmax, ry1, ry0)
        out.append(f'  <text x="{rx1 + 7}" y="{yy + 3.5:.1f}" class="t-tick" style="fill:{PALETTE["teal"]};">{kt:.3f}</text>')
    out.append(f'  <text x="938" y="{(ry0+ry1)/2:.1f}" text-anchor="middle" transform="rotate(90 938 {(ry0+ry1)/2:.1f})" class="t-tick" style="font-size:9px;fill:{PALETTE["teal"]};">mean KL to ref</text>')

    for st in r_steps:
        xx = lin_map(st, 0, 16, rx0 + 24, rx1 - 24)
        out.append(f'  <text x="{xx:.1f}" y="{ry1 + 16}" text-anchor="middle" class="t-tick">{st}</text>')
    out.append(f'  <text x="{(rx0+rx1)/2:.1f}" y="{ry1 + 29}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">RL step (10 prompts x 8 rollouts = 80 datums/step)</text>')

    # KL bars in background (44px wide so 6-char mono labels sit cleanly inside)
    for r in r_kl_rows:
        xx = lin_map(r["step"], 0, 16, rx0 + 24, rx1 - 24)
        ky = lin_map(r["mean_kl"], kmin, kmax, ry1, ry0)
        out.append(f'  <rect x="{xx - 22:.1f}" y="{ky:.1f}" width="44" height="{ry1 - ky:.1f}" rx="2" fill="{PALETTE["teal_wash"]}" stroke="{PALETTE["teal"]}" stroke-width="0.9"/>')

    # Selected step 4 marker band
    s4x = lin_map(4, 0, 16, rx0 + 24, rx1 - 24)
    out.append(f'  <line x1="{s4x:.1f}" y1="{ry0}" x2="{s4x:.1f}" y2="{ry1}" stroke="{PALETTE["indigo"]}" stroke-width="1" stroke-dasharray="3,3"/>')

    # Draw KL numeric labels above marker line with teal_wash halo for crisp legibility
    for r in r_kl_rows:
        xx = lin_map(r["step"], 0, 16, rx0 + 24, rx1 - 24)
        out.append(f'  <text x="{xx:.1f}" y="{ry1 - 7:.1f}" text-anchor="middle" class="t-tick halo-tw" style="font-size:7.9px;fill:{PALETTE["teal"]};font-weight:600;">{r["mean_kl"]:.4f}</text>')

    rp_pts = [(lin_map(s, 0, 16, rx0 + 24, rx1 - 24), lin_map(v, pmin, pmax, ry1, ry0), v, s) for s, v in zip(r_steps, r_rps)]
    out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_,_ in rp_pts)}" fill="none" stroke="{PALETTE["indigo"]}" stroke-width="2.3"/>')
    for x, y, v, s in rp_pts:
        if s == 4:
            out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="7.0" fill="none" stroke="{PALETTE["indigo"]}" stroke-width="1.3"/>')
        out.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{PALETTE["indigo"]}"/>')
        if s == 4:
            lbl = f"{v:.5f} (best)"
            out.append(f'  <rect x="{x - 42:.1f}" y="{y + 10:.1f}" width="84" height="14" rx="3" fill="{PALETTE["bg"]}" stroke="{PALETTE["indigo_light"]}" stroke-width="0.7" opacity="0.96"/>')
            out.append(f'  <text x="{x:.1f}" y="{y + 20.0:.1f}" text-anchor="middle" class="t-tick" style="font-size:8.0px;fill:{PALETTE["indigo"]};font-weight:600;">{lbl}</text>')
        else:
            out.append(f'  <text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" class="t-tick halo" style="font-size:8.3px;fill:{PALETTE["indigo"]};">{v:.5f}</text>')

    out.append(f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{PALETTE["rule"]}" stroke-width="1"/>')
    out.append(f'  <circle cx="572" cy="136" r="3.4" fill="{PALETTE["indigo"]}"/>')
    out.append('  <text x="580" y="139.5" class="t-leg" style="font-size:9.6px;">es_rps_comp (left)</text>')
    out.append(f'  <rect x="698" y="132" width="10" height="8" rx="1.5" fill="{PALETTE["teal_wash"]}" stroke="{PALETTE["teal"]}" stroke-width="0.9"/>')
    out.append('  <text x="712" y="139.5" class="t-leg" style="font-size:9.6px;">mean_kl to ref (right)</text>')

    svg_footer(
        out,
        w,
        h,
        "Source: macro_v3_runs/{mini_dpo_nodate,small_rl_cispo_probs_bayes}/summary.json  ·  es_rps_comp = SPY + TLT + 0.5*VOL.",
        "0.0% parse fails across all CISPO ES evals",
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bayes = load_json(EVALS / "bayes_econ_study.json")
    master = load_json(EVALS / "macro_v3_master_report.json")
    sealed = load_json(EVALS / "macro_v3_sealed_test.json")
    dpo_run = load_json(EVALS / "macro_v3_runs" / "mini_dpo_nodate" / "summary.json")
    rl_run = load_json(EVALS / "macro_v3_runs" / "small_rl_cispo_probs_bayes" / "summary.json")

    specs = [
        ("fig1_econometric_regime.svg", build_fig1(bayes)),
        ("fig2_contamination_counterfactual.svg", build_fig2(master)),
        ("fig3_override_mechanics.svg", build_fig3_override_mechanics(master, sealed)),
        ("fig4_sealed_test_rps.svg", build_fig4_sealed_test(sealed)),
        ("fig5_sft_lr_overfitting.svg", build_fig5(master)),
        ("fig6_dpo_and_rl_curves.svg", build_fig6(dpo_run, rl_run)),
    ]
    for fname, content in specs:
        target = OUT_DIR / fname
        target.write_text(content, encoding="utf-8")
        print(f"wrote {target.relative_to(ROOT)} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
