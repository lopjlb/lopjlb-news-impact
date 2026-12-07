"""Generate deterministic Connectionism-style SVGs from local eval JSONs."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVALS, OUT_DIR = ROOT / "data" / "evals", ROOT / "docs" / "figures"

PAL = {
    "bg": "#FFFFFF", "panel": "#FAF9F6", "border": "#E5E2DA", "grid": "#ECE9E2", "rule": "#C9C5BB",
    "ink": "#161615", "ink_mid": "#3F4147", "ink_muted": "#6B6E76", "indigo": "#2B59C3",
    "indigo_light": "#6B8FE0", "indigo_wash": "#E4ECFA", "teal": "#1B7F79", "teal_wash": "#DCF0EC",
    "terracotta": "#C44E2D", "amber": "#B87314", "plum": "#6D5A9A", "slate": "#7A7E87",
}
F_SER = "'Newsreader', 'Source Serif 4', Georgia, serif"
F_SAN = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
F_MON = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def lin(v: float, d0: float, d1: float, r0: float, r1: float) -> float:
    return (r0 + r1) / 2.0 if d1 == d0 else r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def svg_shell(w: int, h: int, title: str, kicker: str, h1: str, sub: str, body: list[str], foot_l: str, foot_r: str) -> str:
    css = (
        f".t-title{{font-family:{F_SER};font-size:19px;font-weight:600;fill:{PAL['ink']};letter-spacing:-0.01em;}}"
        f".t-kicker{{font-family:{F_MON};font-size:10px;font-weight:600;fill:{PAL['indigo']};letter-spacing:0.08em;text-transform:uppercase;}}"
        f".t-sub{{font-family:{F_SAN};font-size:12px;fill:{PAL['ink_muted']};}}"
        f".t-panel{{font-family:{F_SAN};font-size:12.5px;font-weight:600;fill:{PAL['ink']};}}"
        f".t-panelsub{{font-family:{F_SAN};font-size:10.5px;fill:{PAL['ink_muted']};}}"
        f".t-label{{font-family:{F_SAN};font-size:11px;fill:{PAL['ink_mid']};}}"
        f".t-label-b{{font-family:{F_SAN};font-size:11px;font-weight:600;fill:{PAL['ink']};}}"
        f".t-tick{{font-family:{F_MON};font-size:10px;fill:{PAL['ink_muted']};}}"
        f".t-foot{{font-family:{F_SAN};font-size:9.6px;fill:{PAL['ink_muted']};}}"
        f".t-leg{{font-family:{F_SAN};font-size:10.5px;fill:{PAL['ink_mid']};}}"
        ".halo{paint-order:stroke;stroke:#FFFFFF;stroke-width:3.5px;stroke-linejoin:round;}"
        ".halo-p{paint-order:stroke;stroke:#FAF9F6;stroke-width:3.5px;stroke-linejoin:round;}"
        ".halo-i{paint-order:stroke;stroke:#F4F7FD;stroke-width:4.0px;stroke-linejoin:round;}"
        ".halo-t{paint-order:stroke;stroke:#EFF8F6;stroke-width:4.0px;stroke-linejoin:round;}"
    )
    head = (
        f'<rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="6" fill="{PAL["bg"]}" stroke="{PAL["border"]}"/>'
        f'<text x="32" y="28" class="t-kicker">{esc(kicker)}</text>'
        f'<text x="32" y="51" class="t-title">{esc(h1)}</text>'
        f'<text x="32" y="69" class="t-sub">{esc(sub)}</text>'
        f'<line x1="32" y1="81" x2="{w-32}" y2="81" stroke="{PAL["border"]}"/>'
    )
    foot = (
        f'<line x1="32" y1="{h-34}" x2="{w-32}" y2="{h-34}" stroke="{PAL["border"]}"/>'
        f'<text x="32" y="{h-18}" class="t-foot">{esc(foot_l)}</text>'
        + (f'<text x="{w-32}" y="{h-18}" text-anchor="end" class="t-foot">{esc(foot_r)}</text>' if foot_r else "")
    )
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(title)}">', f"<title>{esc(title)}</title>", f"<style>{css}</style>", f"<g>{head}</g>", *body, f"<g>{foot}</g>", "</svg>"]) + "\n"


def build_fig1_contamination(master: dict[str, Any]) -> str:
    w, h, py0, py1, ymin, ymax = 960, 440, 168, 360, -0.10, 0.48
    dev_spy, dev_tlt, cf = master["splits"]["dev_2024_2025"]["spy_gap"], master["splits"]["dev_2024_2025"]["tlt_gap"], master["counterfactuals"]
    body = [f'<text x="32" y="106" class="t-panel">A. Masking-tier Spearman rho (dev_2024_2025, n = 142)</text><text x="32" y="121" class="t-panelsub">Removing dates cuts both targets; removing raw levels reduces TLT</text>']
    tiers = [("v3", "(dated)"), ("v3_nodate", "(slot only)"), ("v3_zonly", "(z-scores)")]
    sdefs = [("Inkling-2-Small", PAL["indigo"], ["zs_small_v3[Tcal]", "zs_small_v3_nodate[Tcal]", "zs_small_v3_zonly[Tcal]"], 2.3), ("Inkling-2-Mini", PAL["amber"], ["zs_mini_v3[Tcal]", "zs_mini_v3_nodate[Tcal]", "zs_mini_v3_zonly[Tcal]"], 1.9), ("Qwen3.5-9B", PAL["slate"], ["zs_qwen9b_v3[Tcal]", "zs_qwen9b_v3_nodate[Tcal]", None], 1.7)]
    for title, data_d, x0, x1, show_y in (("SPY gap", dev_spy, 72, 260, True), ("TLT gap", dev_tlt, 294, 482, False)):
        g = [f'<rect x="{x0}" y="{py0}" width="{x1-x0}" height="{py1-py0}" fill="{PAL["panel"]}"/>', f'<text x="{(x0+x1)/2:.1f}" y="{py0-8}" text-anchor="middle" class="t-label-b">{esc(title)}</text>']
        for yt in (-0.10, 0.0, 0.10, 0.20, 0.30, 0.40):
            yy, is_z = lin(yt, ymin, ymax, py1, py0), abs(yt) < 1e-9
            g.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{PAL["rule"] if is_z else PAL["grid"]}" stroke-width="{1.1 if is_z else 0.9}"/>')
            if show_y:
                g.append(f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="t-tick">{"0.00" if is_z else f"{yt:+.2f}"}</text>')
        b_rho = data_d["bayes_hier_gls_exp"]["spearman"]
        by = lin(b_rho, ymin, ymax, py1, py0)
        g.append(f'<line x1="{x0}" y1="{by:.1f}" x2="{x1}" y2="{by:.1f}" stroke="{PAL["teal"]}" stroke-width="1.2" stroke-dasharray="3,3"/><text x="{x0+4}" y="{by+11:.1f}" class="t-tick halo-p" style="font-size:8.2px;fill:{PAL["teal"]};">Bayes {b_rho:+.2f}</text>')
        txs = [lin(i, 0, 2, x0 + 24, x1 - 24) for i in range(3)]
        for tx, (l1, l2) in zip(txs, tiers):
            g.append(f'<text x="{tx:.1f}" y="{py1+15}" text-anchor="middle" class="t-tick" style="font-size:9px;fill:{PAL["ink_mid"]};">{esc(l1)}</text><text x="{tx:.1f}" y="{py1+26}" text-anchor="middle" class="t-tick" style="font-size:8px;">{esc(l2)}</text>')
        for name, col, keys, sw in sdefs:
            pts = [(tx, lin(data_d[k]["spearman"], ymin, ymax, py1, py0), data_d[k]["spearman"]) for tx, k in zip(txs, keys) if k and k in data_d]
            if len(pts) >= 2:
                g.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
            for i_pt, (x, y, v) in enumerate(pts):
                g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
                if name == "Inkling-2-Small":
                    dy = 14 if (title == "SPY gap" and i_pt == 1) else -9
                    g.append(f'<text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" class="t-tick halo-p" style="font-size:8.6px;fill:{col};font-weight:600;">{v:+.2f}</text>')
                elif (name == "Inkling-2-Mini" and i_pt == 2) or (name == "Qwen3.5-9B" and i_pt == 1):
                    g.append(f'<text x="{x:.1f}" y="{y+14:.1f}" text-anchor="middle" class="t-tick halo-p" style="font-size:8.4px;fill:{col};">{v:+.2f}</text>')
        g.append(f'<line x1="{x0}" y1="{py1}" x2="{x1}" y2="{py1}" stroke="{PAL["rule"]}"/>')
        body.append(f"<g>{''.join(g)}</g>")
    lx, leg = 72, []
    for lbl, col in (("Inkling-2-Small", PAL["indigo"]), ("Inkling-2-Mini", PAL["amber"]), ("Qwen3.5-9B (no zonly)", PAL["slate"])):
        leg.append(f'<circle cx="{lx+4}" cy="136" r="3.6" fill="{col}"/><text x="{lx+12}" y="139.5" class="t-leg" style="font-size:10px;">{esc(lbl)}</text>')
        lx += len(lbl) * 6.0 + 30
    body.append(f'<g>{"".join(leg)}<line x1="510" y1="98" x2="510" y2="392" stroke="{PAL["border"]}"/></g>')
    bx0, bx1, by0, by1 = 668, 868, 168, 360
    pb = [f'<text x="532" y="106" class="t-panel">B. Sign-flip counterfactuals (v3_nodate, n = 40)</text><text x="532" y="121" class="t-panelsub">Macro directional consistency when surprise signs are negated</text>', f'<rect x="668" y="131" width="9" height="9" rx="1.5" fill="{PAL["indigo"]}"/><text x="681" y="139.5" class="t-leg" style="font-size:10px;">SPY CPI (n=20)</text><rect x="768" y="131" width="9" height="9" rx="1.5" fill="{PAL["teal"]}"/><text x="781" y="139.5" class="t-leg" style="font-size:10px;">TLT macro (n=29)</text>', f'<text x="928" y="{by0-8}" text-anchor="end" class="t-tick" style="font-size:9px;fill:{PAL["ink_mid"]};">rho(orig,flip)</text><text x="{(bx0+bx1)/2:.1f}" y="{by0-8}" text-anchor="middle" class="t-tick" style="font-size:9px;fill:{PAL["ink_mid"]};">direction consistency</text>']
    for pct in (0, 25, 50, 75, 100):
        xx = lin(pct, 0, 100, bx0, bx1)
        pb.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" stroke="{PAL["rule"] if pct==50 else PAL["grid"]}" stroke-width="{1.0 if pct==50 else 0.9}" {"stroke-dasharray=\"3,3\"" if pct==50 else ""}/><text x="{xx:.1f}" y="{by1+16}" text-anchor="middle" class="t-tick">{pct}%</text>')
    pb.append(f'<text x="{lin(50,0,100,bx0,bx1):.1f}" y="{by1+28}" text-anchor="middle" class="t-tick" style="font-size:8.5px;">chance (50%)</text>')
    gstep = (by1 - by0 - 20) / 3.0
    for i, (short, key, sub) in enumerate((("Inkling-2-Small", "thinkingmachines/Inkling-2-Small", "594B / 17B MoE"), ("Inkling-2-Mini", "thinkingmachines/Inkling-2-Mini", "26.4B / 5.4B* looped MoE"), ("Qwen3.5-9B", "Qwen/Qwen3.5-9B", "9B dense"))):
        gy, si, ti = by0 + 22 + i * gstep, cf[key]["spy_gap"], cf[key]["tlt_gap"]
        spct, tpct = si["macro_direction_consistency"] * 100.0, ti["macro_direction_consistency"] * 100.0
        sw, tw = lin(spct, 0, 100, 0, bx1 - bx0), lin(tpct, 0, 100, 0, bx1 - bx0)
        scol, trho = (PAL["indigo"] if spct >= 50 else PAL["terracotta"]), ti["spearman_orig_vs_flip"]
        slbl = f'<text x="{bx0+sw-5:.1f}" y="{gy+1.5:.1f}" text-anchor="end" class="t-tick" style="fill:#FFFFFF;font-weight:600;font-size:9.2px;">{spct:.1f}%</text>' if sw > 46 else f'<text x="{bx0+sw+5:.1f}" y="{gy+1.5:.1f}" class="t-tick" style="fill:{scol};font-weight:600;font-size:9.2px;">{spct:.1f}% (inv.)</text>'
        pb.append(f'<text x="{bx0-12}" y="{gy+5:.1f}" text-anchor="end" class="t-label-b">{esc(short)}</text><text x="{bx0-12}" y="{gy+18:.1f}" text-anchor="end" class="t-tick" style="font-size:8.5px;">{esc(sub)}</text><rect x="{bx0}" y="{gy-11:.1f}" width="{sw:.1f}" height="18" rx="2" fill="{scol}"/>{slbl}<text x="928" y="{gy+1.5:.1f}" text-anchor="end" class="t-tick" style="fill:{scol};font-size:9.5px;">{si["spearman_orig_vs_flip"]:+.2f}</text><rect x="{bx0}" y="{gy+10:.1f}" width="{tw:.1f}" height="18" rx="2" fill="{PAL["teal"]}"/><text x="{bx0+tw-5:.1f}" y="{gy+22.5:.1f}" text-anchor="end" class="t-tick" style="fill:#FFFFFF;font-weight:600;font-size:9.2px;">{tpct:.1f}%</text><text x="928" y="{gy+22.5:.1f}" text-anchor="end" class="t-tick" style="fill:{PAL["teal"] if trho<0 else PAL["terracotta"]};font-size:9.5px;">{trho:+.2f}</text>')
    pb.append(f'<line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by1}" stroke="{PAL["rule"]}"/>')
    body.append(f'<g>{"".join(pb)}</g>')
    return svg_shell(w, h, "Figure 1: Contamination masking and sign-flip counterfactual audit", "Figure 1  ·  Contamination & Causality Audit", "Inkling-2 models flip signs causally, yet carry date and raw-level TLT sensitivity", "Masking tiers on dev_2024_2025 (n = 142, es_2023 temperature-calibrated logprobs) and sign-flip counterfactuals on highest-|z| sessions (n = 40).", body, "Source: macro_v3_master_report.json  ·  Ideal anti-correlation: rho = -1.00; Qwen3.5-9B TLT flip rate is 2.5%.", "*3.4B per pass; 5.4B effective (3x looped middle layers)")


def build_fig2_sealed_test(sealed: dict[str, Any]) -> str:
    w, h, top_y, bot_y = 960, 455, 136, 390
    m_spy, m_tlt, m_vol = sealed["metrics"]["spy_gap"], sealed["metrics"]["tlt_gap"], sealed["metrics"]["day_vol"]
    pt_spy, pt_tlt, pt_vol = sealed["paired_tests"]["spy_gap"], sealed["paired_tests"]["tlt_gap"], sealed["paired_tests"]["day_vol"]
    ref_spy, ref_tlt, ref_vol = m_spy["bayes_hier_gls_2026_05"]["rps"], m_tlt["bayes_hier_gls_2026_05"]["rps"], m_vol["har_vix_2026_05"]["rps"]
    rows = [
        ("CISPO RLVR + Bayes (nodate)", "small_rl_cispo_probs_bayes", PAL["indigo"], True), ("CISPO RLVR + Bayes (zonly)", "small_rl_cispo_probs_bayes_zonly", PAL["indigo_light"], True),
        ("Zero-shot probs + Bayes (nodate)", "zs_small_probs_bayes_nodate", PAL["plum"], False), ("Zero-shot probs + Bayes (zonly)", "zs_small_probs_bayes_zonly", PAL["plum"], False),
        ("Bayes hier-regime (n=742)", "bayes_hier_regime_2026_05", PAL["teal"], False), ("Empirical Bayes / HAR-VIX ref", "bayes_hier_gls_2026_05", PAL["teal"], True),
        ("Zero-shot probs, no prior (nodate)", "zs_small_probs_nodate", PAL["slate"], False), ("Zero-shot probs, no prior (zonly)", "zs_small_probs_zonly", PAL["slate"], False),
        ("Mini CISPO RLVR, no prior (26B)", "mini_rl_cispo_probs", PAL["amber"], False), ("Qwen3.5-9B SFT + Bayes [Tcal]", "qwen_sft_bayes_nodate_lr4e5[Tcal]", PAL["terracotta"], False),
        ("Small SFT + Bayes [Tcal]", "small_sft_bayes_nodate_lr2e5[Tcal]", PAL["terracotta"], False),
    ]
    step, body, lg = (bot_y - top_y) / len(rows), [], []
    for idx, (label, key, _col, bold) in enumerate(rows):
        yc = top_y + (idx + 0.5) * step
        if key in ("small_rl_cispo_probs_bayes", "small_rl_cispo_probs_bayes_zonly"):
            lg.append(f'<rect x="28" y="{yc-step/2+1:.1f}" width="908" height="{step-2:.1f}" rx="2" fill="{PAL["indigo_wash"]}" opacity="0.42"/>')
        elif key == "bayes_hier_gls_2026_05":
            lg.append(f'<rect x="28" y="{yc-step/2+1:.1f}" width="908" height="{step-2:.1f}" rx="2" fill="{PAL["teal_wash"]}" opacity="0.45"/>')
        if idx in (4, 6, 9):
            lg.append(f'<line x1="28" y1="{yc-step/2:.1f}" x2="936" y2="{yc-step/2:.1f}" stroke="{PAL["grid"]}" stroke-dasharray="2,2"/>')
        lg.append(f'<text x="242" y="{yc+3.6:.1f}" text-anchor="end" class="{"t-label-b" if bold else "t-label"}" style="font-size:10.5px;">{esc(label)}</text>')
    body.append(f'<g>{"".join(lg)}</g>')
    panels = [
        (f"SPY gap (ref {ref_spy:.5f})", "spy_gap", m_spy, pt_spy, ref_spy, m_spy["null_emp"]["rps"] - ref_spy, (-0.004, 0.010), (-0.004, 0.0, 0.004, 0.008), 254, 466),
        (f"TLT gap (ref {ref_tlt:.5f})", "tlt_gap", m_tlt, pt_tlt, ref_tlt, m_tlt["null_emp"]["rps"] - ref_tlt, (-0.004, 0.016), (0.0, 0.005, 0.010, 0.015), 492, 704),
        (f"DAY_VOL (ref {ref_vol:.5f})", "day_vol", m_vol, pt_vol, ref_vol, None, (-0.008, 0.042), (0.0, 0.015, 0.030), 730, 932),
    ]
    for title, tkey, md, ptd, ref_val, null_d, (xmin, xmax), xticks, x0, x1 in panels:
        zx = lin(0.0, xmin, xmax, x0, x1)
        pg = [f'<text x="{(x0+x1)/2:.1f}" y="106" text-anchor="middle" class="t-panel" style="font-size:11.8px;">{esc(title)}</text><text x="{zx-4:.1f}" y="119" text-anchor="end" class="t-tick" style="font-size:8.2px;fill:{PAL["teal"]};">&lt;- better</text><text x="{zx+4:.1f}" y="119" class="t-tick" style="font-size:8.2px;fill:{PAL["terracotta"]};">worse -&gt;</text><text x="{(x0+x1)/2:.1f}" y="{bot_y+27}" text-anchor="middle" class="t-tick" style="font-size:8.3px;">Delta-RPS (x10^-3)</text>']
        for xt in xticks:
            xx, is_z = lin(xt, xmin, xmax, x0, x1), abs(xt) < 1e-9
            pg.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{bot_y}" stroke="{PAL["teal"] if is_z else PAL["grid"]}" stroke-width="{1.3 if is_z else 0.9}"/><text x="{xx:.1f}" y="{bot_y+15}" text-anchor="middle" class="t-tick" style="font-size:9px;">{"0" if is_z else f"{xt*1000:+.0f}"}</text>')
        if null_d is not None:
            nx = lin(null_d, xmin, xmax, x0, x1)
            pg.append(f'<line x1="{nx:.1f}" y1="{top_y}" x2="{nx:.1f}" y2="{bot_y}" stroke="{PAL["slate"]}" stroke-width="1.1" stroke-dasharray="3,3"/><text x="{nx:.1f}" y="{top_y-4}" text-anchor="middle" class="t-tick" style="font-size:7.8px;fill:{PAL["slate"]};">null</text>')
        for idx, (_lbl, key, col, bold) in enumerate(rows):
            yc = top_y + (idx + 0.5) * step
            lk = "har_vix_2026_05" if (tkey == "day_vol" and key == "bayes_hier_gls_2026_05") else key
            if lk not in md:
                pg.append(f'<text x="{zx+6:.1f}" y="{yc+3:.1f}" class="t-tick" style="font-size:8.5px;fill:#A5A7AE;">-</text>')
                continue
            delta = md[lk]["rps"] - ref_val
            if abs(delta) < 1e-12:
                pg.append(f'<circle cx="{zx:.1f}" cy="{yc:.1f}" r="3.6" fill="{PAL["teal"]}"/><text x="{zx+7:.1f}" y="{yc+3.2:.1f}" class="t-tick halo-t" style="font-size:8.4px;fill:{PAL["teal"]};font-weight:600;">ref (0.00)</text>')
                continue
            px, pi = lin(delta, xmin, xmax, x0, x1), ptd.get(lk, {})
            p_bet, dm_p = pi.get("vs_bayes_boot_p_better", pi.get("vs_har_boot_p_better")), pi.get("vs_bayes_dm_rps_p", pi.get("vs_har_dm_rps_p"))
            pca = sealed["prior_copy_audit"]["models"].get(lk, {}).get(tkey)
            disp_d = pca["delta_rps_exact"] if pca and "delta_rps_exact" in pca else delta
            bcol = col if delta > 0 else (PAL["indigo"] if "cispo" in key else col)
            pg.append(f'<rect x="{min(zx,px):.1f}" y="{yc-5.5:.1f}" width="{max(abs(px-zx),1.5):.1f}" height="11" rx="1.5" fill="{bcol}" opacity="{0.92 if bold else 0.78}"/>')
            rhalo, sig = ("halo-i" if key in ("small_rl_cispo_probs_bayes", "small_rl_cispo_probs_bayes_zonly") else "halo"), ("*" if (dm_p is not None and dm_p < 0.05) else "")
            if delta < 0 and p_bet is not None and ((tkey == "spy_gap" and key == "small_rl_cispo_probs_bayes_zonly") or (tkey in ("tlt_gap", "day_vol") and key == "small_rl_cispo_probs_bayes")):
                pg.append(f'<text x="{zx+5:.1f}" y="{yc+3.2:.1f}" class="t-tick {rhalo}" style="font-size:8.0px;fill:{PAL["indigo"]};font-weight:600;">#1 {disp_d*1000:+.2f} (P={p_bet:.2f})</text>')
            elif delta < 0:
                lcol = PAL["indigo"] if "cispo" in key else (PAL["teal"] if "bayes_hier" in key else PAL["plum"])
                pg.append(f'<text x="{zx+5:.1f}" y="{yc+3.2:.1f}" class="t-tick {rhalo}" style="font-size:8.0px;fill:{lcol};">{disp_d*1000:+.2f}</text>')
            elif px + 38 < x1:
                pg.append(f'<text x="{px+4:.1f}" y="{yc+3.2:.1f}" class="t-tick {rhalo}" style="font-size:8.2px;">{disp_d*1000:+.2f}{sig}</text>')
            else:
                pg.append(f'<text x="{px-4:.1f}" y="{yc+3.2:.1f}" text-anchor="end" class="t-tick" style="font-size:8.0px;fill:#FFFFFF;font-weight:600;">{disp_d*1000:+.2f}{sig}</text>')
        pg.append(f'<line x1="{x0}" y1="{bot_y}" x2="{x1}" y2="{bot_y}" stroke="{PAL["rule"]}"/>')
        body.append(f'<g>{"".join(pg)}</g>')
    return svg_shell(w, h, "Figure 2: One-shot sealed test Delta-RPS vs Empirical Bayes (2026 H2, n = 50)", "Figure 2  ·  One-Shot Sealed Test (2026-06-02 to 2026-11-30, n = 50)", "Prior-anchored CISPO RLVR ranks first in RPS on all three targets; SFT reverses", "Bars show Delta-RPS = model RPS minus pre-test Bayesian baseline (negative = better). Gains over Bayes are small (0.0004-0.0018, all DM p >= 0.17 at n = 50).", body, "Source: macro_v3_sealed_test.json  ·  0/50 parse fails, 0/200 leaks. SPY o2c placebo: rho = -0.093 (p = 0.141).", "*DM HAC p < 0.05 worse than Bayes  ·  P = bootstrap P(model < ref)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((EVALS / "macro_v3_master_report.json").read_text(encoding="utf-8"))
    sealed = json.loads((EVALS / "macro_v3_sealed_test.json").read_text(encoding="utf-8"))
    (OUT_DIR / "fig1_contamination.svg").write_text(build_fig1_contamination(master), encoding="utf-8")
    (OUT_DIR / "fig2_sealed_test.svg").write_text(build_fig2_sealed_test(sealed), encoding="utf-8")
    print("Wrote docs/figures/fig1_contamination.svg and docs/figures/fig2_sealed_test.svg")


if __name__ == "__main__":
    main()
