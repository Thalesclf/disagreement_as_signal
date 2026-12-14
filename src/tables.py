"""LaTeX tables and number macros for the paper, generated from saved results only.

Writes paper/tables/tab_portfolios.tex (ten-stock portfolios), tab_rules.tex (rules against the raw
ranking for every portfolio size), tab_decisions.tex (pairwise decisions and the value of information),
tab_robustness.tex, tab_simulation.tex, and paper/numbers.tex (one \\newcommand per number in the text).
Sharpe ratios are of returns in excess of the one-month T-bill.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")
KS = (5, 10, 20, 30, 50)


def j(*p):
    return json.load(open(os.path.join(RES, *p)))


def f(x, d=2, sign=False):
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def pct(x, d=1, sign=False):
    return f(100 * x, d, sign)


def write(name, lines):
    open(os.path.join(OUT, "tables", name), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ Table 1: ten-stock portfolios
def tab_portfolios(macros):
    s = j("vs_primary", "summary_sp500.json")
    fac = j("vs_primary", "factors_sp500.json")
    dec = pd.read_csv(os.path.join(RES, "vs_primary", "decision_returns_sp500.csv"), index_col=0, parse_dates=True)
    dturn = pd.read_csv(os.path.join(RES, "vs_primary", "decision_turnover_sp500.csv"), index_col=0, parse_dates=True)
    pr = pd.read_csv(os.path.join(RES, "vs_primary", "portfolio_returns_sp500.csv"), index_col=0, parse_dates=True)
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from portfolio import max_drawdown, newey_west_t, sharpe, to_excess
    bench = pr["bench"]
    rows = [("raw", "Raw ranking, mean $m$"), ("single", "Single fit"), ("eb", "EB, per name"),
            ("ceb", "CEB, coefficient space"), ("sel", "SEL, selection frequency"), ("tstat", "Ratio $m/s$"),
            ("voladj", "Vol.-adjusted $m/\\sigma$")]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & Return & Vol. & Sharpe & Active, $t$ & Alpha, $t$ & Max DD & Turnover \\",
             r" & (\%/yr) & (\%/yr) & & (\%/yr) & (\%/yr) & (\%) & (/yr) \\", r"\midrule"]
    for key, lab in rows:
        if key == "sel":
            r = dec["sel_10"].reindex(pr.index)
            act = r - bench
            p = {"ann_ret": 12 * r.mean(), "ann_vol": np.sqrt(12) * r.std(ddof=1), "sharpe": sharpe(to_excess(r)),
                 "active": 12 * act.mean(), "t_active": newey_west_t(act.to_numpy()), "maxdd": max_drawdown(r),
                 "turnover_ann": 12 * dturn["sel_10"].reindex(pr.index).mean()}
        else:
            p = s["perf"]["10"][key]
        a = fac.get(f"{key}_10_ff5_all")
        alpha = f"{pct(a['alpha_ann'], sign=True)}, {f(a['t_alpha'], 1)}" if a else ""
        lines.append(f"{lab} & {pct(p['ann_ret'])} & {pct(p['ann_vol'])} & {f(p['sharpe'])} & "
                     f"{pct(p['active'], sign=True)}, {f(p['t_active'], 1)} & {alpha} & {pct(p['maxdd'], 0)} & "
                     f"{f(p['turnover_ann'], 1)} \\\\")
        macros[f"SR{key}OneZero"] = f(p["sharpe"]); macros[f"Ret{key}OneZero"] = pct(p["ann_ret"])
        macros[f"Vol{key}OneZero"] = pct(p["ann_vol"]); macros[f"Act{key}OneZero"] = pct(p["active"], sign=True)
        macros[f"tAct{key}OneZero"] = f(p["t_active"]); macros[f"Turn{key}OneZero"] = f(p["turnover_ann"], 1)
        if a:
            macros[f"Alpha{key}OneZero"] = pct(a["alpha_ann"], sign=True); macros[f"tAlpha{key}OneZero"] = f(a["t_alpha"], 1)
    b = s["bench"]
    ba = fac["bench_ff5_all"]
    bdd = max_drawdown(bench)
    lines.append(r"\addlinespace")
    lines.append(f"Equal-weight covered universe & {pct(b['ann_ret'])} & {pct(b['ann_vol'])} & {f(b['sharpe'])} & & "
                 f"{pct(ba['alpha_ann'], sign=True)}, {f(ba['t_alpha'], 1)} & {pct(bdd, 0)} & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_portfolios.tex", lines)
    macros["SRbench"] = f(b["sharpe"]); macros["RetBench"] = pct(b["ann_ret"]); macros["VolBench"] = pct(b["ann_vol"])
    macros["RetVolRawOneZero"] = f(s["perf"]["10"]["raw"]["ret_vol"]); macros["RetVolBench"] = f(b["ret_vol"])
    macros["OOSstart"] = b["start"][:7]; macros["OOSend"] = b["end"][:7]; macros["OOSn"] = str(b["n"])
    for K in KS:
        P = s["perf"][str(K)]
        macros[f"SRrawK{K}"] = f(P["raw"]["sharpe"]); macros[f"SRebK{K}"] = f(P["eb"]["sharpe"])
        T = s["tests"][f"eb_vs_raw_K{K}"]
        macros[f"dSR{K}"] = f(T["sharpe_diff"], 2, True)
        macros[f"dSRlo{K}"] = f(T["ci"][0], 2, True); macros[f"dSRhi{K}"] = f(T["ci"][1], 2, True)
        macros[f"PtwoEB{K}"] = f(T["p_two"], 3)
    for key in ("ff5", "ff5_umd", "ff5_all"):
        a = fac[f"raw_10_{key}"]; macros[f"AlphaRaw{key.replace('_', '')}"] = pct(a["alpha_ann"], sign=True)
        macros[f"tAlphaRaw{key.replace('_', '')}"] = f(a["t_alpha"], 1)
        a = fac[f"raw_10_active_{key}"]; macros[f"AlphaActRaw{key.replace('_', '')}"] = pct(a["alpha_ann"], sign=True)
        macros[f"tAlphaActRaw{key.replace('_', '')}"] = f(a["t_alpha"], 1)
    macros["AlphaBenchAll"] = pct(ba["alpha_ann"], sign=True); macros["tAlphaBenchAll"] = f(ba["t_alpha"], 1)
    macros["BetaLowVolRaw"] = f(fac["raw_10_ff5_all"]["betas"]["lowvol"])
    macros["BetaMktRaw"] = f(fac["raw_10_ff5"]["betas"]["mkt_rf"])


# ------------------------------------------------------------------ Table 2: rules across portfolio sizes
def tab_rules(macros):
    s = j("vs_primary", "summary_sp500.json")
    d = j("vs_primary", "decision_sp500.json")
    holm = s["holm_eb_by_block"]["6"]["holm"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & Raw & \multicolumn{2}{c}{EB, per name} & CEB, coefficient space & SEL, selection frequency \\",
             r"\cmidrule(lr){3-4}",
             r"$K$ & Sharpe & $\Delta$ Sharpe [95\% CI] & Holm $p$ & $\Delta$ Sharpe [95\% CI] & $\Delta$ Sharpe [95\% CI] \\",
             r"\midrule"]

    def cell(dsr, ci):
        return f"{f(dsr, 2, True)} [{f(ci[0], 2, True)}, {f(ci[1], 2, True)}]"
    for K in KS:
        T = s["tests"][f"eb_vs_raw_K{K}"]
        c, sl = d["rules"][f"ceb_{K}"], d["rules"][f"sel_{K}"]
        lines.append(f"{K} & {f(s['perf'][str(K)]['raw']['sharpe'])} & {cell(T['sharpe_diff'], T['ci'])} & "
                     f"{f(holm[str(K)], 2)} & {cell(c['dsr'], c['ci'])} & {cell(sl['dsr'], sl['ci'])} \\\\")
        for rule, e in (("ceb", c), ("sel", sl)):
            macros[f"dSR{rule}{K}"] = f(e["dsr"], 2, True); macros[f"dSRlo{rule}{K}"] = f(e["ci"][0], 2, True)
            macros[f"dSRhi{rule}{K}"] = f(e["ci"][1], 2, True)
        macros[f"HolmEB{K}"] = f(holm[str(K)], 2)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_rules.tex", lines)
    for L, v in s["holm_eb_by_block"].items():
        macros[f"HolmMinL{L}"] = f(v["min_holm"], 2)
    macros["HolmMinAll"] = f(min(v["min_holm"] for v in s["holm_eb_by_block"].values()), 2)
    macros["HolmMaxAll"] = f(max(v["min_holm"] for v in s["holm_eb_by_block"].values()), 2)
    ov = d["overlap_with_raw"]
    macros["OvCEBten"] = pct(ov["ceb_10"], 0); macros["OvSELten"] = pct(ov["sel_10"], 0)
    fr = d["fragility"]
    macros["FragMean"] = f(fr["mean_F"]); macros["FragRho"] = f(fr["spearman_F_active"], 2, True)
    macros["FragT"] = f(fr["t_slope_nw"], 2)
    M = d["mechanism"]
    for k in ("int_s_joint", "int_lev_joint", "int_lv", "int_rest", "int_lv_minus_rest", "corr_s_lev"):
        name = k.replace("_", "")
        macros[f"M{name}"] = f(M[k]["mean"], 3 if k.startswith("int") else 2, k.startswith("int"))
        macros[f"Mt{name}"] = f(M[k]["t"], 1)
    macros["NlvMean"] = f(d["n_lv_mean"], 1); macros["ShareLv"] = pct(d["share_lv_mean"], 0)
    ps = d["prior_shape"]
    macros["PriorRhoT"] = f(ps["rho_abst_sd_mean"], 2, True); macros["PriorShareNeg"] = pct(ps["rho_abst_sd_share_neg"], 0)
    dn = j("vs_ndx", "decision_nasdaq100.json")
    macros["NdxIntLv"] = f(dn["mechanism"]["int_lv"]["mean"], 3, True)
    macros["NdxIntRest"] = f(dn["mechanism"]["int_rest"]["mean"], 3, True)
    cells = [v for src in (dn["rules"], d["rules"]) for k, v in src.items() if k.split("_")[0] in ("ceb", "sel")]
    macros["NcellsRules"] = str(len(cells))
    macros["NcellsExcl"] = str(sum(1 for v in cells if v["ci"][0] > 0 or v["ci"][1] < 0))
    excl = [(k, v) for k, v in dn["rules"].items() if k.split("_")[0] in ("ceb", "sel") and (v["ci"][0] > 0 or v["ci"][1] < 0)]
    if excl:
        k, v = excl[0]
        macros["NdxExclRule"] = k.split("_")[0].upper(); macros["NdxExclK"] = k.split("_")[1]
        macros["NdxExclDsr"] = f(v["dsr"], 2, True)
        macros["NdxExclLo"] = f(v["ci"][0], 3, True); macros["NdxExclHi"] = f(v["ci"][1], 3, True)
    c = j("vs_primary", "cal_sp500.json")
    macros["CalDsrTen"] = f(c["K10"]["dsr"], 2, True); macros["CalLoTen"] = f(c["K10"]["ci"][0], 2, True)
    macros["CalHiTen"] = f(c["K10"]["ci"][1], 2, True); macros["CalOvTen"] = pct(c["overlap_10"], 0)
    macros["CalStart"] = pd.Timestamp(c["start"]).strftime("%B %Y")
    macros["CalMaxAbsDsr"] = f(max(abs(c[f"K{K}"]["dsr"]) for K in KS), 2)


# ------------------------------------------------------------------ Table 3: decisions and information
def tab_decisions(macros):
    P = j("vs_primary", "pairs_sp500.json")
    V = j("vs_primary", "voi_sp500.json")
    left = [r"\begin{tabular}{lrr}", r"\toprule", r"\emph{A. Pairs of stocks} & Mean & $t$ \\", r"\midrule",
            f"Ordered correctly, all pairs & {pct(P['conc']['mean'])}\\% & \\\\",
            f"\\quad top decile of the forecast gap & {pct(P['conc_top_gap_decile']['mean'])}\\% & \\\\",
            f"Low minus high contrast uncertainty$^a$ & {pct(P['conc_lowv_minus_highv']['mean'], 1, True)} pp & "
            f"{f(P['conc_lowv_minus_highv']['t'], 1)} \\\\",
            f"Gap $\\times$ contrast uncertainty$^b$ & {f(P['all_gv']['mean'], 3, True)} & {f(P['all_gv']['t'], 1)} \\\\",
            f"Gap $\\times$ error correlation$^c$ & {f(P['all2_grho']['mean'], 3, True)} & {f(P['all2_grho']['t'], 1)} \\\\",
            f"Epistemic share of outcome variance & {pct(P['epi_share']['mean'], 2)}\\% & \\\\",
            f"Top-10 boundary pairs inverted by & & \\\\",
            f"\\quad estimation error alone (expected) & {pct(P['bnd_epi_inversion']['mean'])}\\% & \\\\",
            r"\bottomrule", r"\end{tabular}"]
    right = [r"\begin{tabular}{lrrr}", r"\toprule", r"\emph{B. Ten-stock portfolios} & IC & Sharpe & Active \\",
             r"\midrule"]
    for key, lab in (("raw", "Raw ranking (strategy)"), ("oracle_lr", "Long-run coefficients$^d$"),
                     ("oracle_period", "Realized premia$^e$")):
        v = V[key]
        right.append(f"{lab} & {f(v['ic'], 3)} & {f(v['K10']['sharpe'])} & {pct(v['K10']['active'], 1, True)} \\\\")
    right += [r"\bottomrule", r"\end{tabular}"]
    write("tab_decisions_a.tex", left)
    write("tab_decisions_b.tex", right)
    for k in ("conc", "conc_top_gap_decile", "conc_bottom_gap_decile", "bnd_conc", "bnd_epi_inversion"):
        macros["P" + k.replace("_", "")] = pct(P[k]["mean"])
    macros["Pepishare"] = pct(P["epi_share"]["mean"], 2); macros["Pbndepishare"] = pct(P["bnd_epi_share"]["mean"], 2)
    macros["Plowhigh"] = pct(P["conc_lowv_minus_highv"]["mean"], 1, True)
    macros["tPlowhigh"] = f(P["conc_lowv_minus_highv"]["t"], 1)
    macros["tPlowhighTwelve"] = f(P["conc_lowv_minus_highv"]["t_lag12"], 1)
    for k in ("all_gv", "all2_grho", "all2_gw", "all_g", "bnd_gv", "bnd_conc_lowv_minus_highv"):
        macros["P" + k.replace("_", "").replace("2", "Two")] = f(P[k]["mean"], 3, True)
        macros["tP" + k.replace("_", "").replace("2", "Two")] = f(P[k]["t"], 1)
    macros["PrhoExp"] = f(P["rho_s2_premexp"]["mean"], 2)
    macros["PfacRlo"] = pct(P["factor_r2_lo"]["mean"], 1); macros["PfacRhi"] = pct(P["factor_r2_hi"]["mean"], 1)
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from portfolio import newey_west_t
    pc = pd.read_csv(os.path.join(RES, "vs_primary", "pairs_sp500.csv"), index_col=0)
    dfr = (pc["factor_r2_hi"] - pc["factor_r2_lo"]).to_numpy(float)
    macros["PfacRdiff"] = pct(np.nanmean(dfr), 1); macros["tPfacRdiff"] = f(newey_west_t(dfr, 3), 1)
    macros["PairsPerMonth"] = f"{P['pairs_per_month'] / 1000:.0f}{{,}}000"
    for key, nm in (("raw", "Raw"), ("oracle_lr", "LR"), ("oracle_period", "Per")):
        v = V[key]
        macros[f"V{nm}IC"] = f(v["ic"], 3); macros[f"V{nm}SR"] = f(v["K10"]["sharpe"])
        macros[f"V{nm}Act"] = pct(v["K10"]["active"], 1, True); macros[f"V{nm}SRTwenty"] = f(v["K20"]["sharpe"])
    e = V["lr_minus_raw_K10"]
    macros["VLRdsr"] = f(e["dsr"], 2, True); macros["VLRlo"] = f(e["ci"][0], 2, True); macros["VLRhi"] = f(e["ci"][1], 2, True)
    macros["VOverlap"] = pct(V["overlap_raw_lr_10"], 0); macros["VBenchSR"] = f(V["bench_sharpe"])
    # replication in the NASDAQ-100 selection
    Pn = j("vs_ndx", "pairs_nasdaq100.json")
    macros["NdxPlowhigh"] = pct(Pn["conc_lowv_minus_highv"]["mean"], 1, True)
    macros["tNdxPlowhigh"] = f(Pn["conc_lowv_minus_highv"]["t"], 1)
    macros["NdxPrhoExp"] = f(Pn["rho_s2_premexp"]["mean"], 2)
    Vn = j("vs_ndx", "voi_nasdaq100.json")
    macros["NdxVRawSR"] = f(Vn["raw"]["K10"]["sharpe"]); macros["NdxVLRSR"] = f(Vn["oracle_lr"]["K10"]["sharpe"])
    macros["NdxVPerSR"] = f(Vn["oracle_period"]["K10"]["sharpe"])
    e = Vn["lr_minus_raw_K10"]
    macros["NdxVLRdsr"] = f(e["dsr"], 2, True); macros["NdxVLRlo"] = f(e["ci"][0], 2, True)
    macros["NdxVLRhi"] = f(e["ci"][1], 2, True)
    e = Vn["lr_minus_raw_K20"]
    macros["NdxVLRdsrTwenty"] = f(e["dsr"], 2, True); macros["NdxVLRloTwenty"] = f(e["ci"][0], 2, True)
    macros["NdxVLRhiTwenty"] = f(e["ci"][1], 2, True)
    macros["PsTwoOverExpInv"] = f"{1 / P['s2_over_premexp']['mean']:.0f}"
    V = j("vs_primary", "voi_sp500.json")
    macros["VEnd"] = pd.Timestamp(V.get("end", "2020-08-31")).strftime("%B %Y") if "end" in V else "mid-2020"


# ------------------------------------------------------------------ Table 4: robustness
SPECS = [("vs_primary", "sp500", "Primary specification"),
         ("primary", "sp500", "Raw-return target"),
         ("vs_lam_small", "sp500", r"Near-OLS penalty ($\lambda=10^{-3}$)"),
         ("vs_nosq", "sp500", "Linear basis only"),
         ("vs_roll60", "sp500", "Rolling 60-month window"),
         ("vs_L6", "sp500", "Bootstrap blocks of 6"),
         ("vs_L24", "sp500", "Bootstrap blocks of 24"),
         ("vs_h1", "sp500", "1-month horizon"),
         ("vs_ndx", "nasdaq100", "NASDAQ-100 selection")]


def tab_robustness(macros):
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Rank IC} & Interaction & Top 10 & \multicolumn{2}{c}{$\Delta$ Sharpe, EB $-$ raw} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){7-8}",
             r"Specification & All & Low $s$ & High $s$ & $t$ & real./pred. & $K=10$ & $K=20$ \\", r"\midrule"]
    n_star, n_pos = 0, 0
    for tag, sel, lab in SPECS:
        s = j(tag, f"summary_{sel}.json")
        R, T = s["reliability"], s["tests"]
        ratio = R["real_raw_10"]["mean"] / R["pred_raw_10"]["mean"]
        cells = [f"{f(R['ic_raw']['mean'], 3)} ({f(R['ic_raw']['t'], 1)})", f(R["ic_lo"]["mean"], 3),
                 f(R["ic_hi"]["mean"], 3), f(R["fm2_c_s"]["t"], 1), f(ratio, 2)]
        for K in (10, 20):
            t = T[f"eb_vs_raw_K{K}"]
            star = "*" if (t["ci"][0] > 0 or t["ci"][1] < 0) else ""
            n_star += star == "*"; n_pos += t["ci"][0] > 0
            cells.append(f"{f(t['sharpe_diff'], 2, True)}{star}")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        key = tag.replace("_", "")
        macros[f"IC{key}"] = f(R["ic_raw"]["mean"], 3); macros[f"tIC{key}"] = f(R["ic_raw"]["t"], 1)
        macros[f"IClo{key}"] = f(R["ic_lo"]["mean"], 3); macros[f"IChi{key}"] = f(R["ic_hi"]["mean"], 3)
        macros[f"ICmid{key}"] = f(R["ic_mid"]["mean"], 3)
        macros[f"tInt{key}"] = f(R["fm2_c_s"]["t"], 1); macros[f"Ratio{key}"] = f(ratio, 2)
        macros[f"NoiseShare{key}"] = pct(R["noise_share"]["mean"], 0)
        macros[f"Overlap{key}"] = pct(R["overlap_10"]["mean"], 0)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_robustness.tex", lines)
    macros["NrobStar"] = str(n_star); macros["NrobPos"] = str(n_pos)
    ts = [j(t, f"summary_{s_}.json")["reliability"]["fm2_c_s"]["t"] for t, s_, _ in SPECS if t != "primary"]
    macros["tIntMin"] = f(min(ts), 1); macros["tIntMax"] = f(max(ts), 1)


# ------------------------------------------------------------------ Table 5: simulation
def tab_simulation(macros):
    s = j("simulation", "summary.json")
    regs = [("A_name_specific", "A"), ("B_noise_directions", "B"), ("C_signal_directions", "C")]
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{Captured} & \multicolumn{3}{c}{Surprise} & Realized IC \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Regime & $\rho(s,|m-\alpha|)$ & Raw & EB & CEB & Raw & EB$^a$ & EB$^b$ & low / high $s$ \\", r"\midrule"]
    for key, lab in regs:
        v = s[key]
        icc = f"{f(v['ic_real_lo']['mean'], 3)} / {f(v['ic_real_hi']['mean'], 3)}" if "ic_real_lo" in v else "--"
        cebc = f(v["cap_ceb_10"]["mean"], 3) if "cap_ceb_10" in v else "--"
        lines.append(f"{lab} & {f(v['rho_s_abserr']['mean'])} & {f(v['cap_raw_10']['mean'], 3)} & "
                     f"{f(v['cap_eb_10']['mean'], 3)} & {cebc} & {f(v['surp_raw_10']['mean'])} & "
                     f"{f(v['surp_ebsel_raw_10']['mean'])} & {f(v['surp_eb_10']['mean'])} & {icc} \\\\")
        k = lab
        macros[f"SimRho{k}"] = f(v["rho_s_abserr"]["mean"])
        macros[f"SimCapRaw{k}"] = f(v["cap_raw_10"]["mean"], 3); macros[f"SimCapEB{k}"] = f(v["cap_eb_10"]["mean"], 3)
        macros[f"SimSurpRaw{k}"] = f(v["surp_raw_10"]["mean"], 2); macros[f"SimSurpEB{k}"] = f(v["surp_eb_10"]["mean"], 2)
        macros[f"SimSurpEBsel{k}"] = f(v["surp_ebsel_raw_10"]["mean"], 2)
        macros[f"SimICtrueLo{k}"] = f(v["ic_true_lo"]["mean"]); macros[f"SimICtrueHi{k}"] = f(v["ic_true_hi"]["mean"])
        macros[f"SimN{k}"] = str(v["cap_raw_10"]["n"])
        if "ic_real_lo" in v:
            macros[f"SimIClo{k}"] = f(v["ic_real_lo"]["mean"], 3); macros[f"SimIChi{k}"] = f(v["ic_real_hi"]["mean"], 3)
        if "cap_ceb_10" in v:
            macros[f"SimCapCEB{k}"] = f(v["cap_ceb_10"]["mean"], 3)
            d = v["d_ceb_raw_10"]
            macros[f"SimDceb{k}"] = pct(d["mean"], 1, True); macros[f"SimDcebSE{k}"] = pct(d["se"], 1)
            d = v["d_eb_raw_10"]
            macros[f"SimDeb{k}"] = pct(d["mean"], 1, True); macros[f"SimDebSE{k}"] = pct(d["se"], 1)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_simulation.tex", lines)


# ------------------------------------------------------------------ other numbers quoted in the text
def other_numbers(macros):
    s = j("vs_primary", "summary_sp500.json")
    R = s["reliability"]
    for k in ("fm_c", "fm2_c_s", "fm2_c_absm", "fm_d"):
        macros[k.replace("_", "")] = f(R[k]["mean"], 3, k == "fm_d"); macros["t" + k.replace("_", "")] = f(R[k]["t"], 1)
    macros["tfmTwocsLagTwentyFour"] = f(R["hac_lags"]["fm2_c_s"]["24"], 1)
    macros["tICdiffLagTwentyFour"] = f(R["hac_lags"]["ic_hi_minus_lo"]["24"], 1)
    for t in range(3):
        for h in ("slo", "shi"):
            macros[f"DS{t}{h}"] = f(R[f"ds_ic_absm{t}_{h}"]["mean"], 3)
    macros["CorrSVol"] = f(R["corr_s_vol"]["mean"]); macros["CorrSAbsM"] = f(R["corr_s_absm"]["mean"])
    for k in ("lo", "hi"):
        macros[f"R2{k}"] = pct(R[f"r2_{k}"]["mean"], 2, True); macros[f"MAE{k}"] = f(R[f"mae_{k}"]["mean"], 3)
        macros[f"AbsY{k}"] = f(R[f"absy_{k}"]["mean"], 3); macros[f"MAESk{k}"] = pct(R[f"maesk_{k}"]["mean"], 2, True)
        macros[f"Pear{k}"] = f(R[f"pear_{k}"]["mean"], 3)
    macros["tRTwodiff"] = f(R["r2_hi_minus_lo"]["t"], 1); macros["tMAEdiff"] = f(R["mae_hi_minus_lo"]["t"], 1)
    macros["tICdiff"] = f(R["ic_hi_minus_lo"]["t"], 1); macros["ICdiff"] = f(R["ic_hi_minus_lo"]["mean"], 3)
    macros["tMAESkdiff"] = f(R["maesk_hi_minus_lo"]["t"], 1)
    rel = pd.read_csv(os.path.join(RES, "vs_primary", "reliability_sp500.csv"), index_col=0)
    macros["SlopeLoMed"] = f(rel["slope_lo"].median()); macros["SlopeHiMed"] = f(rel["slope_hi"].median())
    ts = j("vs_primary", "timeseries_sp500.json")
    for h, v in ts["ic_term_structure"].items():
        macros[f"ICh{h}"] = f(v["ic"], 3)
    for lag, v in ts["rank_autocorr"].items():
        macros[f"AC{lag}"] = f(v, 2)
    macros["HalfLife"] = f(ts["half_life_months"], 1)
    macros["YearsGapPos"] = str(ts["years_gap_positive"]); macros["YearsTotal"] = str(ts["years_total"])
    macros["YearsICPos"] = str(ts["years_ic_positive"])
    for name, key in (("2006-2012", "A"), ("2013-2020", "B")):
        sp = ts["subperiods"][name]
        macros[f"Sub{key}dSR"] = f(sp["dsr_10"], 2, True)
        macros[f"Sub{key}lo"] = f(sp["dsr_ci_10"][0], 2, True); macros[f"Sub{key}hi"] = f(sp["dsr_ci_10"][1], 2, True)
        macros[f"Sub{key}raw"] = f(sp["raw_10"]); macros[f"Sub{key}eb"] = f(sp["eb_10"])
    pr = j("premia", "summary.json")
    macros["PremRhoSp"] = f(pr["spearman_absmean_sd"])
    ds = j("data_summary.json")
    cov = ds["sp500_coverage"]
    macros["CovTwoThousand"] = pct(cov["2000"], 0); macros["CovSix"] = pct(cov["2006"], 0)
    macros["CovThirteen"] = pct(cov["2013"], 0); macros["CovTwenty"] = pct(cov["2020"], 0)
    macros["CovEighteen"] = pct(cov["2018"], 0)
    macros["NBroken"] = str(ds["broken_dropped"]); macros["NspMin"] = str(ds["sp500_names_per_month_min"])
    macros["NspMax"] = str(ds["sp500_names_per_month_max"]); macros["NspSymbols"] = str(ds["sp500_symbols_total"])
    macros["NndxSix"] = str(ds["ndx_names_per_month_2006"]); macros["NndxNineteen"] = str(ds["ndx_names_per_month_2019"])
    macros["EndedStockMonths"] = str(ds["ended_stock_months"])
    from scipy.stats import spearmanr
    by = pd.read_csv(os.path.join(RES, "vs_primary", "by_year_sp500.csv"), index_col=0)
    covs = pd.Series({int(k): v for k, v in cov.items()}).reindex(by.index)
    macros["RhoGapCov"] = f(spearmanr(by["gap"], covs)[0], 2, True)
    macros["GapEighteenTwenty"] = f(by.loc[2018:2020, "gap"].mean(), 2); macros["GapSixTwelve"] = f(by.loc[2006:2012, "gap"].mean(), 2)
    e = s["ended_positions"]
    macros["EndRawTen"] = str(e["raw_10"][0]); macros["PosRawTen"] = f"{e['raw_10'][1]:,}".replace(",", "{,}")
    m = j("vs_primary", "meta.json")
    macros["FirstForecast"] = pd.Timestamp(m["first_oos"]).strftime("%B %Y")
    macros["RelMonths"] = str(s["n_months"])


def main():
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    macros = {}
    tab_portfolios(macros); tab_rules(macros); tab_decisions(macros); tab_robustness(macros)
    tab_simulation(macros); other_numbers(macros)
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
              "7": "Seven", "8": "Eight", "9": "Nine"}
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        fh.write("% Generated by src/tables.py from results/. Do not edit by hand.\n")
        for k, v in sorted(macros.items()):
            name = "".join(digits.get(ch, ch) for ch in k if ch.isalpha() or ch.isdigit())
            fh.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")
    print(len(macros), "macros written")


if __name__ == "__main__":
    main()
