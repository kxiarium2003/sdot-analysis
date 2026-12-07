"""s09 - 검증 1)~3), 5)~9) (4는 s10_topis.py). 결과 표는 Drive interim/bus65_v8/tables/s09_*.csv, 요약은 표준 출력.

사용: python3 -I -B s09_checks.py YYYYMM[,YYYYMM]   (있는 달만)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
months = sys.argv[1].split(",")
U = load_stops().set_index("node")
R = read_tab("s02_R.csv", dtype={"ym": str})
TY = ["child", "teen", "eld", "dis"]
TK = {"child": "어린이", "teen": "청소년", "eld": "경로", "dis": "장애인", "gen": "일반"}
VV = ["kt", "d24", "kt2"]
out = {}


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])[0] if m.sum() > 2 else np.nan


def show(name, df):
    save_tab(df, f"s09_{name}.csv")
    print(f"\n### {name}\n" + df.to_string(index=False), flush=True)


# ================= 1) 합계 점검
DH = {m: read_tab(f"s08_dh_{m}.csv", dtype={"date": str}) for m in months}
rows = []
for m in months:
    d = DH[m].copy()
    d["daytype"] = d.date.map(daytype_of)
    day = d.groupby(["date", "daytype"]).sum(numeric_only=True).reset_index()
    A = read_tab(f"s03_A_{m}.csv", dtype={"date": str})
    Ad = A.groupby(["date", "daytype"]).sum(numeric_only=True).reset_index()
    for w in ["weekday", "weekend"]:
        g = day[day.daytype == w]
        ga = Ad[Ad.daytype == w]
        Rm = R[(R.ym == m) & (R.daytype == w)].set_index("type").R
        o = dict(ym=m, daytype=w, days=len(g))
        for v in VV:
            for t in TY:
                o[f"{t}_{v}_minus_R"] = g[f"n_{t}_{v}"].mean() - Rm[TK[t]]
        o["R_gen_report(일반+기타)"] = Rm["일반"] + Rm["기타"]
        o["gen_city_daily"] = g["n_gen_kt"].mean()
        o["gen_diff_pct"] = 100 * (o["gen_city_daily"] / o["R_gen_report(일반+기타)"] - 1)
        o["D25_board_daily"] = g.board.mean()
        rows.append(o)
S1 = pd.DataFrame(rows)
bt = read_tab("s01_bus_total.csv", dtype={"ym": str})
bt = bt[bt.daytype.isin(["주중", "주말"])].assign(daytype=lambda x: x.daytype.map({"주중": "weekday", "주말": "weekend"}))
S1 = S1.merge(bt[["ym", "daytype", "bus_total", "bus_total_bytype"]], on=["ym", "daytype"])
S1["pdf_ref"] = np.where(S1.ym == "202507", S1.bus_total_bytype, S1.bus_total)
S1["pdf_ref_src"] = np.where(S1.ym == "202507", "15쪽(승차기준)", "8·9쪽")
S1["D25_over_pdf"] = S1.D25_board_daily / S1.pdf_ref
show("check1_totals", S1.round(6))
show("check1_cells", read_tab("s08_ipf_log.csv", dtype={"ym": str}))
show("check1_neg_basic", read_tab("s08_neg.csv", dtype={"ym": str}))

# ================= 2) D12 총량 점검: Σ B w / Σ B vs s_t, 시간대별 vs IPF p_t(h)
IP = read_tab("s03_ipf.csv", dtype={"ym": str})
rows, hrows = [], []
for m in months:
    W = read_tab(f"s08_wcheck_{m}.csv", dtype={"date": str})
    W["daytype"] = W.date.map(daytype_of)
    for w in ["weekday", "weekend"]:
        g = W[W.daytype == w]
        Rm = R[(R.ym == m) & (R.daytype == w)].set_index("type").s
        for c, t in [("w_child_kt", "어린이"), ("w_teen_kt", "청소년"), ("w_eld_kt", "경로"), ("w_child_kt2", "어린이"), ("w_teen_kt2", "청소년"),
                     ("w_child_d24", "어린이"), ("w_teen_d24", "청소년"), ("w_dis_d24", "장애인")]:
            lev = (g[c] * g.sumB).sum() / g.sumB.sum()
            hh = g.assign(x=g[c] * g.sumB).groupby("hour")[["x", "sumB"]].sum()
            hr = hh.x / hh.sumB
            p = IP[(IP.ym == m) & (IP.daytype == w) & (IP.type == t)].set_index("hour").p
            rows.append(dict(ym=m, daytype=w, weight=c, type=t, weight_only_share=lev, report_s=Rm[t], ratio=lev / Rm[t],
                             hour_corr_vs_ipf_p=pearsonr(hr.reindex(range(24)), p.reindex(range(24)))[0]))
            for h in range(24):
                hrows.append(dict(ym=m, daytype=w, weight=c, hour=h, weight_only_share=hr[h], ipf_p=p[h]))
show("check2_d12_level", pd.DataFrame(rows).round(5))
save_tab(pd.DataFrame(hrows), "s09_check2_d12_hour.csv")

# ================= 3) 11/17 경로 추정(interim/bus65_v5, est65_A) vs 이번 경로
rows = []
for m in months:
    v5 = read_parquet_drive(V5P / f"est_{m}.parquet", columns=["date", "est65_A"])
    v5["date"] = v5.date.astype(str).str.replace("-", "").str[:8]
    v5d = v5.groupby("date").est65_A.sum()
    d = DH[m].groupby("date")[["n_eld_kt", "board"]].sum()
    d["v5"] = v5d
    d["daytype"] = d.index.map(daytype_of)
    for w, g in d.groupby("daytype"):
        rows.append(dict(ym=m, daytype=w, v5_eld_daily=g.v5.mean(), v8_eld_daily=g.n_eld_kt.mean(), ratio_v8_v5=g.n_eld_kt.mean() / g.v5.mean(),
                         R_bus_only_eld=None))
S3 = pd.DataFrame(rows)
A10 = read_tab("s01_types.csv", dtype={"ym": str})
bus_eld = A10[(A10.row == "버스") & (A10.type == "경로") & A10.period.isin(["주중평균", "주말평균"])].assign(
    daytype=lambda x: x.period.map({"주중평균": "weekday", "주말평균": "weekend"}))[["ym", "daytype", "trips"]]
S3 = S3.drop(columns="R_bus_only_eld").merge(bus_eld.rename(columns={"trips": "pdf10_bus_row_eld"}), on=["ym", "daytype"])
show("check3_v5_eld", S3.round(1))

# ================= 5) 교차 비교 (정류장 x 월)
SM = {m: read_tab(f"s08_stopmonth_{m}.csv", dtype={"node": str}).set_index("node") for m in months}
D24S = {m: pd.read_parquet(OUTD / f"d24_dis_summary_{m}.parquet") for m in months}
rows = []
for m in months:
    s = SM[m][SM[m].board > 0]
    d24 = D24S[m].groupby("node")[["n", "c_child", "c_teen", "c_eld", "c_dis"]].sum()
    for thr in [0, 100, 1000]:
        dd = d24[d24.n >= max(thr, 1)]
        j = s.join(dd, how="inner")
        for t in ["child", "teen"]:
            rows.append(dict(ym=m, test="kt 비율 vs D24 환승 비율", type=t, d24_month_n_min=thr, stops=len(j),
                             spearman=sp((j[f"n_{t}_kt"] / j.board).to_numpy(), (j[f"c_{t}"] / j.n).to_numpy())))
    for t in ["child", "teen"]:
        rows.append(dict(ym=m, test="kt vs kt2 (나이 구간)", type=t, d24_month_n_min=np.nan, stops=len(s),
                         spearman=sp((s[f"n_{t}_kt"] / s.board).to_numpy(), (s[f"n_{t}_kt2"] / s.board).to_numpy())))
        rows.append(dict(ym=m, test="kt vs kt2 건수", type=t, d24_month_n_min=np.nan, stops=len(s),
                         spearman=sp(s[f"n_{t}_kt"].to_numpy(), s[f"n_{t}_kt2"].to_numpy())))
    for t in ["child", "teen", "dis"]:
        rows.append(dict(ym=m, test="d24 시간대 비율 vs d24 월 비율", type=t, d24_month_n_min=np.nan, stops=len(s),
                         spearman=sp((s[f"n_{t}_d24"] / s.board).to_numpy(), (s[f"n_{t}_d24m"] / s.board).to_numpy())))
    for t in ["child", "teen"]:
        rows.append(dict(ym=m, test="kt vs d24 (비율)", type=t, d24_month_n_min=np.nan, stops=len(s),
                         spearman=sp((s[f"n_{t}_kt"] / s.board).to_numpy(), (s[f"n_{t}_d24"] / s.board).to_numpy())))
show("check5_cross", pd.DataFrame(rows).round(4))

# ================= 6) 장애인
DD = {m: pd.read_parquet(OUTD / f"d24_day_{m}.parquet") for m in months}
rows, hrows = [], []
for m in months:
    d = DD[m]
    d["daytype"] = d.date.map(daytype_of)
    rows.append(dict(ym=m, daytype="month", n=d.n.sum(), dis=d.c_dis.sum(), r_dis=d.c_dis.sum() / d.n.sum()))
    for w, g in d.groupby("daytype"):
        rows.append(dict(ym=m, daytype=w, n=g.n.sum(), dis=g.c_dis.sum(), r_dis=g.c_dis.sum() / g.n.sum()))
    hh = d.groupby("hour")[["n", "c_dis"]].sum()
    for h, r in hh.iterrows():
        hrows.append(dict(ym=m, hour=h, n=r.n, dis=r.c_dis, d24_r_dis=r.c_dis / r.n))
C6 = pd.DataFrame(rows)
bus_row = A10[(A10.row == "버스") & A10.period.isin(["주중평균", "주말평균"])].pivot_table(index=["ym", "period"], columns="type", values="trips").reset_index()
bus_row["daytype"] = bus_row.period.map({"주중평균": "weekday", "주말평균": "weekend"})
bus_row["pdf10_bus_dis_share"] = bus_row["장애인"] / bus_row["전체"]
C6 = C6.merge(bus_row[["ym", "daytype", "pdf10_bus_dis_share"]], on=["ym", "daytype"], how="left")
C6["R_dis_share_s"] = C6.apply(lambda r: R[(R.ym == r.ym) & (R.daytype == r.daytype) & (R.type == "장애인")].s.sum() if r.daytype != "month" else np.nan, axis=1)
show("check6_dis_city", C6.round(5))
TH = read_tab("s01_type_hour.csv", dtype={"ym": str})
H6 = pd.DataFrame(hrows)
x = TH[TH.hour >= 0].pivot_table(index=["ym", "hour"], columns="type", values="count").reset_index()
x["pdf12_dis_share"] = x["장애인"] / x["전체"]
x["pdf12_dis_hourdist"] = x["장애인"] / x.groupby("ym")["장애인"].transform("sum")
H6 = H6.merge(x[["ym", "hour", "pdf12_dis_share", "pdf12_dis_hourdist"]], on=["ym", "hour"])
H6["d24_dis_hourdist"] = H6.dis / H6.groupby("ym").dis.transform("sum")
ipd = IP[IP.type == "장애인"]
for w in ["weekday", "weekend"]:
    z = ipd[ipd.daytype == w][["ym", "hour", "p", "pi"]].rename(columns={"p": f"ipf_dis_share_{w}", "pi": f"ipf_pi_dis_{w}"})
    H6 = H6.merge(z, on=["ym", "hour"])
save_tab(H6, "s09_check6_dis_hour.csv")
cr = []
for m, g in H6.groupby("ym"):
    cr.append(dict(ym=m, share_d24_vs_pdf12=pearsonr(g.d24_r_dis, g.pdf12_dis_share)[0],
                   share_d24_vs_ipf_wd=pearsonr(g.d24_r_dis, g.ipf_dis_share_weekday)[0],
                   share_pdf12_vs_ipf_wd=pearsonr(g.pdf12_dis_share, g.ipf_dis_share_weekday)[0],
                   dist_d24_vs_pdf12=pearsonr(g.d24_dis_hourdist, g.pdf12_dis_hourdist)[0],
                   dist_d24_vs_pi_wd=pearsonr(g.d24_dis_hourdist, g.ipf_pi_dis_weekday)[0],
                   dist_d24_vs_pi_we=pearsonr(g.d24_dis_hourdist, g.ipf_pi_dis_weekend)[0],
                   max_gap_share_hour=int((g.d24_r_dis - g.pdf12_dis_share).abs().idxmax() - g.index.min()),
                   max_gap_share_pp=100 * (g.d24_r_dis - g.pdf12_dis_share).abs().max()))
show("check6_dis_hour_corr", pd.DataFrame(cr).round(4))
# 정류장 x 시간대 분포
rows = []
for m in months:
    S = D24S[m]
    grid = pd.DataFrame({"node": np.repeat(U.index.to_numpy(), 24), "hour": np.tile(np.arange(24), len(U))}).merge(S, on=["node", "hour"], how="left").fillna({"n": 0, "c_dis": 0})
    nz = grid[grid.n > 0]
    q = nz.n.quantile([.1, .25, .5, .75, .9, .99])
    qr = nz.r_dis.quantile([.1, .25, .5, .75, .9, .99])
    rows.append(dict(ym=m, cells=len(grid), zero_cells_share=(grid.n == 0).mean(), lt10_cells_share=(grid.n < 10).mean(),
                     **{f"n_p{int(k * 100)}": v for k, v in q.items()}, **{f"rdis_p{int(k * 100)}": v for k, v in qr.items()},
                     rdis_zero_share_nonzero_cells=(nz.c_dis == 0).mean()))
show("check6_dis_stophour_dist", pd.DataFrame(rows).round(4))
# 정류장 한 달 비율 상위 20 (하한: 그 달 정류장 한 달 환승 건수 중앙값 이상 -> 아래에서 값 출력)
top, stab, qs = [], [], []
for m in months:
    st = D24S[m].groupby("node")[["n", "c_dis"]].sum()
    st["r"] = st.c_dis / st.n
    thr = float(st.n.quantile(.75))   # 하한: 그 달 정류장 한 달 환승 건수 75분위 (분위수는 s09_check6_dis_stopmonth_q.csv)
    qs.append(dict(ym=m, stops=len(st), **{f"n_p{int(k * 100)}": v for k, v in st.n.quantile([.1, .25, .5, .75, .9, .99]).items()}))
    t = st[st.n >= thr].sort_values("r", ascending=False).head(20).reset_index()
    t["ars"] = t.node.map(U.ars); t["stop_nm"] = t.node.map(U[f"stop_nm_{m}"].where(U[f"stop_nm_{m}"] != "", U.stop_nm))
    t["gu"] = t.node.map(U[f"gu_nm_{m}"]); t["ym"] = m; t["n_min"] = thr; t["rank"] = range(1, 21)
    top.append(t)
show("check6_dis_stopmonth_q", pd.DataFrame(qs).round(1))
show("check6_dis_top20", pd.concat(top)[["ym", "rank", "ars", "stop_nm", "gu", "n", "c_dis", "r", "n_min"]].round(4))
for y in ["2024", "2025"]:
    a, b = f"{y}07", f"{y}08"
    if a in months and b in months:
        s1 = D24S[a].groupby("node")[["n", "c_dis"]].sum(); s2 = D24S[b].groupby("node")[["n", "c_dis"]].sum()
        j = s1.join(s2, lsuffix="_7", rsuffix="_8", how="inner")
        j = j[(j.n_7 > 0) & (j.n_8 > 0)]
        nmin = j[["n_7", "n_8"]].min(1)
        for lo, hi in [(1, np.inf), (1, 100), (100, 1000), (1000, 3000), (3000, np.inf)]:
            g = j[(nmin >= lo) & (nmin < hi)]
            stab.append(dict(year=y, month_n_bin=f"{lo}~{hi}", stops=len(g), spearman_r_dis_7_vs_8=sp((g.c_dis_7 / g.n_7).to_numpy(), (g.c_dis_8 / g.n_8).to_numpy())))
if stab:
    show("check6_dis_stability", pd.DataFrame(stab).round(4))
rows = []
for m in months:
    s = SM[m][SM[m].board > 0]
    rows.append(dict(ym=m, stops=len(s), spearman_count_kt_vs_flat=sp(s.n_dis_kt.to_numpy(), s.n_dis_flat.to_numpy()),
                     spearman_ratio_kt_vs_flat=sp((s.n_dis_kt / s.board).to_numpy(), (s.n_dis_flat / s.board).to_numpy())))
show("check6_dis_kt_vs_flat", pd.DataFrame(rows).round(4))

# ================= 7) 상위 정류장 (14~16시 하루 평균, 버전 kt)
nm = lambda n, m: U.loc[n, f"stop_nm_{m}"] if U.loc[n, f"stop_nm_{m}"] else U.loc[n, "stop_nm"]
rows, ov, rk, rt = [], [], [], []
for m in months:
    s = read_tab(f"s08_stop1416_{m}.csv", dtype={"node": str}).set_index("node")
    s = s[s.exists_days > 0]
    cols = {"board": "board", **{t: f"n_{t}_kt" for t in ["gen"] + TY}}
    avg = pd.DataFrame({k: s[c] / s.exists_days for k, c in cols.items()})
    tops = {}
    for k in cols:
        t = avg[k].sort_values(ascending=False).head(20)
        tops[k] = list(t.index)
        for i, (n, v) in enumerate(t.items(), 1):
            rows.append(dict(ym=m, type=k, rank=i, ars=U.loc[n, "ars"], stop_nm=nm(n, m), per_day_1416=v))
    for a in cols:
        for b in cols:
            if a < b:
                ov.append(dict(ym=m, a=a, b=b, overlap_top20=len(set(tops[a]) & set(tops[b]))))
        rk.append(dict(ym=m, type=a, spearman_vs_board_all_stops=sp(avg[a].to_numpy(), avg.board.to_numpy())))
    # 비율 상위 20: 하루 평균 14~16시 승차 하한 = 그 달 분포의 중앙값
    thr = float(avg.board.quantile(.5))
    for k in ["gen"] + TY:
        r = (avg[k] / avg.board)[avg.board >= thr].sort_values(ascending=False).head(20)
        for i, (n, v) in enumerate(r.items(), 1):
            rt.append(dict(ym=m, type=k, rank=i, ars=U.loc[n, "ars"], stop_nm=nm(n, m), gu=U.loc[n, f"gu_nm_{m}"], ratio=v,
                           board_per_day_1416=avg.board[n], board_min=thr))
show("check7_top20_count", pd.DataFrame(rows).round(2))
show("check7_overlap", pd.DataFrame(ov))
show("check7_rank_vs_board", pd.DataFrame(rk).round(5))
show("check7_top20_ratio", pd.DataFrame(rt).round(4))

# ================= 8) D30
import glob as _g
f = _g.glob(str(DATA1 / "D30_gu_usertype_transit" / "*.xlsx"))[0]
D = []
for y in ["2021", "2022", "2023", "2024"]:
    x = pd.read_excel(f, sheet_name=y, header=None).iloc[3:, :7]
    x.columns = ["g1", "g2", "g3", "소계", "버스", "지하철", "택시"]
    x = x[x.g3.notna() & (x.g3.astype(str).str.strip() != "")]
    x["g2"] = x.g2.replace("", np.nan).ffill().astype(str).str.replace(r"\d\)", "", regex=True)
    x["year"] = y
    D.append(x)
D = pd.concat(D)
D["버스"] = pd.to_numeric(D["버스"].replace("-", 0), errors="coerce")
ty = D[D.g2 == "유형별"].pivot_table(index="g3", columns="year", values="버스")
rows = []
for y in ty.columns:
    v = ty[y]
    tot = v.reindex(TYPES6).sum()
    rows.append(dict(src=f"D30 {y} 연간", **{t: (v.get(t, 0) + (v.get("기타", 0) if t == "일반" else 0)) / tot for t in ["일반", "어린이", "청소년", "경로", "장애인"]}, bus_total=tot))
for m in MS:
    nd = ndays(m)
    g = R[R.ym == m].assign(n=lambda z: z.daytype.map(nd))
    tot = (g.R * g.n).sum()
    sh = {t: (g[g.type == t].R * g[g.type == t].n).sum() / tot for t in TYPES6}
    sh["일반"] += sh.pop("기타")
    rows.append(dict(src=f"보고서 계산 {m} (월, 기타는 일반에)", **sh, bus_total=np.nan))
rows.append(dict(src="D30 2025", 일반=np.nan, 어린이=np.nan, 청소년=np.nan, 경로=np.nan, 장애인=np.nan, bus_total=np.nan))
show("check8_d30", pd.DataFrame(rows).round(5))

# ================= 9) 그 밖: 시간대 유형 비율(서울), 구별 경로·어린이 비율, 버전 차이 큰 정류장
rows = []
for m in months:
    d = DH[m].copy()
    d["daytype"] = d.date.map(daytype_of)
    g = d.groupby(["daytype", "hour"])[["board"] + [f"n_{t}_kt" for t in ["gen"] + TY]].sum()
    for c in [f"n_{t}_kt" for t in ["gen"] + TY]:
        g["share_" + c[2:]] = g[c] / g.board
    g = g.reset_index(); g["ym"] = m
    rows.append(g[["ym", "daytype", "hour"] + [c for c in g.columns if c.startswith("share_")]])
show("check9_hour_share", pd.concat(rows).round(4))
rows = []
for m in months:
    s = SM[m].copy()
    s["gu"] = s.index.map(U[f"gu_nm_{m}"])
    g = s.groupby("gu")[["board"] + [f"n_{t}_{v}" for v in VV for t in TY]].sum()
    for v in VV:
        for t in TY:
            g[f"r_{t}_{v}"] = g[f"n_{t}_{v}"] / g.board
    g = g.reset_index(); g["ym"] = m
    rows.append(g[["ym", "gu", "board"] + [c for c in g.columns if c.startswith("r_")]])
show("check9_gu", pd.concat(rows).round(4))
rows = []
for m in months:
    s = SM[m][SM[m].board >= SM[m].board.quantile(.5)]
    for t in ["child", "teen"]:
        r1, r2 = s[f"n_{t}_kt"] / s.board, s[f"n_{t}_d24"] / s.board
        dif = (r2 - r1).sort_values()
        for n in list(dif.index[:5]) + list(dif.index[-5:]):
            rows.append(dict(ym=m, type=t, ars=U.loc[n, "ars"], stop_nm=nm(n, m), gu=U.loc[n, f"gu_nm_{m}"], board_month=s.board[n],
                             ratio_kt=r1[n], ratio_d24=r2[n], d24_minus_kt=dif[n]))
show("check9_version_gap", pd.DataFrame(rows).round(4))
