"""f07 - 점검 2)~5)와 비교표 두 개.

2) IPF 영향 (버전 kt): 기본 계산 대 최종값. 정류장 월 합 순위상관, 10% 넘게 바뀐 칸의 승차 비중, 가장 크게 바뀐 정류장 10곳(2025-08)
3) 극단값: 정류장 x 월 유형 비율(유형 승차 / board) 분포, 비율 상위 20 (하루 평균 승차가 그 달 중앙값 이상인 정류장),
   장애인 비율 변경 1-2 전후 (12/7 추정 n_dis_kt 대 이번 n_dis_kt)
4) 이전 추정과 비교: 11/17 경로 추정(interim/bus65_v5 est65_A) 대 이번 경로 승차 (정류장 월 합 순위상관, 14~16시 상위 20 겹침),
   12/7 추정(bus65_v8) 대 이번 추정 유형별 정류장 월 합 순위상관
5) 형태 점검: 행 수, exists 와 빈칸, dong8 빈칸, ars 5자리·정류장마다 하나, 칸마다 5유형 합 = board
표 1: 서울 하루 버스 총승차 (노선별OD 12일), 표 2: 유형별 하루 승차 (월 x 주중/주말 x 유형)
출력: tables/f07_*.csv, table1_daily_total.csv, table2_type_daily.csv
사용: python3 -I -B f07_checks.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
U = load_stops().set_index("node")
TY = ["gen", "child", "teen", "eld", "dis"]
KOR = {"gen": "일반", "child": "어린이", "teen": "청소년", "eld": "경로", "dis": "장애인"}
sp = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
nm = lambda m: U[f"stop_nm_{m}"].where(U[f"stop_nm_{m}"] != "", U.stop_nm)


def show(name, df):
    save_tab(df, f"f07_{name}.csv")
    print(f"\n== {name}\n{df.to_string(index=False)}", flush=True)


SMn = {m: pd.read_csv(TAB / f"f05_stopmonth_{m}.csv", dtype={"node": str}).set_index("node") for m in MS}
SMo = {m: pd.read_csv(OLDTAB / f"s08_stopmonth_{m}.csv", dtype={"node": str}).set_index("node") for m in MS}
S1n = {m: pd.read_csv(TAB / f"f05_stop1416_{m}.csv", dtype={"node": str}).set_index("node") for m in MS}
DHn = {m: pd.read_csv(TAB / f"f05_dh_{m}.csv", dtype={"date": str}) for m in MS}
DHo = {m: pd.read_csv(OLDTAB / f"s08_dh_{m}.csv", dtype={"date": str}) for m in MS}

# ================= 2) IPF 영향 (버전 kt)
rows, top = [], []
for m in MS:
    E = pd.read_parquet(NEW / f"est_{m}.parquet", columns=["node", "exists", "board"] + [f"n_{t}_kt" for t in TY])
    K = pd.read_parquet(NEW / f"ktbasic_{m}.parquet", columns=[f"n_{t}_kt_basic" for t in TY])
    ex = E.exists.to_numpy()
    bd = E.board.to_numpy()[ex]
    s = SMn[m][SMn[m].board > 0]
    for t in TY:
        f, b0 = E[f"n_{t}_kt"].to_numpy()[ex], K[f"n_{t}_kt_basic"].to_numpy()[ex]
        pos = b0 > 0
        rel = np.abs(f - b0) / np.where(pos, b0, np.nan)
        big = pos & (rel > 0.1)
        rows.append(dict(ym=m, type=KOR[t], stop_month_spearman=sp(s[f"n_{t}_kt_basic"], s[f"n_{t}_kt"]),
                         cells_basic_pos=int(pos.sum()), cells_changed_gt10=int(big.sum()),
                         board_share_changed_gt10=bd[big].sum() / bd.sum(), type_share_changed_gt10=f[big].sum() / f.sum(),
                         basic_neg_cells=int((b0 < -1e-9).sum()), basic_neg_sum=float(b0[b0 < -1e-9].sum()),
                         month_sum_basic=b0.sum(), month_sum_final=f.sum()))
        if m == "202508":
            d = (s[f"n_{t}_kt"] - s[f"n_{t}_kt_basic"])
            tt = d.abs().sort_values(ascending=False).head(10).index
            top.append(pd.DataFrame({"ym": m, "type": KOR[t], "rank": range(1, 11), "ars": U.ars.reindex(tt).to_numpy(), "stop_nm": nm(m).reindex(tt).to_numpy(),
                                     "board_month": s.board.reindex(tt).to_numpy(), "basic_month": s[f"n_{t}_kt_basic"].reindex(tt).to_numpy(),
                                     "final_month": s[f"n_{t}_kt"].reindex(tt).to_numpy(), "change": d.reindex(tt).to_numpy(),
                                     "change_rel": (d / s[f"n_{t}_kt_basic"]).reindex(tt).to_numpy()}))
    del E, K
show("check2_ipf", pd.DataFrame(rows).round(5))
show("check2_top10_202508", pd.concat(top).round(3))

# ================= 3) 극단값
rows, top, dq = [], [], []
for m in MS:
    s = SMn[m][SMn[m].board > 0].copy()
    s["daily"] = s.board / s.exists_days
    med = s.daily.median()
    for ver in ["kt", "d24", "kt2"]:
        for t in TY:
            r = s[f"n_{t}_{ver}"] / s.board
            q = r.quantile([.01, .5, .99, .999])
            rows.append(dict(ym=m, version=ver, type=KOR[t], stops=len(r), p1=q[.01], p50=q[.5], p99=q[.99], p999=q[.999], max=r.max(),
                             max_ars=U.ars.get(r.idxmax())))
    for t in ["child", "teen", "eld", "dis"]:
        r = (s[f"n_{t}_kt"] / s.board)[s.daily >= med].sort_values(ascending=False).head(20)
        top.append(pd.DataFrame({"ym": m, "type": KOR[t], "rank": range(1, 21), "ars": U.ars.reindex(r.index).to_numpy(),
                                 "stop_nm": nm(m).reindex(r.index).to_numpy(), "gu": U[f"gu_nm_{m}"].reindex(r.index).to_numpy(),
                                 "ratio": r.to_numpy(), "board_daily": s.daily.reindex(r.index).to_numpy(), "daily_median": med}))
    # 장애인 변경 전후
    o = SMo[m][SMo[m].board > 0]
    j = s.join(o[["board", "n_dis_kt"]], rsuffix="_1207", how="inner")
    rn, ro = j.n_dis_kt / j.board, j.n_dis_kt_1207 / j.board_1207
    qn, qo = rn.quantile([.01, .5, .99, .999]), ro.quantile([.01, .5, .99, .999])
    big = j.board / j.exists_days >= med
    tn = set(rn[big].sort_values(ascending=False).head(20).index)
    to = set(ro[big].sort_values(ascending=False).head(20).index)
    dq.append(dict(ym=m, stops=len(j), p1_1207=qo[.01], p1=qn[.01], p50_1207=qo[.5], p50=qn[.5], p99_1207=qo[.99], p99=qn[.99],
                   p999_1207=qo[.999], p999=qn[.999], max_1207=ro.max(), max=rn.max(), spearman_ratio=sp(rn, ro),
                   spearman_month_sum=sp(j.n_dis_kt, j.n_dis_kt_1207), top20_overlap=len(tn & to)))
show("check3_ratio_dist", pd.DataFrame(rows).round(5))
show("check3_top20", pd.concat(top).round(4))
show("check3_dis_before_after", pd.DataFrame(dq).round(5))

# ================= 4) 이전 추정과 비교
rows, top = [], []
for m in MS:
    v5 = read_parquet_drive(V5P / f"est_{m}.parquet", columns=["node", "hour", "est65_A"])
    v5m = v5.groupby("node").est65_A.sum()
    v5t = v5[v5.hour.isin([14, 15, 16])].groupby("node").est65_A.sum()
    del v5
    s = SMn[m][SMn[m].board > 0]
    j = s.join(v5m.rename("v5"), how="inner")
    s1 = S1n[m]
    t_new = set(s1.n_eld_kt.sort_values(ascending=False).head(20).index)
    t_v5 = set(v5t.sort_values(ascending=False).head(20).index)
    t_bd = set(s1.board.sort_values(ascending=False).head(20).index)
    rows.append(dict(ym=m, compare="11/17 경로 추정 est65_A 대 이번 경로(kt)", type="경로", stops=len(j), spearman_stop_month=sp(j.n_eld_kt, j.v5),
                     top20_1416_overlap=len(t_new & t_v5), top20_1416_overlap_new_vs_board=len(t_new & t_bd),
                     top20_1416_overlap_1117_vs_board=len(t_v5 & t_bd)))
    o = SMo[m]
    jj = s.join(o, rsuffix="_1207", how="inner")
    for ver in ["kt", "d24", "kt2"]:
        for t in TY:
            rows.append(dict(ym=m, compare=f"12/7 추정 대 이번 (버전 {ver})", type=KOR[t], stops=len(jj),
                             spearman_stop_month=sp(jj[f"n_{t}_{ver}"], jj[f"n_{t}_{ver}_1207"]),
                             sum_ratio_new_over_1207=jj[f"n_{t}_{ver}"].sum() / jj[f"n_{t}_{ver}_1207"].sum()))
show("check4_prev", pd.DataFrame(rows).round(4))

# ================= 5) 형태 점검
rows = []
for m in MS:
    E = pd.read_parquet(NEW / f"est_{m}.parquet")
    nd = len(month_days(m))
    ex = E.exists
    ncol = [c for c in E.columns if c.startswith("n_")]
    vals = E[["board"] + ncol]
    per_ver = {v: np.abs(E[[f"n_{t}_{v}" for t in TY]].sum(1) - E.board)[ex].max() for v in ["kt", "d24", "kt2"]}
    a = E.groupby("node").ars.nunique()
    rows.append(dict(ym=m, rows=len(E), rows_expected=10740 * nd * 24, ok_rows=len(E) == 10740 * nd * 24,
                     exists_true_null_cells=int(vals[ex].isna().sum().sum()), exists_false_nonnull_cells=int(vals[~ex].notna().sum().sum()),
                     dong8_blank_rows=int((E.dong8.fillna("") == "").sum()), dong8_blank_exists_rows=int((E.dong8.fillna("") == "")[ex].sum()),
                     ars_not5=int((~E.ars.str.fullmatch(r"\d{5}")).sum()), nodes=E.node.nunique(), nodes_with_multi_ars=int((a > 1).sum()),
                     ars_shared_by_nodes=int((E.groupby("ars").node.nunique() > 1).sum()),
                     neg_cells=int((vals[ex] < -1e-9).sum().sum()), topis_col="topis_daily_avg" in E.columns,
                     **{f"sum_minus_board_absmax_{v}": float(x) for v, x in per_ver.items()},
                     holiday_rows=int(E.is_holiday.sum()), holiday_daytype=";".join(sorted(E[E.is_holiday].daytype.unique())),
                     imputed_dates=";".join(sorted(E[E.imputed].date.unique()))))
    del E
show("check5_shape", pd.DataFrame(rows))

# ================= 표 1. 서울 하루 버스 총승차 (노선별OD 12일)
RDt = lambda n: pd.read_csv(OLDTAB / n, dtype={"ym": str, "date": str})
T10 = RDt("s10_route_dates.csv")
BT = RDt("s01_bus_total.csv")
rows = []
for r in T10.itertuples():
    rdn = pd.read_csv(TAB / f"f02_Rd_{r.ym}.csv", dtype={"date": str}).set_index("date")
    wk = {"weekday": "주중", "weekend": "주말"}[daytype_of(r.date)]
    bt = BT[(BT.ym == r.ym) & (BT.daytype == wk)].iloc[0]
    rep, rep_src = (bt.bus_total_bytype, "15쪽 버스 유형별 일평균(승차기준)") if r.ym == "202507" else (bt.bus_total, f"{8 if wk == '주중' else 9}쪽 버스 이용건수")
    base = dict(date=f"{r.date[:4]}-{r.date[4:6]}-{r.date[6:]}", weekday=r.weekday, daytype=wk, topis_matched=r.topis_matched, topis_total=r.topis_total,
                report_month_avg=rep, report_src=f"{r.ym[:4]}-{r.ym[4:]} {wk} 평균, {rep_src}")
    d25 = rdn.loc[r.date, "sumB"]
    rows.append(dict(base, kind="D25 원자료(이번 추정)" if r.date == "20240820" else "D25(이번 추정)", d25_seoul=d25))
    if r.date == "20240820":
        rows.append(dict(base, kind="12/7 추정 D16 보간값", d25_seoul=rdn.loc[r.date, "sumB_1207"]))
T1 = pd.DataFrame(rows)
T1["d25_over_topis_matched"] = T1.d25_seoul / T1.topis_matched
T1["d25_over_report"] = T1.d25_seoul / T1.report_month_avg
T1 = T1[["date", "weekday", "kind", "d25_seoul", "topis_matched", "topis_total", "report_month_avg", "report_src", "d25_over_topis_matched", "d25_over_report"]]
save_tab(T1, "table1_daily_total.csv")
print(T1.to_string(index=False))

# ================= 표 2. 유형별 하루 승차
R = RDt("s02_R.csv")
rows = []
v5d = {}
for m in MS:
    v5 = read_parquet_drive(V5P / f"est_{m}.parquet", columns=["date", "est65_A"])
    v5["date"] = v5.date.astype(str).str.replace("-", "").str[:8]
    v5d[m] = v5.groupby("date").est65_A.sum()
    del v5
    dn = DHn[m].groupby("date").sum(numeric_only=True)
    do = DHo[m].groupby("date").sum(numeric_only=True)
    for w in ["weekday", "weekend"]:
        ds = [d for d in month_days(m) if daytype_of(d) == w]
        Rm = R[(R.ym == m) & (R.daytype == w)].set_index("type").R
        for t in TY:
            rep = Rm["일반"] + Rm["기타"] if t == "gen" else Rm[KOR[t]]
            r = dict(ym=f"{m[:4]}-{m[4:]}", daytype={"weekday": "주중", "weekend": "주말"}[w], type=KOR[t] + (" (일반+기타)" if t == "gen" else ""),
                     report_R=rep)
            for ver in ["kt", "d24", "kt2"]:
                r[f"new_{ver}"] = dn.loc[ds, f"n_{t}_{ver}"].mean()
            r["old_1207_kt"] = do.loc[ds, f"n_{t}_kt"].mean()
            r["v5_1117_eld"] = v5d[m].reindex(ds).mean() if t == "eld" else np.nan
            r["new_kt_over_report"] = r["new_kt"] / rep
            rows.append(r)
T2 = pd.DataFrame(rows)
save_tab(T2, "table2_type_daily.csv")
print(T2.round(1).to_string(index=False))
