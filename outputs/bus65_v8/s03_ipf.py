"""s03 - 단계 2·3. 날짜별 총량 R_t(d), IPF 시간대 몫 π_t(m,w,h), 서울 전체 A_t(d,h).

단계 2: R_t(d) = R_t(m,w) x ΣB(d) / mean_{d' 같은 m,w} ΣB(d')   (ΣB: 연구 정류장 board 합, 보간일 포함, exists True)
단계 3: IPF (월 x 주중/주말), 6유형(일반·어린이·청소년·경로·장애인·기타) x 24시간
  출발값 X0[t,h] = PDF 12쪽 유형 x 시간대 건수(버스+지하철, 월 전체)
  행 합 목표 s_t(m,w) = R_t / Σ_6 R,  열 합 목표 η(m,w,h) = PDF 8·9쪽 버스 시간대 비율
    [가정] 2025-07 표는 수준 오류라 비율만 사용, 2025-08 주말(9쪽)은 2025-07 주말 복사본이라 2025-07 주말 비율 사용
    (11/24 랩미팅 추정 outputs/bus65_v7/s01_eta.py 와 같은 처리)
  수렴: 행·열 최대 절대 오차 < 1e-12, 최대 100,000회
  π_t(h) = X[t,h] / Σ_h X[t,h]
A_t(d,h) = R_t(d) x π_t(m,w,h) (어린이·청소년·경로·장애인), 서울 전체 일반 = ΣB(d,h) - Σ_4 A_t(d,h)  (음수면 중단 조건)
출력: tables/s03_ipf_log.csv, s03_ipf.csv(X, π, p=X/η), s03_eta.csv, s03_Rd_YYYYMM.csv, s03_A_YYYYMM.csv, s03_Rd_check.csv
사용: python3 -I -B s03_ipf.py [YYYYMM,...]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

R = read_tab("s02_R.csv", dtype={"ym": str})
C = read_tab("s01_type_hour.csv", dtype={"ym": str})
DH = read_tab("s01_bus_hour.csv", dtype={"ym": str})
P = DH.pivot_table(index="hour", columns=["ym", "daytype"], values="bus")
same = bool((P[("202508", "주말")] == P[("202507", "주말")]).all())

E, LOG, X_ALL = [], [], []
PI = {}
for m in MS:
    for w, wk in [("weekday", "주중"), ("weekend", "주말")]:
        src = "202507" if (m == "202508" and w == "weekend" and same) else m
        col = P[(src, wk)].reindex(range(24)).to_numpy(float)
        eta = col / col.sum()
        note = []
        if src != m:
            note.append("[가정] 2025-08 주말 표가 2025-07 주말 복사본 -> 2025-07 주말 비율")
        if src == "202507":
            note.append("[가정] 2025-07 표 수준 오류, 비율만 사용")
        for h in range(24):
            E.append(dict(ym=m, daytype=w, hour=h, eta=eta[h], src_ym=src, note="; ".join(note)))
        s = R[(R.ym == m) & (R.daytype == w)].set_index("type").s.reindex(TYPES6).to_numpy()
        X = C[(C.ym == m) & (C.hour >= 0)].pivot(index="type", columns="hour", values="count").reindex(index=TYPES6, columns=range(24)).to_numpy(float)
        X0 = X.copy()
        for it in range(1, 100001):
            X *= (s / X.sum(1))[:, None]
            X *= (eta / X.sum(0))[None, :]
            er, ec = np.abs(X.sum(1) - s).max(), np.abs(X.sum(0) - eta).max()
            if max(er, ec) < 1e-12:
                break
        pi = X / X.sum(1, keepdims=True)
        LOG.append(dict(ym=m, daytype=w, iterations=it, converged=max(er, ec) < 1e-12, row_err=er, col_err=ec, eta_src=src))
        for i, t in enumerate(TYPES6):
            for h in range(24):
                X_ALL.append(dict(ym=m, daytype=w, type=t, hour=h, X=X[i, h], pi=pi[i, h], p=X[i, h] / eta[h],
                                  pi0=X0[i, h] / X0[i].sum(), p0=X0[i, h] / X0[:, h].sum()))
        PI[(m, w)] = pd.DataFrame(pi, index=TYPES6, columns=range(24))
save_tab(pd.DataFrame(E), "s03_eta.csv")
save_tab(pd.DataFrame(LOG), "s03_ipf_log.csv")
save_tab(pd.DataFrame(X_ALL), "s03_ipf.csv")
print(pd.DataFrame(LOG).to_string(index=False))

months = sys.argv[1].split(",") if len(sys.argv) > 1 else MS
chk = []
for m in months:
    b = pd.read_parquet(OUTD / f"board_{m}.parquet", columns=["date", "hour", "exists", "board"])
    sb = b[b.exists].groupby(["date", "hour"]).board.sum().unstack().reindex(columns=range(24)).fillna(0)
    day = pd.DataFrame({"date": sb.index, "sumB": sb.sum(1).to_numpy()})
    day["daytype"] = day.date.map(daytype_of)
    day["mean_sumB_mw"] = day.groupby("daytype").sumB.transform("mean")
    Rm = R[R.ym == m].pivot(index="daytype", columns="type", values="R")[TYPES6]
    for t in TYPES6:
        day[f"R_{t}"] = day.daytype.map(Rm[t]) * day.sumB / day.mean_sumB_mw
    save_tab(day, f"s03_Rd_{m}.csv")
    # 성질 확인: 같은 m,w 날 평균 = R_t(m,w)
    g = day.groupby("daytype")[[f"R_{t}" for t in TYPES6]].mean()
    for w in ["weekday", "weekend"]:
        for t in TYPES6:
            chk.append(dict(ym=m, daytype=w, type=t, mean_Rd=g.loc[w, f"R_{t}"], R=Rm.loc[w, t], diff=g.loc[w, f"R_{t}"] - Rm.loc[w, t]))
    # A_t(d,h)
    rows = []
    for _, r in day.iterrows():
        pi = PI[(m, r.daytype)]
        for h in range(24):
            o = dict(date=r.date, daytype=r.daytype, hour=h, sumB=sb.loc[r.date, h])
            for t in TYPES6:
                o[f"A_{TCOL.get(t, 'etc')}"] = r[f"R_{t}"] * pi.loc[t, h]
            rows.append(o)
    A = pd.DataFrame(rows)
    A["gen_city"] = A.sumB - A[["A_child", "A_teen", "A_eld", "A_dis"]].sum(1)
    A["gen_report"] = A.A_gen + A.A_etc   # 보고서로 계산한 일반(기타 포함)
    save_tab(A, f"s03_A_{m}.csv")
    neg = A[A.gen_city < 0]
    print(m, "서울 전체 일반 음수 칸:", len(neg), "최소 일반 비율", round(float((A.gen_city / A.sumB).min()), 4), flush=True)
    if len(neg):
        print(neg.to_string())
        sys.exit("중단 조건: 서울 전체 일반 음수")
C2 = pd.DataFrame(chk)
f = TAB / "s03_Rd_check.csv"
if f.exists():
    old = pd.read_csv(f, dtype={"ym": str})
    C2 = pd.concat([old[~old.ym.isin(C2.ym)], C2])
save_tab(C2.sort_values(["ym", "daytype", "type"]), "s03_Rd_check.csv")
print("R_t(d) 평균 - R_t(m,w) 최대 절대 차:", C2["diff"].abs().max())
