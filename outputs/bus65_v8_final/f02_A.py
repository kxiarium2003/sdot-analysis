"""f02 - 단계 2·3 다시 계산: 날짜별 총량 R_t(d), 서울 전체 A_t(d,h).

단계 1 R_t(m,w), IPF 시간대 몫 π_t(m,w,h) 는 변경 없음 -> 12/7 추정 표(interim/bus65_v8/tables/s02_R.csv, s01_*)로 다시 계산하고
  12/7 값(s03_ipf.csv)과 같은지 확인한다 (계산식은 outputs/bus65_v8/s03_ipf.py 와 같음).
R_t(d) = R_t(m,w) x ΣB(d) / mean_{d' 같은 m,w} ΣB(d')   (ΣB: 연구 정류장 board 합, exists True, 보간일 포함)
  2024-08 은 board 가 바뀌어(8/20 원자료, 8/21 D16 - D25 30일) 날짜별 값이 바뀐다. 월 x 주중/주말 평균은 R_t(m,w) 와 같아야 한다(중단 조건).
A_t(d,h) = R_t(d) x π_t(m,w,h), 서울 전체 일반 = ΣB(d,h) - Σ_4 A_t(d,h)  (음수면 중단 조건)
출력: tables/f02_Rd_YYYYMM.csv, f02_A_YYYYMM.csv, f02_Rd_check.csv, f02_pi_check.csv
사용: python3 -I -B f02_A.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

rt = lambda n, **k: pd.read_csv(OLDTAB / n, **k)
R = rt("s02_R.csv", dtype={"ym": str})
Cc = rt("s01_type_hour.csv", dtype={"ym": str})
DH = rt("s01_bus_hour.csv", dtype={"ym": str})
P = DH.pivot_table(index="hour", columns=["ym", "daytype"], values="bus")
same = bool((P[("202508", "주말")] == P[("202507", "주말")]).all())
PI, pchk = {}, []
OLDPI = rt("s03_ipf.csv", dtype={"ym": str})
for m in MS:
    for w, wk in [("weekday", "주중"), ("weekend", "주말")]:
        srcm = "202507" if (m == "202508" and w == "weekend" and same) else m
        col = P[(srcm, wk)].reindex(range(24)).to_numpy(float)
        eta = col / col.sum()
        s = R[(R.ym == m) & (R.daytype == w)].set_index("type").s.reindex(TYPES6).to_numpy()
        X = Cc[(Cc.ym == m) & (Cc.hour >= 0)].pivot(index="type", columns="hour", values="count").reindex(index=TYPES6, columns=range(24)).to_numpy(float)
        for it in range(1, 100001):
            X *= (s / X.sum(1))[:, None]
            X *= (eta / X.sum(0))[None, :]
            if max(np.abs(X.sum(1) - s).max(), np.abs(X.sum(0) - eta).max()) < 1e-12:
                break
        pi = pd.DataFrame(X / X.sum(1, keepdims=True), index=TYPES6, columns=range(24))
        PI[(m, w)] = pi
        o = OLDPI[(OLDPI.ym == m) & (OLDPI.daytype == w)].pivot(index="type", columns="hour", values="pi").reindex(index=TYPES6, columns=range(24))
        pchk.append(dict(ym=m, daytype=w, iterations=it, pi_absdiff_vs_1207_max=float(np.abs(pi.to_numpy() - o.to_numpy()).max())))
save_tab(pd.DataFrame(pchk), "f02_pi_check.csv")
print(pd.DataFrame(pchk).to_string(index=False))

chk = []
for m in MS:
    b = pd.read_parquet(src(f"board_{m}.parquet"), columns=["date", "hour", "exists", "board"])
    sb = b[b.exists].groupby(["date", "hour"]).board.sum().unstack().reindex(index=month_days(m), columns=range(24)).fillna(0)
    day = pd.DataFrame({"date": sb.index, "sumB": sb.sum(1).to_numpy()})
    day["daytype"] = day.date.map(daytype_of)
    day["mean_sumB_mw"] = day.groupby("daytype").sumB.transform("mean")
    Rm = R[R.ym == m].pivot(index="daytype", columns="type", values="R")[TYPES6]
    for t in TYPES6:
        day[f"R_{t}"] = day.daytype.map(Rm[t]) * day.sumB / day.mean_sumB_mw
    old = pd.read_csv(OLDTAB / f"s03_Rd_{m}.csv", dtype={"date": str}).set_index("date")
    day["sumB_1207"] = day.date.map(old.sumB)
    for t in T4:
        day[f"R_{t}_1207"] = day.date.map(old[f"R_{t}"])
    save_tab(day, f"f02_Rd_{m}.csv")
    g = day.groupby("daytype")[[f"R_{t}" for t in TYPES6]].mean()
    for w in ["weekday", "weekend"]:
        for t in TYPES6:
            chk.append(dict(ym=m, daytype=w, type=t, mean_Rd=g.loc[w, f"R_{t}"], R=Rm.loc[w, t], diff=g.loc[w, f"R_{t}"] - Rm.loc[w, t]))
    rows = []
    for _, r in day.iterrows():
        pi = PI[(m, r.daytype)]
        for h in range(24):
            o = dict(date=r.date, daytype=r.daytype, hour=h, sumB=sb.loc[r.date, h])
            for t in TYPES6:
                o[f"A_{TCOL.get(t, 'etc')}"] = r[f"R_{t}"] * pi.loc[t, h]
            o.update({f"pi_{TCOL.get(t, 'etc')}": pi.loc[t, h] for t in TYPES6})
            rows.append(o)
    A = pd.DataFrame(rows)
    A["gen_city"] = A.sumB - A[["A_child", "A_teen", "A_eld", "A_dis"]].sum(1)
    A["gen_report"] = A.A_gen + A.A_etc
    save_tab(A, f"f02_A_{m}.csv")
    neg = A[A.gen_city < 0]
    print(m, "서울 전체 일반 음수 칸:", len(neg), "최소 일반 비율", round(float((A.gen_city / A.sumB).min()), 4), flush=True)
    if len(neg):
        print(neg.to_string())
        sys.exit("중단 조건: 서울 전체 일반 음수")
C2 = pd.DataFrame(chk)
save_tab(C2, "f02_Rd_check.csv")
mx = C2["diff"].abs().max()
print("R_t(d) 평균 - R_t(m,w) 최대 절대 차:", mx)
if mx > 1e-6:
    sys.exit("중단 조건: 월 평균이 보고서 계산값과 다름")
