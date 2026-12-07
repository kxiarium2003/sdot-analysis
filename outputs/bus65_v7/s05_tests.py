"""s05 - 시험.

1. D24 경로 시험(v5 s04_tests.py 와 같은 규칙): 그 달 D24 경로 30건 이상 정류장,
   (a) 정류장 경로 비율(경로 추정 ÷ B, 월 합) 대 D24 경로 비율 스피어만
   (b) 시험 정류장 3개 이상인 행정동(dong8)별 스피어만의 승차 가중 평균
   계열: v7a(a_eld), d(d_eld), v7b(b_eld), 참고 v6(est_eld, v6 s04_stop_day), v5 A·B·C 기존 값(table_test1_d24.csv)
2. 시간대: 경로 시간 비중 대 D24 경로 시간 비중(24칸 피어슨). D24 집계가 8/15를 평일로 두므로 같은 기준(v6식) 집계와 비교.
3. 2025-08 14–16시 하루 평균 상위 20 정류장(유형별, v7a, 정류장명 = D21 20250801판 NODE_ID 연결) + 유형 간 겹침
4. 유형 간 정류장 순위 상관(네 달 하루 전체 합, 14–16시 합)
5. 정류장 x 날짜 유형 비율 분포 p1/p50/p99 (s03_stopday_ratio)
출력: s05_test1_d24.csv, s05_test2_hour.csv, s05_test2_profile.csv, s05_test3_top20_202508.csv, s05_test3_overlap.csv,
      s05_test4_rankcorr.csv, s05_test5_ratio_dist.csv
사용: python3 -I s05_tests.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

rd = lambda f, **k: pd.read_csv(f, dtype={"node": str, "ars": str, "dong8": str, "ym": str, "on_id": str}, **k)
sm = pd.concat([rd(OUT / f"s03_stop_month_{m}.csv").assign(ym=m) for m in MS])
v6 = pd.concat([rd(V6 / f"s04_stop_day_{m}.csv").assign(ym=m) for m in MS])[["ym", "node", "est_eld", "board"]].rename(columns={"board": "board_v6"})
sm = sm.merge(v6, on=["ym", "node"], how="left")
d24 = rd(V5 / "s01_d24_stop_month.csv")
SER = {"v7a": "a_eld", "d": "d_eld", "v7b": "b_eld", "v6(참고)": "est_eld"}

# ---- 1
rows = []
for m in MS:
    t = sm[sm.ym == m].merge(d24[(d24.ym == m) & (d24.n_eld >= 30)][["on_id", "ratio", "n_eld"]], left_on="node", right_on="on_id")
    t = t[t.board > 0]
    for lab, c in SER.items():
        r = t[c] / t.board
        a = spearmanr(r, t.ratio).statistic
        ws = wsum = 0.0; ndg = 0
        for _, g in t.assign(r=r).groupby("dong8"):
            if len(g) < 3 or g.r.nunique() < 2 or g.ratio.nunique() < 2:
                continue
            ws += spearmanr(g.r, g.ratio).statistic * g.board.sum(); wsum += g.board.sum(); ndg += 1
        rows.append(dict(ym=m, 계열=lab, 시험정류장=len(t), a_정류장=a, b_동안_승차가중=ws / wsum, b_동수=ndg))
T1 = pd.DataFrame(rows)
avg = T1.groupby("계열", sort=False)[["a_정류장", "b_동안_승차가중"]].mean().reset_index().assign(ym="네 달 평균")
v5 = rd(V5 / "table_test1_d24.csv", skiprows=1, nrows=15)
v5 = v5[v5.ym == "네 달 평균"].rename(columns={"후보": "계열", "a_정류장순위상관": "a_정류장", "b_동안순위상관_승차가중": "b_동안_승차가중"})
v5["계열"] = "v5 " + v5.계열 + "(기존)"
T1 = pd.concat([T1, avg, v5[["ym", "계열", "a_정류장", "b_동안_승차가중"]]])
T1.to_csv(OUT / "s05_test1_d24.csv", index=False, encoding="utf-8-sig")

# ---- 2
dh = rd(V5 / "s01_d24_hour.csv"); dh["hour"] = dh.hh.astype(int)
hr = pd.concat([pd.read_csv(OUT / f"s03_hour_v6daytype_{m}.csv").assign(ym=m) for m in MS]).rename(columns={"daytype_v6": "daytype"})
crow, prof = [], []
for scope in MS + ["네 달 합"]:
    for dt in ["평일", "주말"]:
        H = hr[(hr.daytype == dt) & ((hr.ym == scope) | (scope == "네 달 합"))].groupby("hour").sum(numeric_only=True)
        Dd = dh[(dh.daytype == dt) & ((dh.ym == scope) | (scope == "네 달 합"))].groupby("hour")[["n", "n_eld"]].sum()
        p = pd.DataFrame({"D24_경로": Dd.n_eld / Dd.n_eld.sum(), "D24_전체": Dd.n / Dd.n.sum(), "B_총승차": H.board / H.board.sum()})
        for lab, c in [("v7a", "a_eld"), ("d", "d_eld"), ("v7b", "b_eld")]:
            p[lab] = H[c] / H[c].sum()
        p = p.reindex(range(24)).fillna(0)
        prof.append((100 * p).reset_index().assign(ym=scope, daytype=dt))
        for lab in ["v7a", "d", "v7b", "B_총승차"]:
            ref = "D24_전체" if lab == "B_총승차" else "D24_경로"
            crow.append(dict(ym=scope, daytype=dt, 계열=lab, 비교대상=ref, 상관_24칸=pearsonr(p[lab], p[ref]).statistic,
                             비중8시=100 * p.loc[8, lab], 비중8시_D24=100 * p.loc[8, ref],
                             비중14_16시=100 * p.loc[[14, 15, 16], lab].sum(), 비중14_16시_D24=100 * p.loc[[14, 15, 16], ref].sum()))
pd.concat(prof).to_csv(OUT / "s05_test2_profile.csv", index=False, encoding="utf-8-sig")
T2 = pd.DataFrame(crow)
T2.to_csv(OUT / "s05_test2_hour.csv", index=False, encoding="utf-8-sig")

# ---- 3
nm = pd.read_excel(ROOT / "data/raw/D21_bus_stop_location/서울시버스정류소위치정보(20250801).xlsx", dtype=str).set_index("NODE_ID").정류소명
s16 = rd(OUT / "s03_stop_1416_202508.csv")
days = s16.days.iloc[0]
C3 = {"총승차": "board", "일반": "a_gen", "어린이": "a_child", "청소년": "a_teen", "경로": "a_eld", "장애인": "a_dis", "경로(v7b)": "b_eld"}
tops, sets = [], {}
for lab, c in C3.items():
    t = s16.nlargest(20, c)
    sets[lab] = set(t.node)
    tops.append(pd.DataFrame({"유형": lab, "순위": range(1, 21), "node": t.node.to_numpy(), "ars": t.ars.to_numpy(),
                              "정류장명": t.node.map(nm).to_numpy(), "하루평균": (t[c] / days).to_numpy(),
                              "총승차_하루평균": (t.board / days).to_numpy(), "유형비율": (t[c] / t.board).to_numpy()}))
T3 = pd.concat(tops)
T3.to_csv(OUT / "s05_test3_top20_202508.csv", index=False, encoding="utf-8-sig")
ov = pd.DataFrame([[len(sets[a] & sets[b]) for b in C3] for a in C3], index=list(C3), columns=list(C3))
ov.to_csv(OUT / "s05_test3_overlap.csv", encoding="utf-8-sig")
nm_missing = int(T3.정류장명.isna().sum())

# ---- 4
C4 = {"경로": "a_eld", "어린이": "a_child", "청소년": "a_teen", "일반": "a_gen", "장애인": "a_dis", "총승차": "board", "경로(v7b)": "b_eld"}
r4 = []
s16all = pd.concat([rd(OUT / f"s03_stop_1416_{m}.csv") for m in MS]).groupby("node").sum(numeric_only=True)
for lab, D in [("하루 전체(네 달 합)", sm.groupby("node").sum(numeric_only=True)), ("14–16시(네 달 합)", s16all)]:
    D = D[D.board > 0]
    M = pd.DataFrame(index=list(C4), columns=list(C4), dtype=float)
    for a in C4:
        for b in C4:
            M.loc[a, b] = spearmanr(D[C4[a]], D[C4[b]]).statistic
    r4.append(M.reset_index(names="유형").assign(기준=lab, 정류장=len(D)))
T4 = pd.concat(r4)
T4.to_csv(OUT / "s05_test4_rankcorr.csv", index=False, encoding="utf-8-sig")

# ---- 5
T5 = pd.concat([pd.read_csv(OUT / f"s03_stopday_ratio_{m}.csv", dtype={"ym": str}) for m in MS])
T5.to_csv(OUT / "s05_test5_ratio_dist.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print(T1.round(4).to_string()); print(T2[T2.ym == "네 달 합"].round(3).to_string()); print(T3.round(2).to_string()); print(ov.to_string())
print("정류장명 결측", nm_missing); print(T4.round(4).to_string()); print(T5.round(4).to_string())
