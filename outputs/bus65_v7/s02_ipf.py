"""s02 - (월, 평일/주말)마다 IPF로 시간대별 유형 비율 p_t(h).

초기값 X0[t,h] = π_t(h) (v6 s03_pi.csv, 월보 12쪽 유형별 시간대 표, 버스+지하철, 월 전체)
행 조건 Σ_h X[t,h] = s_t (v6 s02_R.csv R, 기타 제외 5유형 재정규화)
열 조건 Σ_t X[t,h] = η(h) (s01_eta.csv, version rep / d25)
행·열 조건 최대 절대 오차 < 1e-9 에서 종료.
p_t(h) = X[t,h] / η(h)  (시간대마다 Σ_t p_t = 1)
출력: s02_ipf_p.csv, s02_ipf_log.csv, s02_ipf_diff.csv, s02_ipf_keyhours.csv
사용: python3 -I s02_ipf.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

TOL, MAXIT = 1e-9, 100000
E = pd.read_csv(OUT / "s01_eta.csv", dtype={"ym": str})
S = s_t()
pi = pd.read_csv(V6 / "s03_pi.csv", dtype={"ym": str})

P, LOG = [], []
for ver in ["rep", "d25"]:
    for m in MS:
        for dt in ["평일", "주말"]:
            eta = E[(E.version == ver) & (E.ym == m) & (E.daytype == dt)].set_index("hour").eta.reindex(range(24)).to_numpy()
            s = S[(S.ym == m) & (S.daytype == dt)].set_index("type").s.reindex(TYPES).to_numpy()
            X = pi[pi.ym == m].pivot(index="type", columns="hour", values="pi").reindex(index=TYPES, columns=range(24)).to_numpy().copy()
            X0 = X.copy()
            for it in range(1, MAXIT + 1):
                X *= (s / X.sum(1))[:, None]
                X *= (eta / X.sum(0))[None, :]
                er = np.abs(X.sum(1) - s).max()
                ec = np.abs(X.sum(0) - eta).max()
                if max(er, ec) < TOL:
                    break
            p = X / eta[None, :]
            LOG.append(dict(version=ver, ym=m, daytype=dt, iterations=it, converged=max(er, ec) < TOL, row_err=er, col_err=ec,
                            p_colsum_err=np.abs(p.sum(0) - 1).max(), p_min=p.min(), p_max=p.max(), X0_min=X0.min()))
            for i, t in enumerate(TYPES):
                for hr in range(24):
                    P.append(dict(version=ver, month=m, daytype=dt, type=t, hour=hr, p=p[i, hr], X=X[i, hr], pi0=X0[i, hr]))
P = pd.DataFrame(P)
P[["version", "month", "daytype", "type", "hour", "p"]].to_csv(OUT / "s02_ipf_p.csv", index=False, encoding="utf-8-sig")
L = pd.DataFrame(LOG)
L.to_csv(OUT / "s02_ipf_log.csv", index=False, encoding="utf-8-sig")

# ---- 버전 간 차이
w = P.pivot_table(index=["month", "daytype", "type", "hour"], columns="version", values="p").reset_index()
w["diff"] = w.rep - w.d25
D = w.assign(ad=w["diff"].abs()).sort_values("ad", ascending=False).groupby(["month", "daytype", "type"]).head(1) \
    .sort_values(["month", "daytype", "type"])[["month", "daytype", "type", "hour", "rep", "d25", "diff"]]
D.to_csv(OUT / "s02_ipf_diff.csv", index=False, encoding="utf-8-sig")

# ---- 주요 시간대 유형 비율 (07–08 = 7·8시, 15–16 = 15·16시, 22–23 = 22·23시; 두 칸을 η 가중 평균)
Ew = E.rename(columns={"ym": "month"})[["version", "month", "daytype", "hour", "eta"]]
K = P.merge(Ew, on=["version", "month", "daytype", "hour"])
K["blk"] = K.hour.map({7: "07–08", 8: "07–08", 15: "15–16", 16: "15–16", 22: "22–23", 23: "22–23"})
K = K.dropna(subset=["blk"])
K = K.groupby(["version", "month", "daytype", "blk", "type"]).apply(lambda g: (g.p * g.eta).sum() / g.eta.sum(), include_groups=False).rename("p").reset_index()
K.pivot_table(index=["version", "month", "daytype", "blk"], columns="type", values="p")[TYPES].reset_index() \
    .to_csv(OUT / "s02_ipf_keyhours.csv", index=False, encoding="utf-8-sig")
print(L.round(12).to_string())
print("버전 간 |p_rep - p_d25| 최대:", w["diff"].abs().max())
print(w.groupby(["month", "daytype"])["diff"].apply(lambda x: x.abs().max()).to_string())
