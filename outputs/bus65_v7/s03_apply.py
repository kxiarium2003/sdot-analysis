"""s03 - 정류장 적용 (한 달). 평일/주말 구분, 8/15 주말.

본안 v7a: a_t(s,d,h) = B(s,d,h) x p_t^rep(m, w(d), h)
비교  d : d_t(s,d,h) = B(s,d,h) x p_t^d25(m, w(d), h)
부록 v7b(경로만 D12 기반 q_A):
  E_d   = Σ_{s,h} B x p_eld^rep            (p_eld^rep 기준 그날 경로 합 = Σ a_eld)
  b_eld = E_d x B·q_A / Σ_{그날 s,h} B·q_A  (q_A 결측은 0)
          b_eld > B 인 칸은 B로 자르고 넘친 양을 그날 안 자르지 않은 칸에 B·q_A 비례로 다시 나눈다(반복).
  b_t   = (B - b_eld) x p_t^rep / (1 - p_eld^rep)   (t = 일반·어린이·청소년·장애인)
입력: SCRATCH/v6/est_YYYYMM.parquet (ars, node, dong8, date, hour, board, q_A, imputed, est_*), s02_ipf_p.csv
출력: SCRATCH/out/est_YYYYMM.parquet (업로드·MD5 대조·로컬 삭제는 s03b_upload.py)
      s03_check_YM.csv, s03_daily_YM.csv, s03_hour_YM.csv, s03_stop_month_YM.csv, s03_stop_1416_YM.csv, s03_stopday_ratio_YM.csv
사용: python3 -I s03_apply.py <SCRATCH> <YYYYMM>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

SCR, YM = Path(sys.argv[1]), sys.argv[2]
V6C = ["est_eld", "est_child", "est_teen", "est_dis", "est_gen"]
b = pd.read_parquet(SCR / f"v6/est_{YM}.parquet")
b["hour"] = b.hour.astype(int)
b["date"] = b.date.astype(str)
b["daytype"] = daytype(b.date)
b["daytype_v6"] = v6_daytype(b.date)
chk = {"ym": YM, "rows": len(b), "board_sum": float(b.board.sum()), "q_A_missing_rows": int(b.q_A.isna().sum())}
chk["days_평일"] = b.loc[b.daytype == "평일", "date"].nunique()
chk["days_주말"] = b.loc[b.daytype == "주말", "date"].nunique()
for hd in HOLI:
    if hd[:6] == YM:
        chk[f"daytype_{hd}"] = ",".join(sorted(b.loc[b.date == hd, "daytype"].unique()))
        chk[f"daytype_v6_{hd}"] = ",".join(sorted(b.loc[b.date == hd, "daytype_v6"].unique()))

P = pd.read_csv(OUT / "s02_ipf_p.csv", dtype={"month": str})
P = P[P.month == YM]
B = b.board.to_numpy(float)
idx = pd.MultiIndex.from_arrays([b.daytype, b.hour])
pv = {}
for ver in ["rep", "d25"]:
    for t in TYPES:
        s = P[(P.version == ver) & (P.type == t)].set_index(["daytype", "hour"]).p
        pv[ver, t] = s.reindex(idx).to_numpy()
        assert not np.isnan(pv[ver, t]).any()
for t in TYPES:
    b[f"a_{TCOL[t]}"] = B * pv["rep", t]
    b[f"d_{TCOL[t]}"] = B * pv["d25", t]

# ---- v7b
w = B * b.q_A.fillna(0).to_numpy(float)
be = np.zeros(len(b))
cap_cells, cap_excess, iters = 0, 0.0, 0
dcode = b.date.to_numpy()
aeld = b.a_eld.to_numpy()
for d in np.unique(dcode):
    ix = np.flatnonzero(dcode == d)
    Ed = aeld[ix].sum()
    wi, Bi = w[ix], B[ix]
    x = Ed * wi / wi.sum()
    capped = np.zeros(len(ix), bool)
    k = 0
    while True:
        over = (x > Bi + 1e-12) & ~capped
        if not over.any():
            break
        k += 1
        ex = (x[over] - Bi[over]).sum()
        cap_excess += ex if k == 1 else 0.0
        x[over] = Bi[over]
        capped |= over
        free = ~capped & (wi > 0)
        x[free] += ex * wi[free] / wi[free].sum()
    cap_cells += int(capped.sum()); iters = max(iters, k)
    be[ix] = x
b["b_eld"] = be
pe = pv["rep", "경로"]
for t in TYPES:
    if t != "경로":
        b[f"b_{TCOL[t]}"] = (B - be) * pv["rep", t] / (1 - pe)
chk["v7b_capped_cells"] = cap_cells
chk["v7b_capped_first_round_excess"] = cap_excess
chk["v7b_max_cap_rounds"] = iters
chk["v7b_day_absdiff_max"] = float((b.groupby("date").b_eld.sum() - b.groupby("date").a_eld.sum()).abs().max())

# ---- 칸 점검
COLS = {v: [f"{v}_{TCOL[t]}" for t in TYPES] for v in ["a", "d", "b"]}
for v, cs in COLS.items():
    chk[f"{v}_cell_sum_absdiff_max"] = float((b[cs].sum(axis=1) - b.board).abs().max())
    chk[f"{v}_neg_cells"] = int((b[cs] < 0).sum().sum())
    chk[f"{v}_over_board_cells"] = int((b[cs].gt(b.board + 1e-9, axis=0)).sum().sum())

# ---- 저장·업로드
NEW = sum(COLS.values(), [])
keep = ["ars", "node", "dong8", "date", "hour", "daytype", "board", "q_A", "imputed"] + NEW
(SCR / "out").mkdir(exist_ok=True)
fo = SCR / f"out/est_{YM}.parquet"
b[keep].to_parquet(fo, index=False, compression="zstd")
chk["parquet_bytes"] = fo.stat().st_size
chk["parquet_columns"] = " ".join(keep)

# ---- 집계
V = ["board"] + NEW
day = b.groupby(["date", "daytype", "daytype_v6"])[V + V6C].sum().reset_index()
day.to_csv(OUT / f"s03_daily_{YM}.csv", index=False, encoding="utf-8-sig")
nd = day.groupby("daytype").date.nunique()
hr = b.groupby(["daytype", "hour"])[V].sum().reset_index()
hr["days"] = hr.daytype.map(nd)
hr.to_csv(OUT / f"s03_hour_{YM}.csv", index=False, encoding="utf-8-sig")
# D24 시간 집계(v5 s01_d24_hour.csv)는 8/15를 평일로 둔다 -> 같은 기준 집계도 저장
hr6 = b.groupby(["daytype_v6", "hour"])[V].sum().reset_index()
hr6.to_csv(OUT / f"s03_hour_v6daytype_{YM}.csv", index=False, encoding="utf-8-sig")
# 정류장 x 월 (동은 그 달 가장 많은 행의 값)
dg = b.groupby(["node", "dong8"]).size().reset_index(name="n").sort_values("n").drop_duplicates("node", keep="last").set_index("node").dong8
chk["stops"] = b.node.nunique()
chk["stops_multi_dong"] = int((b.groupby("node").dong8.nunique() > 1).sum())
chk["stops_no_dong"] = int(b.groupby("node").dong8.apply(lambda s: s.isna().all()).sum())
chk["board_no_dong"] = float(b.loc[b.dong8.isna(), "board"].sum())
sm = b.groupby(["node", "ars"])[V].sum().reset_index()
sm["dong8"] = sm.node.map(dg)
sm["days"] = len(day)
sm.to_csv(OUT / f"s03_stop_month_{YM}.csv", index=False, encoding="utf-8-sig")
b[b.hour.isin([14, 15, 16])].groupby(["node", "ars"])[V].sum().assign(days=len(day)).reset_index() \
    .to_csv(OUT / f"s03_stop_1416_{YM}.csv", index=False, encoding="utf-8-sig")
# 정류장 x 날짜 유형 비율 분포 (B > 0)
sd = b.groupby(["node", "date"])[V].sum()
sd = sd[sd.board > 0]
q = []
for c in NEW:
    r = sd[c] / sd.board
    o = r.sort_values(); cw = sd.board.reindex(o.index).cumsum() / sd.board.sum()
    q.append(dict(ym=YM, col=c, n_stopdays=len(r), p1=r.quantile(.01), p50=r.quantile(.5), p99=r.quantile(.99), mean=r.mean(),
                  w_p1=o[cw >= .01].iloc[0], w_p50=o[cw >= .5].iloc[0], w_p99=o[cw >= .99].iloc[0], pooled=sd[c].sum() / sd.board.sum()))
pd.DataFrame(q).to_csv(OUT / f"s03_stopday_ratio_{YM}.csv", index=False, encoding="utf-8-sig")
# 서울 유형 합 비중
S = s_t()
for v in ["a", "d", "b"]:
    for dt in ["평일", "주말"]:
        g = b[b.daytype == dt]
        for t in TYPES:
            st = S[(S.ym == YM) & (S.daytype == dt) & (S.type == t)].s.iloc[0]
            chk[f"share_{v}_{dt}_{TCOL[t]}"] = float(g[f"{v}_{TCOL[t]}"].sum() / g.board.sum())
            chk[f"share_{v}_{dt}_{TCOL[t]}_minus_s"] = chk[f"share_{v}_{dt}_{TCOL[t]}"] - st
pd.Series(chk).to_csv(OUT / f"s03_check_{YM}.csv", header=["value"], encoding="utf-8-sig")
print(pd.Series(chk).to_string())
