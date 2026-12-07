"""s07 - 단계 4(2)(3). D24 가중치와 KT 가중치를 합쳐 weights_YYYYMM.parquet 작성.

D24 가중치 (정류장 -> 정류장 환승, 승차 정류장 기준, 그 달 모든 날 합산)
  w_t(s,m,h) = c_t(s,m,h) / n(s,m,h)                       [d24_src = hour]
  그 시간대 n = 0 -> 그 정류장 한 달 비율                     [stop_month]
  한 달 n = 0 -> 같은 행정동(그 달 dong8) 한 달 비율          [dong_month]
  그것도 0 -> 서울 전체 한 달 비율                             [city_month]
  보정(축소 추정) 없음.
  비교용(검증 5): 시간대 구분 없는 월 비율 w_t(s,m) (같은 대체 순서) -> w_*_d24m 열
KT 가중치: s06 kt_YYYYMM.parquet
출력: Drive interim/bus65_v8/weights_YYYYMM.parquet
  node, date, hour, w_child_kt, w_teen_kt, w_eld_kt, w_child_kt2, w_teen_kt2, w_child_d24, w_teen_d24, w_dis_d24,
  w_child_d24m, w_teen_d24m, w_dis_d24m, kt_src, kt_sh_pair, kt_sh_oall, kt_sh_city, d24_src
  tables/s07_d24_fallback.csv (대체값 칸·정류장 수·승차 비중)
사용: python3 -I -B s07_weights.py YYYYMM[,YYYYMM]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

U = load_stops()
fb = []
for ym in sys.argv[1].split(","):
    b = pd.read_parquet(OUTD / f"board_{ym}.parquet")
    k = pd.read_parquet(OUTD / f"kt_{ym}.parquet").drop(columns=["d25_board"])
    S = pd.read_parquet(OUTD / f"d24_dis_summary_{ym}.parquet")
    TT = ["c_child", "c_teen", "c_dis"]
    d8 = U.set_index("node")[f"dong8_{ym}"]
    # 정류장 x 시 격자
    grid = pd.DataFrame({"node": np.repeat(U.node.to_numpy(), 24), "hour": np.tile(np.arange(24, dtype=np.int8), len(U))})
    grid = grid.merge(S[["node", "hour", "n"] + TT], on=["node", "hour"], how="left").fillna({"n": 0, **{c: 0 for c in TT}})
    sm = grid.groupby("node")[["n"] + TT].sum()
    grid["dong8"] = grid.node.map(d8)
    dm = sm.assign(dong8=sm.index.map(d8)).groupby("dong8")[["n"] + TT].sum()
    cm = sm[["n"] + TT].sum()
    out = pd.DataFrame({"node": grid.node, "hour": grid.hour})
    src = np.select([grid.n > 0, grid.node.map(sm.n) > 0, grid.dong8.map(dm.n).fillna(0) > 0], ["hour", "stop_month", "dong_month"], "city_month")
    out["d24_src"] = src
    srcm = np.select([grid.node.map(sm.n) > 0, grid.dong8.map(dm.n).fillna(0) > 0], ["stop_month", "dong_month"], "city_month")
    for c in TT:
        t = c[2:]
        r_h = grid[c] / grid.n.where(grid.n > 0)
        r_s = grid.node.map(sm[c] / sm.n.where(sm.n > 0))
        r_d = grid.dong8.map(dm[c] / dm.n.where(dm.n > 0))
        r_c = cm[c] / cm.n
        out[f"w_{t}_d24"] = np.select([src == "hour", src == "stop_month", src == "dong_month"], [r_h, r_s, r_d], r_c)
        out[f"w_{t}_d24m"] = np.select([srcm == "stop_month", srcm == "dong_month"], [r_s, r_d], r_c)
    W = b[["node", "date", "hour", "board", "exists"]].merge(
        k.rename(columns={"w_child": "w_child_kt", "w_teen": "w_teen_kt", "w_eld": "w_eld_kt", "w_child2": "w_child_kt2", "w_teen2": "w_teen_kt2",
                          "sh_pair": "kt_sh_pair", "sh_oall": "kt_sh_oall", "sh_city": "kt_sh_city"}),
        on=["node", "date", "hour"], how="left").merge(out, on=["node", "hour"], how="left")
    # 대체값 보고
    bb = W.board.fillna(0)
    for s_ in ["hour", "stop_month", "dong_month", "city_month"]:
        m = W.d24_src == s_
        fb.append(dict(ym=ym, weight="D24", src=s_, cells=int((m & W.exists).sum()), stops=W.loc[m & W.exists, "node"].nunique(),
                       board_share=bb[m].sum() / bb.sum()))
    stop_any = W[W.exists].groupby("node").d24_src.agg(lambda s: (s != "hour").any())
    fb.append(dict(ym=ym, weight="D24", src="정류장 중 대체값 칸 1개 이상", cells=np.nan, stops=int(stop_any.sum()), board_share=np.nan))
    for s_ in ["cell", "imp_same_wd", "imp_node_hour", "imp_city", "none"]:
        m = W.kt_src == s_
        fb.append(dict(ym=ym, weight="KT", src=s_, cells=int((m & W.exists).sum()), stops=W.loc[m & W.exists, "node"].nunique(),
                       board_share=bb[m].sum() / bb.sum()))
    for c in ["kt_sh_pair", "kt_sh_oall", "kt_sh_city"]:
        fb.append(dict(ym=ym, weight="KT", src=c + " (승차 가중 평균)", cells=np.nan, stops=np.nan,
                       board_share=(W[c].fillna(0) * bb).sum() / bb[W[c].notna()].sum()))
    W = W.drop(columns=["board", "exists"])
    for c in [x for x in W.columns if x.startswith(("w_", "kt_sh"))]:
        W[c] = W[c].astype(np.float32)
    write_parquet_drive(W, f"weights_{ym}.parquet")
    print(ym, "weights", W.shape, flush=True)
    del W, b, k
F = pd.DataFrame(fb)
f = TAB / "s07_fallback.csv"
if f.exists():
    old = pd.read_csv(f, dtype={"ym": str})
    F = pd.concat([old[~old.ym.isin(F.ym)], F])
save_tab(F, "s07_fallback.csv")
print(F[F.ym.isin(sys.argv[1].split(","))].to_string(index=False))
