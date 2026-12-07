"""s03a - 정류장 x 날짜 x 시간대 승차 격자 B(s,d,h), exists, imputed.

board: Drive interim/bus65_v7/est_YYYYMM.parquet 의 board (D25 합산, 보간 4일은 D16 기반) 재사용.
  D25 에서 다시 합산한 값과의 일치는 s06 에서 실측일 전체 칸으로 확인한다.
정류장: stops_union.csv 10,740곳. dong8·ars 는 그 달 값(dong8_YYYYMM). ars 는 대표 ars(NODE 와 1:1).
exists: 그 달 첫 활동일 ≤ date ≤ 그 달 마지막 활동일 (stops_final 규칙: 활동일 = D25 실측일 승차>0 + 보간일 중 승차>0).
  exists False 칸 board = NaN, exists True 이고 승차 없으면 0.
출력: Drive interim/bus65_v8/board_YYYYMM.parquet (node, ars, dong8, date, hour, exists, imputed, board)
      tables/s03a_board_check.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

U = load_stops()
chk = []
for ym in (sys.argv[1].split(",") if len(sys.argv) > 1 else MS):
    v = read_parquet_drive(V7P / f"est_{ym}.parquet", columns=["node", "date", "hour", "board", "imputed"])
    v["date"] = v.date.astype(str).str.replace("-", "")
    tot_v7 = v.board.sum()
    out_list = v[~v.node.isin(U.node)]
    days = month_days(ym)
    nodes = U.node.to_numpy()
    G = pd.DataFrame({"node": np.repeat(nodes, len(days) * 24),
                      "date": np.tile(np.repeat(days, 24), len(nodes)),
                      "hour": np.tile(np.arange(24, dtype=np.int8), len(nodes) * len(days))})
    v = v[v.node.isin(U.node)].groupby(["node", "date", "hour"], as_index=False).board.sum()
    v["hour"] = v.hour.astype(np.int8)
    G = G.merge(v, on=["node", "date", "hour"], how="left")
    G["board"] = G.board.fillna(0.0)
    # exists
    u = U.set_index("node")
    fa = pd.to_numeric(u[f"first_active_{ym}"].replace("", np.nan))
    la = pd.to_numeric(u[f"last_active_{ym}"].replace("", np.nan))
    ip = G[G.date.isin(IMPUTED) & (G.board > 0)].assign(di=lambda x: x.date.astype(int)).groupby("node").di.agg(["min", "max"])
    lo = pd.concat([fa, ip["min"]], axis=1).min(axis=1)
    hi = pd.concat([la, ip["max"]], axis=1).max(axis=1)
    di = G.date.astype(int)
    G["exists"] = (di >= G.node.map(lo).fillna(99999999)) & (di <= G.node.map(hi).fillna(0))
    G["imputed"] = G.date.isin(IMPUTED)
    lost = G.loc[~G.exists, "board"].sum()
    G.loc[~G.exists, "board"] = np.nan
    G["ars"] = G.node.map(u.ars)
    G["dong8"] = G.node.map(u[f"dong8_{ym}"])
    assert G.loc[G.exists, "dong8"].ne("").all()
    G = G[["node", "ars", "dong8", "date", "hour", "exists", "imputed", "board"]]
    write_parquet_drive(G, f"board_{ym}.parquet")
    chk.append(dict(ym=ym, rows=len(G), exists_rows=int(G.exists.sum()), stops_exists_any=int(G[G.exists].node.nunique()),
                    board_v7_all=tot_v7, board_v8=G.board.sum(), board_v7_excluded_nodes=out_list.board.sum(),
                    excluded_nodes=out_list.node.nunique(), board_lost_exists_false=lost))
    print(chk[-1], flush=True)
f = TAB / "s03a_board_check.csv"
old = pd.read_csv(f, dtype={"ym": str}) if f.exists() else pd.DataFrame()
new = pd.DataFrame(chk)
save_tab(pd.concat([old[~old.ym.isin(new.ym)] if len(old) else old, new]).sort_values("ym"), "s03a_board_check.csv")
