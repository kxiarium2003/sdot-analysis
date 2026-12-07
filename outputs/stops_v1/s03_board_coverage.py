"""s03 - 연구 기간 승차 정류장(v7 parquet, board = D25 실측 승차)과 D21 판본 대조.

- 월별 board > 0 인 ARS (v7 est_YYYYMM.parquet 의 ars 문자열 그대로). ARS '0' 등 비정상 값은 따로 센다.
- 판본별 포함률: ARS 수 기준, 승차 가중 기준.
- 어느 완전판에도 없는 승차 ARS: 목록, 월 승차 합, 월 승차 비중(%). 참고로 NODE 가 D21 어느 판본에 있는지, D23 정류장마스터에 있는지 표시.
입력: data/interim/bus65_v7/est_*.parquet, s01_d21_long.parquet, data/raw/D23_stop_master/*.json
출력: s03_board_ars_coverage.csv, s03_unmatched_ars.csv, s03_board_ars_month.parquet (s04·s05 입력: ars·node·dong8·ym 별 승차 합)
사용: python3 -I s03_board_coverage.py
"""
import sys, json, glob
import duckdb
sys.path.insert(0, __import__("os").path.dirname(__file__))
from s00_common import *

# ---- v7 승차 (ars, node, dong8, ym) 합
q = " UNION ALL ".join(f"SELECT '{m}' AS ym, ars, node, dong8, SUM(board) AS board FROM read_parquet('{V7}/est_{m}.parquet') GROUP BY ars, node, dong8" for m in MS)
B = duckdb.sql(q).df()
B = B.astype({"ars": "string", "node": "string", "dong8": "string"})
B.to_parquet(OUT / "s03_board_ars_month.parquet", index=False)
tot = B.groupby("ym").board.sum()
B["ars_ok"] = ars_valid(B.ars)
bm = B[B.board > 0].groupby(["ym", "ars"], as_index=False).agg(board=("board", "sum"), ars_ok=("ars_ok", "first"),
                                                               nodes=("node", lambda s: ";".join(sorted(s.unique()))))

L = load_long()
L = L[L.ars_ok]
vers = sorted(L.ver.unique())
sets = {v: set(L.loc[L.ver == v, "ars"]) for v in vers}
nodes_any = set(L.node)
complete_any = set(L.loc[L.complete, "ars"])

rows = []
for ym, g in bm.groupby("ym"):
    ok = g[g.ars_ok]
    base = dict(ym=ym, board_ars=len(g), board_ars_invalid=int((~g.ars_ok).sum()), board_invalid=float(g.loc[~g.ars_ok, "board"].sum()),
                board_total=float(tot[ym]))
    for v in vers:
        m = ok.ars.isin(sets[v])
        rows.append(dict(base, ver=v, complete=v not in INCOMPLETE, gap_days=gap_days(v, ym), ars_in=int(m.sum()),
                         pct_ars=round(100 * m.mean(), 3), pct_board=round(100 * ok.loc[m, "board"].sum() / tot[ym], 3)))
    m = ok.ars.isin(complete_any)
    rows.append(dict(base, ver="완전판_합집합", complete=True, gap_days=None, ars_in=int(m.sum()),
                     pct_ars=round(100 * m.mean(), 3), pct_board=round(100 * ok.loc[m, "board"].sum() / tot[ym], 3)))
C = pd.DataFrame(rows)
C.to_csv(OUT / "s03_board_ars_coverage.csv", index=False, encoding="utf-8-sig")

# ---- 미매칭
rows = []
for f in sorted(glob.glob(str(D23 / "tbisMasterStation_*.json"))):
    rows += json.load(open(f))["tbisMasterStation"]["row"]
d23 = pd.DataFrame(rows)
d23_node = set(d23.CRTR_ID.astype(str)); d23_ars = set(d23.CRTR_NO.astype(str))
um = bm[~bm.ars.isin(complete_any)].copy()
um["board_share_pct"] = 100 * um.board / um.ym.map(tot)
um["ars_ok"] = um.ars_ok.astype(bool)
um["node_in_d21_any"] = um.nodes.map(lambda s: any(n in nodes_any for n in s.split(";")))
um["node_in_d23"] = um.nodes.map(lambda s: any(n in d23_node for n in s.split(";")))
um["ars_in_d23"] = um.ars.isin(d23_ars)
um["node_gu3"] = um.nodes.str[:3]
w = um.pivot_table(index="ars", columns="ym", values="board", aggfunc="sum")
U = (um.groupby("ars").agg(ars_ok=("ars_ok", "first"), nodes=("nodes", lambda s: ";".join(sorted(set(";".join(s).split(";"))))),
                           node_in_d21_any=("node_in_d21_any", "max"), node_in_d23=("node_in_d23", "max"), ars_in_d23=("ars_in_d23", "max"),
                           months=("ym", lambda s: ";".join(sorted(s)))).join(w.add_prefix("board_")))
for m in MS:
    U[f"share_pct_{m}"] = U.get(f"board_{m}", 0) / tot[m] * 100
U["board_4m"] = U[[f"board_{m}" for m in MS if f"board_{m}" in U]].sum(axis=1)
U["share_pct_4m"] = U.board_4m / tot.sum() * 100
U = U.sort_values("board_4m", ascending=False).reset_index()
U.to_csv(OUT / "s03_unmatched_ars.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print(C[C.ver.isin(["20240401", "20240903", "20250624", "20250801", "20250901", "20260902", "완전판_합집합"])].to_string(index=False))
print("미매칭 ARS", len(U), "(정상 ARS", int(U.ars_ok.sum()), ")")
print(um.groupby("ym").agg(n=("ars", "size"), board=("board", "sum"), share=("board_share_pct", "sum")))
print(U.head(15).to_string())
