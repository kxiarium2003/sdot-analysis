"""s05 - v7 정류장 정보와 s04 기준 목록(월별 표)의 차이.

비교 기준 두 가지:
 A. 지시서 표기: 2024-07·08 -> D21 20240903판, 2025-07·08 -> D21 20250801판, ARS로 연결.
 B. v7 parquet 의 dong8 을 실제로 만든 계보(outputs/bus65_v4_audit/s02_stop_geo.py -> bus65_v4/s02b_dong_share.py):
    네 달 모두 D21 20250801판을 NODE로 연결 + 좌표 보정 2건(09642 <- 20251117판, 05229 <- 20260902판),
    20250801판에 없는 NODE는 D23 정류장마스터 좌표. 여기서는 그 규칙을 다시 적용해 좌표를 재구성한다(원 중간 파일은 쓰지 않음).
행정동: v4b와 같은 방식. D9 집계구 경계 bnd_oa_11_2024_2Q(2024년 달)·bnd_oa_11_2025_2Q(2025년 달)를 ADM_CD(8자리)로 합치고
        EPSG:5179 에서 점-면 포함(within) 결합. s04 좌표로 새 dong8 을 만들어 v7 parquet dong8(그 ARS의 승차 최대 NODE의 값)과 비교.
        검증: B 재구성 좌표로 만든 dong8 이 parquet dong8 과 같은지.
좌표가 '달라짐' = 1m 초과 (소수 자리 차이 제외). 승차 비중 분모 = 그 달 v7 board 전체(비정상 ARS 포함).
입력: s04_ars_by_month.csv, s03_board_ars_month.parquet, s01_d21_long.parquet, D21 xlsx 3개(20250801·20251117·20260902), D23 json, D9 경계
출력: s05_v7_diff.csv (차이가 하나라도 있는 (ars, ym) 행), s05_v7_diff_summary.csv
사용: python3 -I s05_v7_diff.py
"""
import sys, json, glob
import geopandas as gpd
sys.path.insert(0, __import__("os").path.dirname(__file__))
from s00_common import *

M = pd.read_csv(OUT / "s04_ars_by_month.csv", dtype={"ars": str, "ym": str, "ver": str, "node": str, "best_ver_for_month": str})
Bm = pd.read_parquet(OUT / "s03_board_ars_month.parquet")
tot = Bm.groupby("ym").board.sum()
Bp = Bm[Bm.board > 0]
# v7 의 (ars, ym) 대표 NODE·dong8 = 승차 최대 NODE
rep = Bp.sort_values("board", ascending=False).drop_duplicates(["ars", "ym"])[["ars", "ym", "node", "dong8"]].rename(columns={"node": "v7_node", "dong8": "v7_dong8"})
ndong = Bp.groupby(["ars", "ym"]).dong8.nunique().rename("v7_n_dong8").reset_index()
M = M.merge(rep, on=["ars", "ym"], how="left").merge(ndong, on=["ars", "ym"], how="left")

# ---- A: 20240903 / 20250801 by ARS
L = load_long()
L = L[L.ars_ok]
A = {"2024": L[L.ver == "20240903"].set_index("ars"), "2025": L[L.ver == "20250801"].set_index("ars")}
for c in ["A_ver", "A_nm", "A_x", "A_y", "A_node"]:
    M[c] = None
for y, a in A.items():
    i = M.ym.str[:4] == y
    M.loc[i, "A_ver"] = "20240903" if y == "2024" else "20250801"
    M.loc[i, "A_nm"] = M.loc[i, "ars"].map(a.stop_nm)
    M.loc[i, "A_x"] = M.loc[i, "ars"].map(a.x)
    M.loc[i, "A_y"] = M.loc[i, "ars"].map(a.y)
    M.loc[i, "A_node"] = M.loc[i, "ars"].map(a.node)
M[["A_x", "A_y"]] = M[["A_x", "A_y"]].astype(float)
M["A_missing"] = M.A_x.isna()
M["A_shift_m"] = hav(M.A_x, M.A_y, M.x, M.y)
M["A_xy_diff"] = M.A_shift_m > 1
M["A_nm_diff"] = ~M.A_missing & (M.A_nm.fillna("") != M.stop_nm.fillna(""))

# ---- B: v7 실제 계보 (NODE 기준)
s25 = L[L.ver == "20250801"].set_index("node")[["ars", "stop_nm", "x", "y"]].copy()
for a, v in {"09642": "20251117", "05229": "20260902"}.items():
    o = L[(L.ver == v) & (L.ars == a)].iloc[0]
    s25.loc[s25.ars == a, ["x", "y"]] = [o.x, o.y]
s25["src"] = "D21_20250801"
s25.loc[s25.ars.isin(["09642", "05229"]), "src"] = "D21_20250801+보정"
rows = sum((json.load(open(f))["tbisMasterStation"]["row"] for f in sorted(glob.glob(str(D23 / "tbisMasterStation_*.json")))), [])
d23 = pd.DataFrame(rows)
d23 = pd.DataFrame({"node": d23.CRTR_ID.astype(str), "ars": d23.CRTR_NO.astype(str), "stop_nm": d23.CRTR_NM,
                    "x": pd.to_numeric(d23.LOT), "y": pd.to_numeric(d23.LAT), "src": "D23"})
d23 = d23[~d23.node.isin(s25.index)].drop_duplicates("node").set_index("node")
geoB = pd.concat([s25, d23])
M["B_src"] = M.v7_node.map(geoB.src)
M["B_x"] = M.v7_node.map(geoB.x)
M["B_y"] = M.v7_node.map(geoB.y)
M["B_nm"] = M.v7_node.map(geoB.stop_nm)
M["B_shift_m"] = hav(M.B_x, M.B_y, M.x, M.y)
M["B_xy_diff"] = M.B_shift_m > 1
M["B_nm_diff"] = M.B_nm.notna() & (M.B_nm.fillna("") != M.stop_nm.fillna(""))
M["node_diff_v7"] = M.node.notna() & (M.node != M.v7_node)

# ---- 행정동
BND = {"2024": D9 / "bnd_oa_11_2024_2Q", "2025": D9 / "bnd_oa_11_2025_2Q"}
dong = {}
for y, f in BND.items():
    oa = gpd.read_file(f).to_crs("EPSG:5179")
    dong[y] = oa.dissolve(by="ADM_CD").reset_index()[["ADM_CD", "geometry"]]


def to_dong(x, y, year):
    ok = pd.notna(x) & pd.notna(y)
    out = pd.Series(pd.NA, index=x.index, dtype="string")
    p = gpd.GeoDataFrame(index=x.index[ok], geometry=gpd.points_from_xy(x[ok], y[ok]), crs=4326).to_crs("EPSG:5179")
    j = gpd.sjoin(p, dong[year], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out.loc[j.index] = j.ADM_CD.astype("string")
    return out


for col, (xc, yc) in {"s04_dong8": ("x", "y"), "B_dong8": ("B_x", "B_y"), "A_dong8": ("A_x", "A_y")}.items():
    M[col] = pd.Series(pd.NA, index=M.index, dtype="string")
    for y in BND:
        i = M.ym.str[:4] == y
        M.loc[i, col] = to_dong(M.loc[i, xc], M.loc[i, yc], y)
M["dong_diff_v7"] = M.s04_dong8.fillna("NA") != M.v7_dong8.fillna("NA")
M["B_recon_eq_v7"] = M.B_dong8.fillna("NA") == M.v7_dong8.fillna("NA")
M["A_dong_diff"] = ~M.A_missing & (M.A_dong8.fillna("NA") != M.s04_dong8.fillna("NA"))

# ---- 요약
S = []
for ym in MS + ["4개월"]:
    g = M if ym == "4개월" else M[M.ym == ym]
    T = tot.sum() if ym == "4개월" else tot[ym]
    def add(name, mask, basis):
        S.append(dict(ym=ym, basis=basis, item=name, n_ars_month=int(mask.sum()), n_ars=g.loc[mask, "ars"].nunique(),
                      board=float(g.loc[mask, "board"].sum()), board_share_pct=round(100 * g.loc[mask, "board"].sum() / T, 4)))
    add("v7판본에 ARS 없음", g.A_missing, "A")
    add("좌표 1m 초과 다름", g.A_xy_diff, "A")
    add("좌표 50m 초과 다름", g.A_shift_m > 50, "A")
    add("이름 다름", g.A_nm_diff, "A")
    add("좌표 또는 이름 다름", g.A_xy_diff | g.A_nm_diff | g.A_missing, "A")
    add("행정동 다름(A 좌표 vs s04 좌표)", g.A_dong_diff, "A")
    add("B 좌표 출처 D23", g.B_src == "D23", "B")
    add("B 좌표 출처 보정 2건", g.B_src == "D21_20250801+보정", "B")
    add("좌표 1m 초과 다름", g.B_xy_diff, "B")
    add("좌표 50m 초과 다름", g.B_shift_m > 50, "B")
    add("이름 다름", g.B_nm_diff, "B")
    add("좌표 또는 이름 다름", g.B_xy_diff | g.B_nm_diff, "B")
    add("NODE 다름(s04 vs v7 대표 NODE)", g.node_diff_v7, "B")
    add("v7 한 ARS에 dong8 2개 이상", g.v7_n_dong8 > 1, "v7")
    add("재구성 B dong8 = v7 parquet dong8", g.B_recon_eq_v7, "검증")
    add("행정동 다름(s04 vs v7 parquet)", g.dong_diff_v7, "v7")
    add("행정동 다름 중 좌표 1m 초과 다름(B)", g.dong_diff_v7 & g.B_xy_diff, "v7")
    add("s04 좌표가 서울 집계구 밖(dong8 없음)", g.s04_dong8.isna() & g.x.notna(), "s04")
    add("s04 좌표 없음(D21 판본에 없음)", g.x.isna(), "s04")
S = pd.DataFrame(S)
S.to_csv(OUT / "s05_v7_diff_summary.csv", index=False, encoding="utf-8-sig")

keep = M.A_missing | M.A_xy_diff | M.A_nm_diff | M.B_xy_diff | M.B_nm_diff | M.node_diff_v7 | M.dong_diff_v7 | ~M.B_recon_eq_v7 | M.A_dong_diff
cols = ["ars", "ym", "board", "ver", "node", "stop_nm", "x", "y", "s04_dong8",
        "A_ver", "A_node", "A_nm", "A_x", "A_y", "A_missing", "A_shift_m", "A_xy_diff", "A_nm_diff", "A_dong8", "A_dong_diff",
        "v7_node", "B_src", "B_nm", "B_x", "B_y", "B_shift_m", "B_xy_diff", "B_nm_diff", "node_diff_v7", "B_dong8", "B_recon_eq_v7",
        "v7_dong8", "v7_n_dong8", "dong_diff_v7"]
D = M.loc[keep, cols].copy()
D["board_share_pct_month"] = 100 * D.board / D.ym.map(tot)
D.sort_values(["ym", "board"], ascending=[True, False]).to_csv(OUT / "s05_v7_diff.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(S.to_string(index=False))
print("차이 행", len(D))
print(D[D.dong_diff_v7].sort_values("board", ascending=False)[["ars", "ym", "board", "stop_nm", "ver", "s04_dong8", "v7_dong8", "B_src", "B_shift_m", "A_shift_m"]].head(25).to_string(index=False))
