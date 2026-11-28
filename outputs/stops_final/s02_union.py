"""s02 - 정류장 합집합 표: stops_union.csv (NODE 한 행) + 열 정의표 stops_union_columns.csv + 검산.

대상: s01 stops_union_long.csv 에 나오는 모든 NODE.
대표 속성(ars, stop_nm, stype, x, y): 20250801판 → 20240903판 → 추가분(2025-08에 가까운 판본 순, D23은 마지막). 보정 2건(09642←20251117판, 05229←20260902판) 반영.
D21 전 판본 정보: stops_v2 s02_node_by_version.parquet (완전판 18개).
달별 열 묶음: stops_v2 s06_node_by_month.csv (기준 NODE 10,740개). ARS '0' 가상정류장 5개는 D23 값 + stops_v2 s05 행정동으로 채움.
활동: stops_v2 s01_node_activity.csv (D25 실측 120일 기준 첫·마지막 활동일·활동 일수).
검산: in_study=True & exclude_reason 빈칸 NODE 수 = s06 기준 목록(10,740), 달별 ars·x·y·dong8·src = s06_node_by_month.
입력: <TMP>/stops_union_long.csv, stops_v2 산출물, D23
출력: <TMP>/stops_union.csv, <TMP>/stops_union_columns.csv
사용: python3 -I -B s02_union.py <TMP>
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

TMP = tmpdir()
L = pd.read_csv(TMP / "stops_union_long.csv", dtype=str, keep_default_na=False, na_values=[""])
NV = pd.read_parquet(V2 / "s02_node_by_version.parquet")
M = pd.read_csv(V2 / "s06_node_by_month.csv", dtype=str)
S6 = pd.read_csv(V2 / "s06_node_master.csv", dtype=str)
A = pd.read_csv(V2 / "s01_node_activity.csv", dtype=str)
SP = pd.read_csv(V2 / "s05_special_nodes.csv", dtype=str)
d23 = load_d23().drop_duplicates("CRTR_ID").set_index("CRTR_ID")
DN = dong_names()

nodes = sorted(L.node.unique())
U = pd.DataFrame({"node": nodes}).set_index("node")
U["in_20240903"] = U.index.isin(L.loc[L.ver == "20240903", "node"])
U["in_20250801"] = U.index.isin(L.loc[L.ver == "20250801", "node"])
ar = L.groupby("node").added_reason.apply(lambda s: ";".join(dict.fromkeys(s)))
U["added_reason"] = ar

# ---- 대표 속성
pri = {"20250801": 0, "20240903": 1}
L["_p"] = L.ver.map(pri).fillna(L.ver.map(lambda v: 9 if v == "D23" else 2 + abs((pd.Timestamp(v) - pd.Timestamp("20250816")).days) / 1e4))
rep = L.sort_values(["node", "_p"]).drop_duplicates("node").set_index("node")
U["ars"], U["stop_nm"], U["stype"] = rep.ars, rep.stop_nm, rep.stype
U["x"], U["y"] = rep.x.astype(float), rep.y.astype(float)
U["rep_src"] = rep.ver.map(lambda v: v if v == "D23" else f"D21_{v}")
U["coord_fix"] = ""
for ars, ver in FIX.items():
    o = NV[(NV.ver == ver) & (NV.ars == ars)].iloc[0]
    n = o.node
    orig = (U.at[n, "x"], U.at[n, "y"])
    U.loc[n, ["x", "y"]] = [o.x, o.y]
    U.at[n, "coord_fix"] = (f"ARS {ars} 좌표를 D21 {ver}판 값으로 보정 (대표값·달별 값 모두. 연구 기간 판본 값 {orig[0]:.6f}, {orig[1]:.6f}에서 "
                            f"{hav(orig[0], orig[1], o.x, o.y):.0f}m 이동)")

# ---- D21 전 판본
for c in ["ver", "node", "ars", "stop_nm", "stype"]:
    NV[c] = NV[c].astype(object).where(NV[c].notna(), None)
G = NV.sort_values("ver").groupby("node")
vi = {}
for node, g in G:
    xy = g[["x", "y"]].drop_duplicates().to_numpy()
    mx = max((hav(*xy[i], *xy[j]) for i in range(len(xy)) for j in range(i + 1, len(xy))), default=0.0)
    vi[node] = dict(n_versions=len(g), first_ver=g.ver.min(), last_ver=g.ver.max(), ars_variants=";".join(dict.fromkeys(g.ars.fillna(""))),
                    name_variants=" | ".join(dict.fromkeys(g.stop_nm.fillna(""))), stype_variants=";".join(dict.fromkeys(g.stype.fillna(""))),
                    max_shift_m=round(float(mx), 2))
V = pd.DataFrame.from_dict(vi, orient="index")
U = U.join(V)
U["n_versions"] = U.n_versions.fillna(0).astype(int)

# ---- 연구 기간
A["board_month"] = A.board_month.astype(float)
act = A.groupby("node").agg(months_pattern=("months_pattern", "first"), board_4m=("board_4m", "first"))
U["in_study"] = U.index.isin(act.index)
U["months_pattern"] = act.months_pattern.reindex(U.index)
U.loc[~U.in_study, "months_pattern"] = "0000"
U["board_4m"] = act.board_4m.astype(float).reindex(U.index).fillna(0)
Ai = A.set_index(["node", "ym"])
Mi = M.set_index(["node", "ym"])
sp = SP.set_index("node")
for ym in MS:
    blk = {k: pd.Series(index=U.index, dtype=object) for k in ["ars", "stop_nm", "x", "y", "src", "dong8", "gu_nm", "dong_nm", "first_active", "last_active", "active_days"]}
    m = M[M.ym == ym].set_index("node")
    for k, c in [("ars", "ars"), ("stop_nm", "stop_nm"), ("x", "x"), ("y", "y"), ("src", "src"), ("dong8", "dong8"), ("gu_nm", "gu_nm"), ("dong_nm", "dong_nm")]:
        blk[k].loc[m.index] = m[c]
    a = A[A.ym == ym].set_index("node")
    for node in ARS0_NODES:
        if node in a.index:
            q = d23.loc[node]
            dg = sp.at[node, f"dong8_{ym[:4]}"]
            for k, v in [("ars", q.CRTR_NO), ("stop_nm", q.CRTR_NM), ("x", q.LOT), ("y", q.LAT), ("src", "D23"), ("dong8", dg),
                         ("gu_nm", DN.gu_nm.get(dg)), ("dong_nm", DN.dong_nm.get(dg))]:
                blk[k].at[node] = v
    blk["first_active"].loc[a.index] = a.first_active
    blk["last_active"].loc[a.index] = a.last_active
    blk["active_days"].loc[a.index] = a.active_days.fillna("0").astype(float).astype(int).astype(str)
    for k, s in blk.items():
        U[f"{k}_{ym}"] = s
# ---- D23 전 필드
for k, c in [("d23_nm", "CRTR_NM"), ("d23_ars", "CRTR_NO"), ("d23_type", "CRTR_TYPE"), ("d23_x", "LOT"), ("d23_y", "LAT"), ("d23_arrival_info", "BUS_ARVL_INFO_GUIDEM_INSTL")]:
    U[k] = U.index.map(lambda n: d23[c].get(n))
U["d23_arrival_info"] = U.d23_arrival_info.str.strip()
# ---- 처리 표시
U["exclude_reason"] = np.where(U.index.isin(ARS0_NODES), "가상정류장, 추정 제외", "")
fl = S6.set_index("node").flag.fillna("")
U["flag"] = fl.reindex(U.index).fillna("")
for node in ARS0_NODES:
    U.at[node, "flag"] = "D21에없음_D23사용"
U.loc[~U.in_study, "flag"] = (U.loc[~U.in_study, "flag"] + ";연구기간승차없음").str.strip(";")

U = U.reset_index()
mcols = [f"{k}_{ym}" for ym in MS for k in ["ars", "stop_nm", "x", "y", "src", "dong8", "gu_nm", "dong_nm", "first_active", "last_active", "active_days"]]
cols = ["node", "ars", "stop_nm", "stype", "x", "y", "rep_src", "in_20240903", "in_20250801", "added_reason", "n_versions", "first_ver", "last_ver",
        "ars_variants", "name_variants", "stype_variants", "max_shift_m", "in_study", "months_pattern", "board_4m"] + mcols + \
       ["d23_nm", "d23_ars", "d23_type", "d23_x", "d23_y", "d23_arrival_info", "coord_fix", "exclude_reason", "flag"]
U = U[cols]
write_csv(U, TMP / "stops_union.csv")

# ---- 열 정의표
C = [("node", "정류장 NODE ID (9자리). 연결 키", "D21 NODE_ID = D23 CRTR_ID = D25 승차 정류장 ID", "문자열", "없음"),
     ("ars", "대표 ARS 번호(5자리)", "D21(대표 판본) 또는 D23", "문자열", "없음 (가상정류장은 '0')"),
     ("stop_nm", "대표 정류장 이름", "D21(대표 판본) 또는 D23", "", "없음"),
     ("stype", "대표 정류소 유형", "D21 정류소타입 / D23 CRTR_TYPE", "", "20250624판 한강 선착장처럼 원본이 빈칸이면 빈칸"),
     ("x", "대표 경도", "D21 X좌표 / D23 LOT (보정 반영)", "도(WGS84, EPSG:4326)", "없음"),
     ("y", "대표 위도", "D21 Y좌표 / D23 LAT (보정 반영)", "도(WGS84, EPSG:4326)", "없음"),
     ("rep_src", "대표 속성 출처: 20250801판 → 20240903판 → 추가분", "D21 / D23", "", "없음"),
     ("in_20240903", "D21 20240903판에 있는지", "D21", "True/False", "없음"),
     ("in_20250801", "D21 20250801판에 있는지", "D21", "True/False", "없음"),
     ("added_reason", "합집합에 들어온 이유: 연구기간판본 / 다른판본_추가(판본날짜) / D23_추가 (여러 개면 ;)", "stops_union_long.csv", "", "없음"),
     ("n_versions", "D21 완전판 18개 중 이 NODE가 있는 판본 수", "D21 전 판본", "개", "없음 (D21에 없으면 0)"),
     ("first_ver", "이 NODE가 처음 나온 D21 판본", "D21 전 판본", "YYYYMMDD", "D21에 없으면 빈칸"),
     ("last_ver", "이 NODE가 마지막으로 나온 D21 판본", "D21 전 판본", "YYYYMMDD", "D21에 없으면 빈칸"),
     ("ars_variants", "D21 전 판본의 서로 다른 ARS (판본 날짜순, ;)", "D21 전 판본", "", "D21에 없으면 빈칸"),
     ("name_variants", "D21 전 판본의 서로 다른 이름 (판본 날짜순, |)", "D21 전 판본", "", "D21에 없으면 빈칸"),
     ("stype_variants", "D21 전 판본의 서로 다른 정류소 유형 (;)", "D21 전 판본", "", "D21에 없으면 빈칸"),
     ("max_shift_m", "D21 전 판본 좌표 사이 최대 거리", "D21 전 판본", "m (하버사인)", "D21에 없으면 빈칸"),
     ("in_study", "연구 기간(2024-07·08, 2025-07·08) D25 승차 > 0인지", "D25 (v7 parquet board)", "True/False", "없음"),
     ("months_pattern", "4개월 승차 유무 (202407·202408·202507·202508 순, 1=있음)", "D25", "4자리 문자열", "없음 (승차 없으면 0000)"),
     ("board_4m", "4개월 승차 합 (보간일 포함)", "D25 (v7 parquet board; 보간 4일은 D16 기반)", "명", "없음 (승차 없으면 0)")]
for ym in MS:
    v = STUDY_VER[ym]
    C += [(f"ars_{ym}", f"{ym} ARS", f"D21 {v}판 (없으면 가장 가까운 판본, 없으면 D23)", "문자열", "그 달 승차 없으면 빈칸"),
          (f"stop_nm_{ym}", f"{ym} 정류장 이름", "같음", "", "그 달 승차 없으면 빈칸"),
          (f"x_{ym}", f"{ym} 경도 (S-DoT 매칭용 시기별 좌표, 보정 반영)", "같음", "도(WGS84)", "그 달 승차 없으면 빈칸"),
          (f"y_{ym}", f"{ym} 위도 (보정 반영)", "같음", "도(WGS84)", "그 달 승차 없으면 빈칸"),
          (f"src_{ym}", f"{ym} 속성 출처 (D21_YYYYMMDD 또는 D23)", "", "", "그 달 승차 없으면 빈칸"),
          (f"dong8_{ym}", f"{ym} 행정동 코드 8자리", f"D9 집계구 경계 bnd_oa_11_{ym[:4]}_2Q (ADM_CD) 점-면 결합", "문자열", "그 달 승차 없으면 빈칸"),
          (f"gu_nm_{ym}", f"{ym} 자치구 이름", "SGIS 2024 읍면동 이름표", "", "그 달 승차 없으면 빈칸"),
          (f"dong_nm_{ym}", f"{ym} 행정동 이름", "SGIS 2024 읍면동 이름표", "", "그 달 승차 없으면 빈칸"),
          (f"first_active_{ym}", f"{ym} 첫 활동일 (D25 실측일 중 승차 > 0 첫날, 보간일 제외)", "D25", "YYYYMMDD", "승차 없거나 보간일에만 승차면 빈칸"),
          (f"last_active_{ym}", f"{ym} 마지막 활동일 (보간일 제외)", "D25", "YYYYMMDD", "같음"),
          (f"active_days_{ym}", f"{ym} 승차 > 0인 실측일 수 (보간일 제외)", "D25", "일", "그 달 승차 없으면 빈칸")]
C += [("d23_nm", "D23 정류장 이름", "D23 서울시 정류장마스터 CRTR_NM", "", "D23에 없으면 빈칸"),
      ("d23_ars", "D23 ARS 번호", "D23 CRTR_NO", "문자열", "D23에 없으면 빈칸"),
      ("d23_type", "D23 정류장 유형", "D23 CRTR_TYPE", "", "D23에 없으면 빈칸"),
      ("d23_x", "D23 경도", "D23 LOT", "도(WGS84)", "D23에 없으면 빈칸"),
      ("d23_y", "D23 위도", "D23 LAT", "도(WGS84)", "D23에 없으면 빈칸"),
      ("d23_arrival_info", "버스도착정보안내기 설치 여부 (원값 끝 공백 제거)", "D23 BUS_ARVL_INFO_GUIDEM_INSTL", "설치/미설치", "D23에 없으면 빈칸"),
      ("coord_fix", "좌표 보정 내용", "stops_v2 규칙 (v7과 같음)", "", "보정 없으면 빈칸"),
      ("exclude_reason", "추정 제외 이유", "", "", "제외 아니면 빈칸"),
      ("flag", "표시 (;로 여러 개): stops_v2 s06 flag(연구기간이름변경, 연구기간좌표50m초과, 연구기간행정동변경, v7과행정동다름, 좌표보정, "
               "D21에없음_D23사용, 달중간신설폐지_강) + 연구기간승차없음", "stops_v2", "", "해당 없으면 빈칸")]
CD = pd.DataFrame(C, columns=["column", "meaning", "source", "unit", "blank_when"])
assert list(CD.column) == cols, set(cols) ^ set(CD.column)
write_csv(CD, TMP / "stops_union_columns.csv")

# ---- 검산
R = pd.read_csv(TMP / "stops_union.csv", dtype=str)
ok = R[(R.in_study == "True") & R.exclude_reason.isna()]
print("검산1 in_study & 제외 아님:", len(ok), "/ s06 기준 목록:", S6.node.nunique(), "/ 집합 같음:", set(ok.node) == set(S6.node))
bad = 0
for ym in MS:
    m = M[M.ym == ym].set_index("node")
    r = R.set_index("node").loc[m.index]
    for c in ["ars", "src", "dong8", "gu_nm", "dong_nm", "stop_nm"]:
        n = int((r[f"{c}_{ym}"].fillna("") != m[c].fillna("")).sum()); bad += n
        if n: print("  다름", ym, c, n)
    for c in ["x", "y"]:
        n = int((r[f"{c}_{ym}"].astype(float) != m[c].astype(float)).sum()); bad += n
        if n: print("  다름", ym, c, n)
    extra = R[R[f"src_{ym}"].notna() & ~R.node.isin(m.index)].node.tolist()
    print(f"검산2 {ym}: s06 행 {len(m)}, 합집합 달별 값 있는 행 {int(R[f'src_{ym}'].notna().sum())} (s06 밖: {extra})")
print("검산2 달별 ars·이름·x·y·src·dong8·이름 불일치 칸 합:", bad)
print("검산3 연구기간승차없음 NODE 의 달별 값 비어 있음:", R.loc[R.in_study == "False", [f"src_{m}" for m in MS]].isna().all().all())

# ---- 요약 수
print("전체 NODE", len(U), "| 20240903만", int((U.in_20240903 & ~U.in_20250801).sum()), "| 20250801만", int((~U.in_20240903 & U.in_20250801).sum()),
      "| 둘 다", int((U.in_20240903 & U.in_20250801).sum()), "| 둘 다 없음", int((~U.in_20240903 & ~U.in_20250801).sum()))
print("added_reason:", U.added_reason.value_counts().to_dict())
print("D23 추가(제외 표시 포함)", int(U.added_reason.str.contains("D23").sum()), "| 제외 표시", int((U.exclude_reason != "").sum()),
      "| 연구 기간 승차 없음", int((~U.in_study).sum()), "| 연구 기간 승차", int(U.in_study.sum()))
print("in_study 승차 없음 NODE 판본 분포: 20240903만", int((~U.in_study & U.in_20240903 & ~U.in_20250801).sum()),
      "20250801만", int((~U.in_study & ~U.in_20240903 & U.in_20250801).sum()), "둘 다", int((~U.in_study & U.in_20240903 & U.in_20250801).sum()))
print("열 수", len(cols))
