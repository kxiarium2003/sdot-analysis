"""s01 - 연구 기간 판본 합집합 긴 표: stops_union_long.csv

행 구성
 1. D21 서울시 버스정류소 위치정보 20240903판·20250801판의 모든 행 (원본 xlsx를 dtype=str로 다시 읽어 원래 열 그대로) → added_reason "연구기간판본"
 2. 추가분: stops_v2 s06 에서 (NODE, 월)에 그 달 연구 기간 판본(2024년 달 20240903, 2025년 달 20250801)이 아닌 출처를 쓴 경우의 (NODE, 출처) 행
    (대부분 두 판본 어디에도 없는 NODE. 20240903판에만 있고 2025년 달에 활동한 NODE는 s06 규칙대로 2025년 달에 더 가까운 판본 행이 추가됨: node_in_study_versions = True)
    - 다른 D21 판본 → 그 판본 원본 행. 2024 CSV(cp949)는 원래 열(STDR_DE, STTN_NO 등) 그대로 + 0 채운 ars → "다른판본_추가(YYYYMMDD)"
    - D21 어디에도 없음 → D23 서울시 정류장마스터 전 필드 (ver = "D23") → "D23_추가"
 3. ARS '0' 가상정류장 NODE 5개: D23 값, exclude_reason "가상정류장, 추정 제외" → "D23_추가"
공통 열: ver, file, added_reason, node, ars, stop_nm, x, y, stype (원래 열에서 옮긴 값, 2024 CSV 타입 코드는 이름으로), exclude_reason
출력: <TMP>/stops_union_long.csv
사용: python3 -I -B s01_union_long.py <TMP>
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

TMP = tmpdir()
TYPE_CODE = {"0": "일반차로", "1": "중앙차로", "2": "일반중앙차로", "3": "가로변전일", "4": "가로변시간", "5": "마을버스", "6": "가상정류장"}
XCOLS = ["NODE_ID", "ARS_ID", "정류소명", "X좌표", "Y좌표", "정류소타입"]
CCOLS = ["STDR_DE", "NODE_ID", "STTN_NO", "STTN_NM", "CRDNT_X", "CRDNT_Y", "STTN_TY"]
D23COLS = ["CRTR_ID", "CRTR_NM", "CRTR_TYPE", "CRTR_NO", "LAT", "LOT", "BUS_ARVL_INFO_GUIDEM_INSTL"]


def xlsx(ver):
    f = find_raw(f"서울시버스정류소위치정보({ver}).xlsx")
    d = pd.read_excel(f, dtype=str)
    assert list(d.columns) == XCOLS, d.columns
    d.insert(0, "file", nfc(f.name)); d.insert(0, "ver", ver)
    d["node"], d["ars"], d["stop_nm"] = d.NODE_ID.str.strip(), d.ARS_ID.str.strip(), d["정류소명"].str.strip()
    d["x"], d["y"], d["stype"] = d["X좌표"], d["Y좌표"], d["정류소타입"]
    return d


_csv = None


def csv2024(ver):
    global _csv
    if _csv is None:
        f = next(p for p in D21.iterdir() if p.suffix == ".csv" and nfc(p.name).startswith("2024년"))
        _csv = pd.read_csv(f, dtype=str, encoding="cp949")[CCOLS]
        _csv.insert(0, "file", nfc(f.name))
    d = _csv[_csv.STDR_DE == ver].copy()
    d.insert(0, "ver", ver)
    s = d.STTN_NO.str.strip()
    d["node"], d["ars"] = d.NODE_ID.str.strip(), s.where(~s.str.fullmatch(r"\d{1,4}"), s.str.zfill(5))
    d["stop_nm"], d["x"], d["y"], d["stype"] = d.STTN_NM.str.strip(), d.CRDNT_X, d.CRDNT_Y, d.STTN_TY.str.strip().map(TYPE_CODE)
    return d


base = pd.concat([xlsx("20240903"), xlsx("20250801")], ignore_index=True)
base["added_reason"] = "연구기간판본"

M = pd.read_csv(V2 / "s06_node_by_month.csv", dtype=str)
M["study_ver"] = M.ym.map(STUDY_VER)
add = M[M.ver.fillna("D23") != M.study_ver][["node", "src", "ver"]].drop_duplicates(["node", "src"])
in_two = set(base.node)
parts = [base]
cache = {}
for r in add.itertuples():
    if r.src == "D23":
        continue
    v = r.ver
    if v not in cache:
        cache[v] = csv2024(v) if v.startswith("2024") and v <= "20240401" else xlsx(v)
    row = cache[v][cache[v].node == r.node].copy()
    assert len(row) == 1, (r.node, v)
    row["added_reason"] = f"다른판본_추가({v})"
    parts.append(row)
d23 = load_d23()
d23_nodes = list(add.loc[add.src == "D23", "node"]) + ARS0_NODES
for node in d23_nodes:
    q = d23[d23.CRTR_ID == node][D23COLS].copy()
    assert len(q) == 1, node
    q.insert(0, "file", D23_LABEL); q.insert(0, "ver", "D23")
    q["node"], q["ars"], q["stop_nm"], q["x"], q["y"], q["stype"] = q.CRTR_ID, q.CRTR_NO, q.CRTR_NM, q.LOT, q.LAT, q.CRTR_TYPE
    q["added_reason"] = "D23_추가"
    parts.append(q)
L = pd.concat(parts, ignore_index=True)
L["exclude_reason"] = np.where(L.node.isin(ARS0_NODES), "가상정류장, 추정 제외", "")
L["node_in_study_versions"] = L.node.isin(in_two)
cols = ["ver", "file", "added_reason", "exclude_reason", "node", "ars", "stop_nm", "x", "y", "stype", "node_in_study_versions"] + XCOLS + CCOLS[:1] + CCOLS[2:] + D23COLS
L = L[cols]
write_csv(L, TMP / "stops_union_long.csv")

print("행", len(L), "고유 NODE", L.node.nunique())
print(L.groupby(["ver", "added_reason"]).size().to_string())
a = L[L.added_reason != "연구기간판본"]
print("추가분 NODE", a.node.nunique(), "그중 두 연구 기간 판본 중 하나에 있는 NODE", a.loc[a.node_in_study_versions, "node"].nunique())
print(a.loc[a.node_in_study_versions, ["node", "ars", "ver", "stop_nm"]].to_string(index=False))
