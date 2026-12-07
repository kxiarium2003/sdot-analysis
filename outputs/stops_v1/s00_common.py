"""s00_common - stops_v1 공통 상수·함수.

D21 서울시 버스정류소 위치정보 판본을 하나의 긴 표(ver, ars, node, stop_nm, x, y, stype)로 읽는다.
- xlsx 월별판: dtype=str 로 읽어 ARS 앞자리 0 유지.
- 2024년 CSV(cp949): STDR_DE 기준일 4개(20240101·0201·0301·0401)를 각각 한 판본으로 본다.
  STTN_NO 는 숫자 4자리(앞 0 탈락)가 섞여 있어, 숫자 1~4자리만 앞에 0을 채워 5자리로 만든다.
- 좌표: X=경도, Y=위도, WGS84(EPSG:4326)로 본다 (값 범위로 판단, metadata/D21_bus_stop_location.md).
"""
from pathlib import Path
import re
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
D21 = ROOT / "data/raw/D21_bus_stop_location"
D23 = ROOT / "data/raw/D23_stop_master"
D9 = ROOT / "data/raw/D9_zone_boundary"
V7 = ROOT / "data/interim/bus65_v7"
REMOTE_D21 = "googledrive:sdot-analysis/data1/D21_bus_stop_location"
MS = ["202407", "202408", "202507", "202508"]
LONG = OUT / "s01_d21_long.parquet"   # s01 이 만드는 판본 긴 표 (약 20만 행)
TYPE_CODE = {"0": "일반차로", "1": "중앙차로", "2": "일반중앙차로", "3": "가로변전일", "4": "가로변시간", "5": "마을버스", "6": "가상정류장"}
INCOMPLETE = {"20240812"}  # 100행 표본판 (전체판 아님)


def month_range(ym: str):
    s = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    return s, s + pd.offsets.MonthEnd(0)


def gap_days(ver: str, ym: str) -> int:
    """판본 날짜와 그 달(1일~말일) 사이 거리(일). 그 달 안이면 0."""
    v = pd.Timestamp(ver)
    s, e = month_range(ym)
    return 0 if s <= v <= e else int(min(abs((v - s).days), abs((v - e).days)))


def mid_days(ver: str, ym: str) -> float:
    s, e = month_range(ym)
    return abs((pd.Timestamp(ver) - (s + (e - s) / 2)).total_seconds()) / 86400


def norm_ars(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.where(~s.fillna("").str.fullmatch(r"\d{1,4}"), s.str.zfill(5))


def ars_valid(s: pd.Series) -> pd.Series:
    """정상 ARS = 5자리 숫자이고 00000 이 아님. 결측·'~'·'0' 등은 False."""
    s = s.fillna("")
    return s.str.fullmatch(r"\d{5}") & (s != "00000")


def name_norm(s: pd.Series) -> pd.Series:
    """공백·'.'·','·'·'·괄호를 지운 이름 (표기만 다른 경우를 가르기 위함)."""
    return s.fillna("").str.replace(r"[\s\.\,·\(\)\[\]]", "", regex=True)


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(lambda a: np.radians(np.asarray(a, dtype=float)), (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def read_xlsx(f: Path) -> pd.DataFrame:
    d = pd.read_excel(f, dtype=str)
    ver = re.search(r"\((\d{8})\)", f.name).group(1)
    return pd.DataFrame({"ver": ver, "file": f.name, "ars_raw": d["ARS_ID"], "node": d["NODE_ID"].str.strip(),
                         "stop_nm": d["정류소명"].str.strip(), "x": pd.to_numeric(d["X좌표"], errors="coerce"),
                         "y": pd.to_numeric(d["Y좌표"], errors="coerce"), "stype": d["정류소타입"]})


def read_csv2024(f: Path) -> pd.DataFrame:
    d = pd.read_csv(f, dtype=str, encoding="cp949")
    return pd.DataFrame({"ver": d["STDR_DE"].str.strip(), "file": f.name, "ars_raw": d["STTN_NO"], "node": d["NODE_ID"].str.strip(),
                         "stop_nm": d["STTN_NM"].str.strip(), "x": pd.to_numeric(d["CRDNT_X"], errors="coerce"),
                         "y": pd.to_numeric(d["CRDNT_Y"], errors="coerce"), "stype": d["STTN_TY"].str.strip().map(TYPE_CODE)})


def load_long() -> pd.DataFrame:
    d = pd.read_parquet(LONG)
    for c in ["ver", "ars", "node", "stop_nm"]:
        d[c] = d[c].astype("string")
    return d


def one_per_ars(d: pd.DataFrame, prefer: dict | None = None) -> pd.DataFrame:
    """판본 안에서 ARS 하나에 한 행. 중복 ARS(2024 CSV에만 있음)는 prefer[ars]==node 인 행, 없으면 NODE 가장 작은 행."""
    d = d.copy()
    d["_p"] = 1
    if prefer:
        d.loc[d.node == d.ars.map(prefer), "_p"] = 0
    return d.sort_values(["ver", "ars", "_p", "node"]).drop_duplicates(["ver", "ars"]).drop(columns="_p")
