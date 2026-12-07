"""s00_common - stops_v2 공통 상수·함수 (NODE 키).

stops_v1 은 읽기만 한다(그 폴더 모듈은 import 하지 않음: __pycache__ 생성 방지).
실행: python3 -I -B sNN_*.py
"""
from pathlib import Path
import json, glob, unicodedata
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
V1 = ROOT / "outputs/stops_v1"
RAW = ROOT / "data/raw"
D16 = RAW / "D16_bus_hourly"
D23 = RAW / "D23_stop_master"
D24Z = RAW / "D24_stop_usertype_transfer/kscc_dx_trnsf_path_sum_202508.zip"
D25Z = RAW / "D25_stop_mode_od/kscc_dx_ra_od_202508.zip"
D25S = RAW / "D25_stop_mode_od/sample_1day_kscc_dx_ra_od_20240701.zip"
D9 = RAW / "D9_zone_boundary"
V7 = ROOT / "data/interim/bus65_v7"
SGIS = OUT / "in_sgis2024"      # Drive data2/D9_zone_boundary/sgis_api_2025/2024 에서 받은 이름표
MS = ["202407", "202408", "202507", "202508"]
# v4b 가 D16으로 채운 날 (D25 실측 아님). outputs/bus65_v4/s03b_estimate.py MISSING
IMPUTED = {"20240820", "20240821", "20250701", "20250702"}
ARS0_NODES = ["102000321", "117000936", "121000967", "121000968", "121001340"]
FIX = {"09642": "20251117", "05229": "20260902"}  # v7 과 같은 좌표 보정 (ARS: 좌표를 가져올 판본)
INCOMPLETE = {"20240812"}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def month_days(ym):
    s = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    return [d.strftime("%Y%m%d") for d in pd.date_range(s, s + pd.offsets.MonthEnd(0))]


def month_range(ym: str):
    s = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    return s, s + pd.offsets.MonthEnd(0)


def gap_days(ver: str, ym: str) -> int:
    v = pd.Timestamp(ver)
    s, e = month_range(ym)
    return 0 if s <= v <= e else int(min(abs((v - s).days), abs((v - e).days)))


def mid_days(ver: str, ym: str) -> float:
    s, e = month_range(ym)
    return abs((pd.Timestamp(ver) - (s + (e - s) / 2)).total_seconds()) / 86400


def ver_rank(vers, ym):
    """그 달과 가까운 순서 (stops_v1 s04 와 같은 규칙: 달 구간 거리 → 달 중간 거리 → 나중 판본)."""
    return sorted(vers, key=lambda v: (gap_days(v, ym), mid_days(v, ym), -int(v)))


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(lambda a: np.radians(np.asarray(a, dtype=float)), (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def name_norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace(r"[\s\.\,·\(\)\[\]]", "", regex=True)


def load_d21(complete_only=True) -> pd.DataFrame:
    """stops_v1 s01 긴 표. 정상 ARS 판정과 0 채움은 v1 그대로."""
    d = pd.read_parquet(V1 / "s01_d21_long.parquet")
    for c in ["ver", "ars", "node", "stop_nm", "stype"]:
        d[c] = d[c].astype("string")
    if complete_only:
        d = d[d.complete]
    return d


def load_d23() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(D23 / "tbisMasterStation_*.json"))):
        rows += json.load(open(f))["tbisMasterStation"]["row"]
    d = pd.DataFrame(rows)
    d["CRTR_ID"] = d.CRTR_ID.astype(str)
    d["CRTR_NO"] = d.CRTR_NO.astype(str)
    return d


def d16_file(ym):
    return D16 / f"{ym[:4]}년_버스노선별_정류장별_시간대별_승하차_인원_정보({ym[4:]}월).csv"


def load_d16(ym) -> pd.DataFrame:
    """D16 한 달: 노선×정류장 행. ARS 숫자 1~4자리는 앞 0 채움(ars), 원값은 ars_raw. board/alight = 24시간 합."""
    f = next(p for p in D16.iterdir() if nfc(p.name) == nfc(d16_file(ym).name))
    d = pd.read_csv(f, encoding="cp949", dtype=str)
    on = [c for c in d.columns if c.endswith("승차총승객수")]
    off = [c for c in d.columns if c.endswith("하차총승객수")]
    out = pd.DataFrame({"ym": ym, "route": d["노선번호"], "node": d["표준버스정류장ID"].str.strip(),
                        "ars_raw": d["버스정류장ARS번호"].str.strip(), "d16_nm": d["역명"].str.strip(),
                        "board": d[on].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1),
                        "alight": d[off].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)})
    out["ars"] = out.ars_raw.where(~out.ars_raw.fillna("").str.fullmatch(r"\d{1,4}"), out.ars_raw.str.zfill(5))
    out["d16_nm_base"] = out.d16_nm.str.replace(r"\(\d+\)$", "", regex=True)  # 역명 끝 (00089) 같은 번호 제거
    return out


def d16_months():
    out = []
    for p in D16.iterdir():
        n = nfc(p.name)
        if n.endswith(".csv") and "년_버스노선별" in n:
            out.append(n[:4] + n.split("(")[1][:2])
    return sorted(out)


def first_present(have: set, ym: str, vers):
    for v in ver_rank(vers, ym):
        if v in have:
            return v
    return None


# ---- 행정동 (D9 집계구 경계 → ADM_CD 8자리, SGIS 2024 이름표)
BND = {"2024": D9 / "bnd_oa_11_2024_2Q", "2025": D9 / "bnd_oa_11_2025_2Q"}
_DONG = {}


def dong_layers():
    import geopandas as gpd
    if not _DONG:
        for y, f in BND.items():
            oa = gpd.read_file(f).to_crs("EPSG:5179")
            _DONG[y] = oa.dissolve(by="ADM_CD").reset_index()[["ADM_CD", "geometry"]]
    return _DONG


def dong_names() -> pd.DataFrame:
    import geopandas as gpd
    nm = pd.concat([gpd.read_file(f) for f in sorted(glob.glob(str(SGIS / "emd_*.geojson")))])
    nm = pd.DataFrame(nm.drop(columns="geometry"))
    p = nm.adm_nm.str.split(" ", n=2, expand=True)
    return pd.DataFrame({"dong8": nm.adm_cd.astype(str), "gu_nm": p[1], "dong_nm": p[2]}).drop_duplicates("dong8").set_index("dong8")


def to_dong(x: pd.Series, y: pd.Series, year: str) -> pd.Series:
    """WGS84 경위도 → 그 해 경계 dong8 (EPSG:5179 점-면 within, v4b와 같은 방식)."""
    import geopandas as gpd
    out = pd.Series(pd.NA, index=x.index, dtype="string")
    ok = x.notna() & y.notna()
    if not ok.any():
        return out
    p = gpd.GeoDataFrame(index=x.index[ok], geometry=gpd.points_from_xy(x[ok].astype(float), y[ok].astype(float)), crs=4326).to_crs("EPSG:5179")
    j = gpd.sjoin(p, dong_layers()[year], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out.loc[j.index] = j.ADM_CD.astype("string")
    return out
