"""s00_common - stops_final 공통 상수·함수.

CSV 산출물은 저장소 밖 임시 폴더(인자 <TMP>)에만 쓴다. stops_v1·stops_v2 는 읽기만 하고, 그 폴더 모듈은 import 하지 않는다.
실행: python3 -I -B sNN_*.py <TMP>
"""
from pathlib import Path
import sys, re, json, glob, unicodedata
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "outputs/stops_v1"
V2 = ROOT / "outputs/stops_v2"
RAW = ROOT / "data/raw"
D21 = RAW / "D21_bus_stop_location"
D23 = RAW / "D23_stop_master"
SGIS = V2 / "in_sgis2024"
MS = ["202407", "202408", "202507", "202508"]
STUDY_VER = {"202407": "20240903", "202408": "20240903", "202507": "20250801", "202508": "20250801"}
IMPUTED = {"20240820", "20240821", "20250701", "20250702"}
HOLI = {"20240815", "20250815"}
ARS0_NODES = ["102000321", "117000936", "121000967", "121000968", "121001340"]
FIX = {"09642": "20251117", "05229": "20260902"}
D23_LABEL = "D23 서울시 정류장마스터 Open API tbisMasterStation (수집 2026-11-04)"
REMOTE = "googledrive:sdot-analysis/interim/bus_stop"


def tmpdir() -> Path:
    if len(sys.argv) < 2:
        sys.exit("사용: python3 -I -B sNN_*.py <TMP>")
    t = Path(sys.argv[1]).resolve()
    if ROOT in t.parents or t == ROOT:
        sys.exit(f"임시 폴더가 저장소 안에 있음: {t}")
    t.mkdir(parents=True, exist_ok=True)
    return t


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def safe(s: str) -> str:
    """파일·폴더 이름: NFC, / \\ : * ? " < > | 와 앞뒤 공백을 _ 로."""
    s = nfc(str(s))
    s = re.sub(r'[/\\:*?"<>|]', "_", s)
    m = re.match(r"^(\s*)(.*?)(\s*)$", s, re.S)
    return "_" * len(m.group(1)) + m.group(2) + "_" * len(m.group(3))


def find_raw(name: str) -> Path:
    for p in D21.iterdir():
        if nfc(p.name) == nfc(name):
            return p
    raise FileNotFoundError(name)


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(lambda a: np.radians(np.asarray(a, dtype=float)), (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def load_d23() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(D23 / "tbisMasterStation_*.json"))):
        rows += json.load(open(f))["tbisMasterStation"]["row"]
    d = pd.DataFrame(rows).astype(str)
    return d


def dong_names() -> pd.DataFrame:
    import geopandas as gpd
    nm = pd.concat([gpd.read_file(f) for f in sorted(glob.glob(str(SGIS / "emd_*.geojson")))])
    nm = pd.DataFrame(nm.drop(columns="geometry"))
    p = nm.adm_nm.str.split(" ", n=2, expand=True)
    return pd.DataFrame({"dong8": nm.adm_cd.astype(str), "gu_nm": p[1], "dong_nm": p[2]}).drop_duplicates("dong8").set_index("dong8")


def month_days(ym):
    s = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    return [d.strftime("%Y%m%d") for d in pd.date_range(s, s + pd.offsets.MonthEnd(0))]


def write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
