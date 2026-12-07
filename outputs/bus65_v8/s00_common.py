"""s00_common - bus65_v8 공통 상수·함수.

데이터 입출력은 모두 Google Drive(데스크톱 마운트 경로)에서 한다. 로컬 저장소에는 .py 와 .md 만 둔다.
  - Drive 루트 = Google Drive for desktop 의 '내 드라이브/sdot-analysis'
    (stops_final·bus65_v7 의 rclone 상수 googledrive:sdot-analysis/interim 과 같은 폴더)
  - 출력: interim/bus65_v8/
daytype 규칙(v8): 토·일 = weekend, 나머지 = weekday. 8월 15일(2024-08-15 목, 2025-08-15 금)은 weekday, is_holiday=True.
"""
from pathlib import Path
import os, sys, unicodedata
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parent
GD = Path.home() / "Library/CloudStorage/GoogleDrive-minjilucy@gmail.com" / "내 드라이브" / "sdot-analysis"
assert GD.exists(), f"Drive 마운트 없음: {GD}"
INTERIM = GD / "interim"
OUTD = INTERIM / "bus65_v8"          # 데이터 산출물·중간 산출물
TAB = OUTD / "tables"                # 보고서용 작은 표(csv)
DATA1 = GD / "data1"
D25Z = DATA1 / "D25_stop_mode_od"
D24Z = DATA1 / "D24_stop_usertype_transfer"
D12P = INTERIM / "seoul_living_migration" / "seoul_living_migration_admdong"
V7P = INTERIM / "bus65_v7"
V5P = INTERIM / "bus65_v5"
STOPS = INTERIM / "bus_stop" / "stops_union.csv"
REPORTS = ROOT / "data/reports"
SCR = Path(os.environ.get("V8_SCRATCH", "/private/tmp/claude-501/v8_scratch"))  # PDF 단어 좌표 등 작은 임시 파일만

MS = ["202407", "202408", "202507", "202508"]
HOLI = {"20240815", "20250815"}
IMPUTED = {"20240820", "20240821", "20250701", "20250702"}
TYPES6 = ["일반", "어린이", "청소년", "경로", "장애인", "기타"]
T4 = ["어린이", "청소년", "경로", "장애인"]
TCOL = {"일반": "gen", "어린이": "child", "청소년": "teen", "경로": "eld", "장애인": "dis"}
VERS = ["kt", "d24", "kt2"]
GU = dict(zip([f"11{i:02d}0" for i in range(1, 26)],
              "종로구 중구 용산구 성동구 광진구 동대문구 중랑구 성북구 강북구 도봉구 노원구 은평구 서대문구 마포구 양천구 강서구 구로구 금천구 영등포구 동작구 관악구 서초구 강남구 송파구 강동구".split()))

for p in (OUTD, TAB, SCR):
    p.mkdir(parents=True, exist_ok=True)


def nfc(s):
    return unicodedata.normalize("NFC", s)


def month_days(ym):
    s = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01")
    return [d.strftime("%Y%m%d") for d in pd.date_range(s, s + pd.offsets.MonthEnd(0))]


def daytype_of(d: str) -> str:
    return "weekend" if pd.Timestamp(d).dayofweek >= 5 else "weekday"   # 8/15 는 weekday


def wd_of(d: str) -> int:
    return int(pd.Timestamp(d).dayofweek)  # 0=월


def ndays(ym):
    dd = month_days(ym)
    return {"weekday": sum(daytype_of(d) == "weekday" for d in dd), "weekend": sum(daytype_of(d) == "weekend" for d in dd)}


def load_stops() -> pd.DataFrame:
    """연구 정류장 10,740곳 (in_study True, exclude_reason 빈칸)."""
    U = pd.read_csv(STOPS, dtype=str, keep_default_na=False)
    U = U[(U.in_study == "True") & (U.exclude_reason == "")].copy()
    assert len(U) == 10740 and U.node.is_unique and U.ars.is_unique, len(U)
    return U


def save_tab(df: pd.DataFrame, name: str):
    df.to_csv(TAB / name, index=False, encoding="utf-8-sig")


def read_tab(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TAB / name, **kw)


# D12(분동 이전 7자리) <-> SGIS dong8 대응 (v7 s06_kt.py 묶음 근거 그대로: outputs/eda_bus65/dong_crosswalk_8to7.csv)
# dong8 → D12 코드. 1:1 동은 dong8[:7] (끝자리 0). 아래 8개 dong8 만 별도.
D8_TO_D12 = {"11160751": "1116064", "11160761": "1116072", "11170730": "1117068", "11170740": "1117068",
             "11230511": "1123074", "11250750": "1125051", "11250760": "1125052", "11250770": "1125052"}


def dong8_to_d12(d8: str, d12codes: set):
    if not d8:
        return None
    if d8 in D8_TO_D12:
        return D8_TO_D12[d8]
    c = d8[:7]
    return c if (d8.endswith("0") and c in d12codes) else None


# ---- 임시 복사 (사용자 지시 A: Drive 마운트 직접 읽기 오류 시 V8_SCRATCH 에 한 파일씩 복사, 처리 후 즉시 삭제)
RAWTMP = SCR / "raw"


def _log_copy(event, src, dst, size):
    import datetime
    f = TAB / "scratch_copy_log.csv"
    new = not f.exists()
    with open(f, "a", encoding="utf-8") as fh:
        if new:
            fh.write("time,event,script,src,dst,bytes\n")
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S},{event},{Path(sys.argv[0]).name},{src},{dst},{size}\n")


class TempCopy:
    """with TempCopy(drive_path) as p: ... -> 끝나면 삭제. 한 번에 한 파일만(이전 잔여물이 있으면 중단)."""

    def __init__(self, src: Path):
        self.src = Path(src)

    def __enter__(self):
        import shutil
        RAWTMP.mkdir(parents=True, exist_ok=True)
        left = [p for p in RAWTMP.iterdir()]
        assert not left, f"임시 폴더에 이전 원자료가 남아 있음: {left}"
        self.dst = RAWTMP / self.src.name
        shutil.copyfile(self.src, self.dst)
        assert self.dst.stat().st_size == self.src.stat().st_size
        _log_copy("copy", self.src.relative_to(GD), self.dst, self.dst.stat().st_size)
        return self.dst

    def __exit__(self, *a):
        self.dst.unlink()
        assert not self.dst.exists()
        _log_copy("delete", self.src.relative_to(GD), self.dst, 0)
        return False


def duck(mem="3GB", threads=4):
    import duckdb
    t = SCR / "duck_tmp"
    t.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{mem}'; SET threads={threads}; SET temp_directory='{t}'; SET preserve_insertion_order=false;")
    return con


def write_parquet_drive(df: pd.DataFrame, name: str):
    """Drive 출력: 임시 폴더에 쓰고 Drive 마운트로 복사한 뒤 임시 파일 삭제(크기 대조)."""
    import shutil
    tmp = SCR / "out_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    f = tmp / name
    df.to_parquet(f, index=False, compression="zstd")
    shutil.copyfile(f, OUTD / name)
    assert (OUTD / name).stat().st_size == f.stat().st_size
    f.unlink()


def read_parquet_drive(path: Path, columns=None) -> pd.DataFrame:
    with TempCopy(path) as p:
        return pd.read_parquet(p, columns=columns)
