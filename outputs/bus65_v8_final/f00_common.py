"""f00_common - bus65_v8_final 공통 설정.

12/7 추정(bus65_v8)의 공통 모듈 outputs/bus65_v8/s00_common.py 를 수정하지 않고 import 한 뒤, 이 작업에서 바뀌는 값만 모듈 변수로 덮어쓴다.
  - 출력: Drive interim/bus65_v8_final/ (데이터·표), processed/bus_stop/ (CSV 시범 1개)
  - 12/7 추정 산출물(Drive interim/bus65_v8/)은 읽기만 한다 (OLD).
  - 보간일: 2024-08-20 을 실측일로 되돌림 -> {20240821, 20250701, 20250702}
  - 임시 복사 기록(scratch_copy_log.csv)과 표는 새 폴더 tables/ 에 쓴다 (s00_common 의 TAB 을 덮어씀).
"""
import sys
from pathlib import Path

V8 = Path(__file__).resolve().parents[1] / "bus65_v8"
sys.path.insert(0, str(V8))
import s00_common as C  # noqa: E402

OLD = C.INTERIM / "bus65_v8"          # 12/7 추정 (읽기만)
OLDTAB = OLD / "tables"
NEW = C.INTERIM / "bus65_v8_final"
NEWTAB = NEW / "tables"
for p in (NEW, NEWTAB):
    p.mkdir(parents=True, exist_ok=True)
C.OUTD = NEW
C.TAB = NEWTAB
C.IMPUTED = {"20240821", "20250701", "20250702"}

from s00_common import *  # noqa: E402,F401,F403  (덮어쓴 값으로 가져옴)

PROC = C.GD / "processed" / "bus_stop"
D15D = C.DATA1 / "D15_bus_daily"
D16D = C.DATA1 / "D16_bus_hourly"


def src(name: str) -> Path:
    """새 폴더에 있으면 새 파일, 없으면 12/7 추정 파일(바뀌지 않은 달·중간 산출물)."""
    p = NEW / name
    return p if p.exists() else OLD / name


def d25_files(ym):
    """D25 일별 CSV {date: Drive 경로}.
    12/7 실행 뒤 Drive data1/D25_stop_mode_od/ 의 월 zip 이 같은 이름의 월 폴더(일별 CSV)로 바뀌었다(폴더 수정 시각 12/7 23:42~23:48).
    파일 하나(하루)씩 임시 폴더에 복사해 읽는다."""
    d = D25Z / f"kscc_dx_ra_od_{ym}"
    assert d.is_dir(), f"D25 {ym} 폴더 없음: {d}"
    return {p.stem[-8:]: p for p in sorted(d.glob("kscc_dx_ra_od_*.csv"))}


def d16_path(ym):
    return D16D / f"{ym[:4]}년_버스노선별_정류장별_시간대별_승하차_인원_정보({ym[4:]}월).csv"
