"""s00_common - v7 공통 상수·함수.

daytype 규칙(v7): 토·일과 8월 15일(2024-08-15 목, 2025-08-15 금)은 주말, 나머지 평일.
  v6는 8월 15일을 평일로 두었다. 7·8월에 다른 공휴일은 없다.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
V6 = ROOT / "outputs/bus65_v6"
V5 = ROOT / "outputs/bus65_v5"
REMOTE = "googledrive:sdot-analysis/interim"
MS = ["202407", "202408", "202507", "202508"]
TYPES = ["일반", "어린이", "청소년", "경로", "장애인"]
TCOL = {"일반": "gen", "어린이": "child", "청소년": "teen", "경로": "eld", "장애인": "dis"}
HOLI = {"20240815", "20250815"}
# 통계청(SGIS) 시군구 코드 = dong8 앞 5자리
GU = dict(zip([f"11{i:02d}0" for i in range(1, 26)],
              "종로구 중구 용산구 성동구 광진구 동대문구 중랑구 성북구 강북구 도봉구 노원구 은평구 서대문구 마포구 양천구 강서구 구로구 금천구 영등포구 동작구 관악구 서초구 강남구 송파구 강동구".split()))


def daytype(date_str: pd.Series) -> np.ndarray:
    d = pd.to_datetime(date_str.astype(str), format="%Y%m%d")
    return np.where((d.dt.dayofweek >= 5) | date_str.astype(str).isin(HOLI), "주말", "평일")


def v6_daytype(date_str: pd.Series) -> np.ndarray:
    d = pd.to_datetime(date_str.astype(str), format="%Y%m%d")
    return np.where(d.dt.dayofweek >= 5, "주말", "평일")


def s_t():
    """유형 비중 s_t: v6 s02_R.csv 의 R(평일·주말), 기타 제외 5유형 합 1로 재정규화."""
    R = pd.read_csv(V6 / "s02_R.csv", dtype={"ym": str})
    R = R[R.daytype.isin(["평일", "주말"]) & R.type.isin(TYPES)].copy()
    R["s"] = R.R / R.groupby(["ym", "daytype"]).R.transform("sum")
    return R[["ym", "daytype", "type", "R", "s"]]
