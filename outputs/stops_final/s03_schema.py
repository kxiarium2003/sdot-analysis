"""s03 - 최종 정류장별 CSV 스키마 정의 + 예시 3곳.

schema_columns.csv: 최종 CSV 열 정의 (column, type, unit, filled_by, method, status)
schema_example/{자치구코드5자리}_{자치구}/{dong8}_{행정동}/{ARS}_{정류장이름}.csv : 124일 × 24시간 = 2,976행
  - 폴더의 행정동은 2025-08 값, 행 안 dong8 등은 그 달 값 (stops_union.csv 달별 열)
  - 채우는 열: 식별(ars, node, stop_nm), 시간(date, hour, daytype, exists, imputed), 위치(x, y, dong8, gu_nm, dong_nm)
  - 나머지(승차·대기·기온)는 빈칸
  - exists: 그 달 첫 활동일 ≤ 날짜 ≤ 그 달 마지막 활동일 이면 True. 그 달 승차가 없으면 전부 False.
    활동일 = D25 실측일 중 승차 > 0 인 날(stops_v2 s01 first/last_active) + 보간일(2024-08-20·21, 2025-07-01·02) 중 v7 승차 > 0 인 날.
    보간일을 넣지 않으면 2025-07-01·02가 모든 정류장에서 '첫 활동일 이전'이 되어 False가 되므로 넣는다.
  - 위치 열은 그 달 승차가 없으면 빈칸 (stops_union.csv 달별 열 규칙)
예시: 22019 고속터미널 / 19892 영등포역1번출구(2024-08-14 신설) / 03545 보광초등학교(2024·2025 행정동 다름)
입력: <TMP>/stops_union.csv, stops_v2/s01_node_day.parquet (보간일 승차)
출력: <TMP>/schema_columns.csv, <TMP>/schema_example/...
사용: python3 -I -B s03_schema.py <TMP>
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

TMP = tmpdir()
U = pd.read_csv(TMP / "stops_union.csv", dtype=str)

SC = [
    ("ars", "문자열(5자리, 앞 0 유지)", "", "자동", "stops_union.csv 대표 ars (NODE와 1:1)", "예시에서 채움"),
    ("node", "문자열(9자리)", "", "자동", "D25 승차 정류장 ID = D21 NODE_ID. 연결 키", "예시에서 채움"),
    ("stop_nm", "문자열", "", "자동", "stops_union.csv 대표 이름(20250801판 우선). 달별 이름은 stops_union.csv stop_nm_YYYYMM", "예시에서 채움"),
    ("date", "문자열 YYYY-MM-DD", "", "자동", "2024-07-01~2024-08-31, 2025-07-01~2025-08-31 (124일)", "예시에서 채움"),
    ("hour", "정수 0~23", "시", "자동", "D25 승객_수_HH시 (승차 시각 기준으로 봄 [추정])", "예시에서 채움"),
    ("daytype", "문자열 평일/주말", "", "자동", "토·일과 8월 15일(2024-08-15 목, 2025-08-15 금)은 주말, 나머지 평일", "예시에서 채움"),
    ("exists", "논리 True/False", "", "자동", "그 달 첫 활동일 ≤ date ≤ 그 달 마지막 활동일. 활동일 = D25 실측일 중 승차 > 0인 날 + 보간일 중 승차 > 0인 날. "
     "그 달 승차가 없으면 전부 False. 활동일 사이 무승차일(일시 중단 포함)은 True", "예시에서 채움"),
    ("imputed", "논리 True/False", "", "자동", "2024-08-20·21, 2025-07-01·02 = True (D25 결측·이상일, 승차는 D16으로 채움)", "예시에서 채움"),
    ("x", "실수", "도(WGS84 경도)", "자동", "그 달 x_YYYYMM (S-DoT 매칭용 시기별 좌표, 보정 반영)", "예시에서 채움 (그 달 승차 없으면 빈칸)"),
    ("y", "실수", "도(WGS84 위도)", "자동", "그 달 y_YYYYMM", "예시에서 채움 (그 달 승차 없으면 빈칸)"),
    ("dong8", "문자열(8자리)", "", "자동", "그 달 dong8_YYYYMM (2024년 달 bnd_oa_11_2024_2Q, 2025년 달 bnd_oa_11_2025_2Q)", "예시에서 채움 (그 달 승차 없으면 빈칸)"),
    ("gu_nm", "문자열", "", "자동", "그 달 gu_nm_YYYYMM (SGIS 2024 이름표)", "예시에서 채움 (그 달 승차 없으면 빈칸)"),
    ("dong_nm", "문자열", "", "자동", "그 달 dong_nm_YYYYMM", "예시에서 채움 (그 달 승차 없으면 빈칸)"),
    ("board", "정수", "명/시간", "민지", "D25 서울시 정류장/역사별 수단 출발지/도착지 정보 승차 (보간일은 D16 서울시 버스 정류장별 시간대별 승하차 데이터로 채움). "
     "exists=True 이고 승차가 없으면 0, exists=False 이면 NaN", "빈칸"),
    ("topis_daily_avg", "실수", "명/일", "민지", "TOPIS 기준 일평균 승차 (정의 확정 전)", "빈칸"),
    ("n_gen", "실수", "명/시간", "민지", "일반 승차 추정", "빈칸"),
    ("n_child", "실수", "명/시간", "민지", "어린이 승차 추정. KT 버전과 D24 서울시 정류장별 사용자유형별 환승 승객수 및 환승시간 정보 버전이 따로 나올 예정", "빈칸"),
    ("n_teen", "실수", "명/시간", "민지", "청소년 승차 추정. KT 버전과 D24 버전이 따로 나올 예정", "빈칸"),
    ("n_eld", "실수", "명/시간", "민지", "경로 승차 추정. 경로 카드 = 65세 이상으로 가정", "빈칸"),
    ("n_dis", "실수", "명/시간", "민지", "장애인 승차 추정", "빈칸"),
    ("wait_min", "실수", "분", "박현우", "정류장 대기 시간", "빈칸"),
    ("sdot_ids", "문자열(;로 여러 개)", "", "박현우", "x·y(그 달 값) 주변 S-DoT 센서 ID", "빈칸"),
    ("n_sdot", "정수", "개", "박현우", "매칭된 S-DoT 센서 수", "빈칸"),
    ("temp_sdot", "실수", "°C", "박현우", "S-DoT 기온", "빈칸"),
    ("hum_sdot", "실수", "%", "박현우", "S-DoT 습도", "빈칸"),
    ("temp_kma_krig", "실수", "°C", "박현우", "기상청 관측 크리깅 기온", "빈칸"),
    ("hum_kma_krig", "실수", "%", "박현우", "기상청 관측 크리깅 습도", "빈칸"),
]
SCD = pd.DataFrame(SC, columns=["column", "type", "unit", "filled_by", "method", "status"])
SCD["blank_rule"] = [("" if f == "자동" else "exists=False 인 행은 NaN" + (", exists=True 이고 승차 없으면 0" if c == "board" else ""))
                     for c, f in zip(SCD.column, SCD.filled_by)]
write_csv(SCD, TMP / "schema_columns.csv")
COLS = list(SCD.column)

days = [d for m in MS for d in month_days(m)]
ND = pd.read_parquet(V2 / "s01_node_day.parquet")
impact = ND[ND.imputed & (ND.board > 0)].groupby("node").date.apply(set).to_dict()  # 보간일 중 승차 > 0
EX = ["22019", "19892", "03545"]
out = []
for ars in EX:
    u = U[(U.ars == ars) & (U.in_study == "True") & U.exclude_reason.isna()]
    assert len(u) == 1, ars
    u = u.iloc[0]
    rows = []
    for d in days:
        ym = d[:6]
        span = [x for x in (u[f"first_active_{ym}"], u[f"last_active_{ym}"]) if pd.notna(x)] + [x for x in impact.get(u.node, set()) if x[:6] == ym]
        ex = bool(span) and min(span) <= d <= max(span)
        ts = pd.Timestamp(d)
        for h in range(24):
            rows.append(dict(ars=u.ars, node=u.node, stop_nm=u.stop_nm, date=ts.strftime("%Y-%m-%d"), hour=h,
                             daytype="주말" if ts.dayofweek >= 5 or d in HOLI else "평일", exists=ex, imputed=d in IMPUTED,
                             x=u[f"x_{ym}"], y=u[f"y_{ym}"], dong8=u[f"dong8_{ym}"], gu_nm=u[f"gu_nm_{ym}"], dong_nm=u[f"dong_nm_{ym}"]))
    df = pd.DataFrame(rows).reindex(columns=COLS)
    g5, gnm, d8, dnm = u.dong8_202508[:5], u.gu_nm_202508, u.dong8_202508, u.dong_nm_202508
    path = TMP / "schema_example" / safe(f"{g5}_{gnm}") / safe(f"{d8}_{dnm}") / f"{safe(u.ars + '_' + u.stop_nm)}.csv"
    write_csv(df, path)
    ck = df.groupby(df.date.str[:7]).agg(exists_days=("exists", lambda s: int(s.sum() / 24)), dong8=("dong8", lambda s: ";".join(sorted(set(s.dropna())))))
    out.append((ars, u.node, u.stop_nm, len(df), str(path.relative_to(TMP)), ck.to_dict("index")))
for o in out:
    print(o)
