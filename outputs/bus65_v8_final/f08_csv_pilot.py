"""f08 - CSV 시범 1개 (22019 고속터미널만) + 수정한 열 정의표.

위치: Drive processed/bus_stop/{구코드5자리}_{자치구}/{dong8}_{행정동}/{ARS}_{정류장이름}.csv
  폴더의 행정동은 2025-08 값. 이름 규칙은 outputs/stops_final/s00_common.py 의 safe() 와 같음(NFC, / \\ : * ? " < > | 와 앞뒤 공백을 _ 로).
행: 124일 x 24시간 = 2,976행. 인코딩 utf-8-sig.
열(순서): ars, node, stop_nm, date, hour, daytype, is_holiday, exists, imputed, x, y, dong8, gu_nm, dong_nm, board,
          n_gen, n_child, n_teen, n_eld, n_dis, wait_min, sdot_ids, n_sdot, temp_sdot, hum_sdot, temp_kma_krig, hum_kma_krig
  - n_* = 버전 kt 값 (열 이름에 버전 표시 없음). topis_daily_avg 없음. wait_min 부터 7개 열은 빈칸(박현우 님 담당)
  - x, y, dong8, gu_nm, dong_nm 은 그 달 값 (stops_union.csv 달별 열). exists False 행은 board, n_* 빈칸
  - daytype 평일/주말 (8월 15일은 평일), is_holiday 8월 15일 1 나머지 0
열 정의표: Drive interim/bus65_v8_final/schema_columns_final.csv (interim/bus_stop/schema_columns.csv 를 읽어 고친 새 파일)
점검: 행 수, 날짜·시간 빠짐 없음, 행마다 n_* 합 = board, 월별 합 = est parquet
사용: python3 -I -B f08_csv_pilot.py
"""
import sys, re, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

ARS = "22019"


def safe(s: str) -> str:  # outputs/stops_final/s00_common.py safe() 그대로
    s = nfc(str(s))
    s = re.sub(r'[/\\:*?"<>|]', "_", s)
    m = re.match(r"^(\s*)(.*?)(\s*)$", s, re.S)
    return "_" * len(m.group(1)) + m.group(2) + "_" * len(m.group(3))


# ---- 열 정의표
S = pd.read_csv(INTERIM / "bus_stop" / "schema_columns.csv", dtype=str, keep_default_na=False)
S["change_1208"] = ""
S = S.set_index("column")
S.loc["daytype", ["method", "change_1208"]] = ["토·일 = 주말, 나머지 평일. 8월 15일(2024-08-15 목, 2025-08-15 금)은 평일 (is_holiday 로 구분)",
                                               "바뀜: 8월 15일 주말 -> 평일"]
S.loc["exists", ["method", "change_1208"]] = ["그 달 첫 활동일 ≤ date ≤ 그 달 마지막 활동일. 활동일 = D25 실측일(2024-08-20 포함) 중 승차 > 0인 날 + 보간일(2024-08-21, "
                                              "2025-07-01·02) 중 승차 > 0인 날. 그 달 승차가 없으면 전부 False. 활동일 사이 무승차일(일시 중단 포함)은 True",
                                              "바뀜: 2024-08-20 을 실측일로 보고 다시 계산"]
S.loc["imputed", ["method", "change_1208"]] = ["2024-08-21, 2025-07-01·02 = True (D25 파일 없음·이상일, 승차는 D16 으로 채움)",
                                               "바뀜: 2024-08-20 은 D25 원자료 사용 -> False"]
S.loc["board", ["type", "method", "change_1208"]] = ["실수(실측일은 정수 값)",
                                                     "D25 서울시 정류장/역사별 수단 출발지/도착지 정보 승차. 2024-08-21 = D16 서울시 버스 정류장별 시간대별 승하차 데이터 8월 합 - D25 실측 30일 합 "
                                                     "(음수 칸 0), 2025-07-01·02 = 11/24 랩미팅 추정의 D16 기반 값. exists=True 이고 승차가 없으면 0, exists=False 이면 NaN",
                                                     "바뀜: 2024-08-20 D25 원자료, 2024-08-21 D16 - D25 30일 하루치 전부"]
desc = {"n_gen": "일반 승차 추정 (일반 + 기타). 버전 kt", "n_child": "어린이 승차 추정. 버전 kt (KT 가중치 0~14세)",
        "n_teen": "청소년 승차 추정. 버전 kt (KT 가중치 15~19세)", "n_eld": "경로 승차 추정 (65세 이상 승차의 하한). 버전 kt (KT 가중치 65세 이상)",
        "n_dis": "장애인 승차 추정. 버전 kt (D24 가중치: 월 환승 100건 이상 정류장은 정류장 x 시간대 비율, 100건 미만은 행정동 한 달 비율)"}
for c, d in desc.items():
    S.loc[c, ["method", "status", "change_1208"]] = [d + ". 정류장 x 날짜 x 시간대 칸마다 5유형 합 = board", "시범 CSV 에서 채움", "바뀜: 버전 kt 값 (열 이름에 버전 표시 없음)"]
S = S.drop(index="topis_daily_avg").reset_index()
hol = pd.DataFrame([dict(column="is_holiday", type="정수 0/1", unit="", filled_by="자동", method="8월 15일(광복절) 1, 나머지 0",
                         status="시범 CSV 에서 채움", blank_rule="", change_1208="새 열")])
i = S.index[S.column == "daytype"][0] + 1
S = pd.concat([S.iloc[:i], hol, S.iloc[i:]], ignore_index=True)
for c in ["ars", "node", "stop_nm", "date", "hour", "daytype", "exists", "imputed", "x", "y", "dong8", "gu_nm", "dong_nm", "board"]:
    S.loc[S.column == c, "status"] = S.loc[S.column == c, "status"].str.replace("예시에서 채움", "시범 CSV 에서 채움").replace("빈칸", "시범 CSV 에서 채움")
S = pd.concat([S, pd.DataFrame([dict(column="(삭제) topis_daily_avg", type="", unit="", filled_by="", method="노선별OD 가 달별 3일뿐이라 열에서 뺌",
                                     status="", blank_rule="", change_1208="삭제")])], ignore_index=True)
save_tab(S, "../schema_columns_final.csv")
COLS = [c for c in S.column if not c.startswith("(삭제)")]
assert COLS == ["ars", "node", "stop_nm", "date", "hour", "daytype", "is_holiday", "exists", "imputed", "x", "y", "dong8", "gu_nm", "dong_nm", "board",
                "n_gen", "n_child", "n_teen", "n_eld", "n_dis", "wait_min", "sdot_ids", "n_sdot", "temp_sdot", "hum_sdot", "temp_kma_krig", "hum_kma_krig"], COLS
print(S.to_string())

# ---- 시범 CSV
U = load_stops()
u = U[U.ars == ARS].iloc[0]
parts, msum = [], []
for m in MS:
    E = pd.read_parquet(NEW / f"est_{m}.parquet", filters=[("node", "=", u.node)])
    assert len(E) == len(month_days(m)) * 24
    D = pd.DataFrame({"ars": u.ars, "node": u.node, "stop_nm": u.stop_nm,
                      "date": E.date.str[:4] + "-" + E.date.str[4:6] + "-" + E.date.str[6:], "hour": E.hour.astype(int),
                      "daytype": E.daytype.map({"weekday": "평일", "weekend": "주말"}), "is_holiday": E.is_holiday.astype(int),
                      "exists": E.exists, "imputed": E.imputed})
    for c in ["x", "y", "dong8", "gu_nm", "dong_nm"]:
        D[c] = u[f"{c}_{m}"]
    D["board"] = E.board.to_numpy()
    for t in ["gen", "child", "teen", "eld", "dis"]:
        D[f"n_{t}"] = E[f"n_{t}_kt"].to_numpy()
    parts.append(D)
    msum.append(dict(ym=m, **{f"est_{c}": E[c].sum() for c in ["board"] + [f"n_{t}_kt" for t in ["gen", "child", "teen", "eld", "dis"]]}))
X = pd.concat(parts, ignore_index=True).reindex(columns=COLS)
g5, gnm, d8, dnm = u.dong8_202508[:5], u.gu_nm_202508, u.dong8_202508, u.dong_nm_202508
rel = Path(safe(f"{g5}_{gnm}")) / safe(f"{d8}_{dnm}") / f"{safe(u.ars + '_' + u.stop_nm)}.csv"
tmp = SCR / "out_tmp" / rel.name
X.to_csv(tmp, index=False, encoding="utf-8-sig")
dst = PROC / rel
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(tmp, dst)
assert dst.stat().st_size == tmp.stat().st_size
tmp.unlink()

# ---- 점검 (Drive 에 쓴 파일을 다시 읽어서)
Y = pd.read_csv(dst, encoding="utf-8-sig", dtype={"ars": str, "node": str, "dong8": str})
alld = [f"{d[:4]}-{d[4:6]}-{d[6:]}" for m in MS for d in month_days(m)]
full = pd.MultiIndex.from_product([alld, range(24)])
ex = Y.exists.astype(bool)
nsum = Y[["n_gen", "n_child", "n_teen", "n_eld", "n_dis"]].sum(1)
chk = dict(path=str(rel), rows=len(Y), cols=list(Y.columns) == COLS, dates=Y.date.nunique(),
           missing_date_hour=len(full.difference(pd.MultiIndex.from_arrays([Y.date, Y.hour]))), dup_date_hour=int(Y.duplicated(["date", "hour"]).sum()),
           exists_true_rows=int(ex.sum()), row_sum_minus_board_absmax=float((nsum - Y.board)[ex].abs().max()),
           exists_false_board_or_n_nonnull=int(Y.loc[~ex, ["board", "n_gen", "n_child", "n_teen", "n_eld", "n_dis"]].notna().sum().sum()),
           exists_true_null=int(Y.loc[ex, ["board", "n_gen", "n_child", "n_teen", "n_eld", "n_dis"]].isna().sum().sum()),
           blank7_all_null=bool(Y[COLS[-7:]].isna().all().all()), holiday_rows=int(Y.is_holiday.sum()),
           holiday_daytype=";".join(Y[Y.is_holiday == 1].daytype.unique()), imputed_dates=";".join(sorted(Y[Y.imputed].date.unique())))
print(chk)
M = pd.DataFrame(msum)
Y["ym"] = Y.date.str[:4] + Y.date.str[5:7]
cs = Y.groupby("ym")[["board", "n_gen", "n_child", "n_teen", "n_eld", "n_dis"]].sum().reset_index()
M = M.merge(cs, on="ym")
for c in ["board", "gen", "child", "teen", "eld", "dis"]:
    a = "est_board" if c == "board" else f"est_n_{c}_kt"
    b = "board" if c == "board" else f"n_{c}"
    M[f"diff_{c}"] = M[a] - M[b]
print(M.to_string(index=False))
save_tab(pd.DataFrame([chk]), "f08_csv_check.csv")
save_tab(M, "f08_csv_month.csv")
assert chk["rows"] == 2976 and chk["missing_date_hour"] == 0 and chk["row_sum_minus_board_absmax"] < 1e-6
assert M.filter(like="diff_").abs().max().max() < 1e-6
