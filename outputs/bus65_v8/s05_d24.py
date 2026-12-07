"""s05 - D24 서울시 정류장별 사용자유형별 환승 승객수 및 환승시간 정보 집계 (Drive data1/D24_stop_usertype_transfer, 4개월).

월 zip(Drive) -> 임시 폴더에 한 파일 복사(지시 A) -> 안의 일별 CSV(cp949)를 하루씩 읽어 바로 합산 -> zip 삭제.
  - 정류장 -> 정류장 환승(하차ID·승차ID 둘 다 9자리)만 가중치에 사용. 같은 (하차, 승차, 시간대) 행은 더한다.
  - 승차 정류장이 연구 정류장 목록(10,740)에 없으면 제외(수·비중 보고).
  - 분모 n = 환승_수_합 (5유형 합보다 큰 행 있음: 기타 포함 [추정])
  - 환승 종류(역->역, 역->정류장, 정류장->역, 정류장->정류장)별 유형 합도 기록.
출력(Drive interim/bus65_v8/): d24_day_YYYYMM.parquet (node, date, hour, n, c_gen, c_child, c_teen, c_eld, c_dis)  승차 정류장 기준
                               d24_dis_summary_YYYYMM.parquet (node, hour, n, c_dis, r_dis, 그 밖의 유형 건수·비율)
       tables/s05_d24_kind.csv, s05_d24_outside.csv
사용: python3 -I -B s05_d24.py YYYYMM[,YYYYMM]
"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

U = load_stops()
NODES = set(U.node)
BID, AID = "승차_정류장/역사_ID", "하차_정류장/역사_ID"
TC = {"환승_수_합": "n", "환승_수_합_일반": "c_gen", "환승_수_합_어린이": "c_child", "환승_수_합_청소년": "c_teen",
      "환승_수_합_경로": "c_eld", "환승_수_합_장애인": "c_dis"}
kinds, outs, hdr_alt = [], [], []
for ym in sys.argv[1].split(","):
    zp = D24Z / f"kscc_dx_trnsf_path_sum_{ym}.zip"
    assert zp.exists(), f"중단 조건: Drive 에 D24 {ym} 없음"
    parts = []
    with TempCopy(zp) as f:
        z = zipfile.ZipFile(f)
        names = sorted(i.filename for i in z.infolist())
        assert len(names) == len(month_days(ym)), (ym, len(names))
        for nm in names:
            with z.open(nm) as fh:
                # 2025-07-01·02 파일은 날짜 열 이름이 '기준일자'(나머지는 '기준_날짜') -> 같은 열로 본다
                keep = {"기준_날짜", "기준일자", AID, BID, "시간대"} | set(TC)
                d = pd.read_csv(fh, encoding="cp949", dtype={BID: str, AID: str, "기준_날짜": str, "기준일자": str, "시간대": str}, usecols=lambda c: c in keep)
            if "기준일자" in d.columns:
                hdr_alt.append(dict(ym=ym, file=nm, date_col="기준일자"))
                d = d.rename(columns={"기준일자": "기준_날짜"})
            d = d.rename(columns=TC)
            date = d["기준_날짜"].iloc[0]
            assert d["기준_날짜"].nunique() == 1 and nm.endswith(f"{date}.csv")
            la, lb = d[AID].str.len(), d[BID].str.len()
            kind = np.select([(la == 4) & (lb == 4), (la == 4) & (lb == 9), (la == 9) & (lb == 4), (la == 9) & (lb == 9)],
                             ["역->역", "역->정류장", "정류장->역", "정류장->정류장"], "기타")
            k = d.groupby(kind)[list(TC.values())].sum().reset_index(names="kind")
            k["date"] = date; k["n_over_5types_rows"] = 0
            kinds.append(k.assign(ym=ym))
            s = d[kind == "정류장->정류장"]
            inn = s[BID].isin(NODES)
            outs.append(dict(ym=ym, date=date, rows=len(s), n=s.n.sum(), n_board_outside=s.loc[~inn, "n"].sum(),
                             rows_board_outside=int((~inn).sum()), n_board_outside_2xx=s.loc[~inn & s[BID].str.startswith("2"), "n"].sum(),
                             n_alight_outside=s.loc[~s[AID].isin(NODES), "n"].sum(),
                             rows_n_gt_5types=int((s.n > s[["c_gen", "c_child", "c_teen", "c_eld", "c_dis"]].sum(1)).sum()),
                             dup_rows=int(s.duplicated([AID, BID, "시간대"]).sum())))
            g = s[inn].groupby([BID, "시간대"])[list(TC.values())].sum().reset_index()
            g.columns = ["node", "hour"] + list(TC.values())
            g["hour"] = g.hour.astype(np.int8)
            g["date"] = date
            parts.append(g)
        z.close()
    D = pd.concat(parts, ignore_index=True)[["node", "date", "hour"] + list(TC.values())]
    write_parquet_drive(D, f"d24_day_{ym}.parquet")
    S = D.groupby(["node", "hour"])[list(TC.values())].sum().reset_index()
    for c in ["c_gen", "c_child", "c_teen", "c_eld", "c_dis"]:
        S["r_" + c[2:]] = S[c] / S.n.where(S.n > 0)
    write_parquet_drive(S, f"d24_dis_summary_{ym}.parquet")
    print(ym, "days", D.date.nunique(), "stops", D.node.nunique(), "n", D.n.sum(), "dis", D.c_dis.sum(), flush=True)

K = pd.concat(kinds).groupby(["ym", "kind"])[list(TC.values())].sum().reset_index()
O = pd.DataFrame(outs)
for name, df in [("s05_d24_kind.csv", K), ("s05_d24_outside.csv", O)]:
    f = TAB / name
    if f.exists():
        old = pd.read_csv(f, dtype={"ym": str, "date": str})
        df = pd.concat([old[~old.ym.isin(df.ym)], df])
    save_tab(df, name)
if hdr_alt:
    save_tab(pd.DataFrame(hdr_alt), f"s05_d24_header_{'_'.join(sys.argv[1].split(','))}.csv")
print(K.to_string(index=False))
print(O.groupby("ym")[["rows", "n", "n_board_outside", "n_board_outside_2xx", "n_alight_outside", "rows_n_gt_5types", "dup_rows"]].sum().to_string())
