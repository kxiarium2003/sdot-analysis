"""s04 - D12 서울 생활이동 집계: 출발 행정동 o -> 도착 행정동 k, 요일 x 출발시 별 연령대 이동 건수.

규칙(11/17 경로 추정이 쓴 est_v3/s03_d12_cells.py 와 같음)
  출발시 = (도착시간 - round(평균 이동 시간(분)/60), 3시간에서 자름) mod 24
  마스킹 행(이동인구(합)_suppressed)은 3으로 셈(분자·분모 모두). 0~19세·65세 이상 행의 마스킹 비율은 따로 보고.
  성별·이동유형은 모두 합한다.
연령 열(나이 값 그대로): c00(0~9), c10(10~14), c15(15~19), c65(65 이상 = 65,70,75,80), tot(모든 나이)
출력(Drive interim/bus65_v8/d12/): dep_YYYYMM.parquet (wd, hour, o, k, c00, c10, c15, c65, tot)  o·k 둘 다 7자리
                                    oall_YYYYMM.parquet (wd, hour, o, ...) 도착지 전체(서울 밖 포함)
                                    city_YYYYMM.parquet (wd, hour, ...) 서울 출발 전체
       tables/s04_d12_ages.csv (나이 값별 행 수·마스킹 비율), s04_d12_meta.csv
사용: python3 -I -B s04_d12.py YYYYMM[,YYYYMM]
"""
import sys, shutil
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

DD = OUTD / "d12"
DD.mkdir(exist_ok=True)
WD = " ".join(f"WHEN '{k}' THEN {v}" for k, v in {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}.items())
ages_all, meta = [], []
for ym in sys.argv[1].split(","):
    con = duck("3GB")
    with TempCopy(D12P / f"{ym}.parquet") as f:
        ages = con.execute(f"""SELECT "나이" age, count(*) n_rows, sum(CASE WHEN "이동인구(합)_suppressed" THEN 1 ELSE 0 END) n_sup,
               sum(coalesce("이동인구(합)",0)) pop FROM read_parquet('{f}') GROUP BY 1 ORDER BY 1""").df()
        ages["ym"] = ym
        ages_all.append(ages)
        wds = con.execute(f"""SELECT "요일", count(*) FROM read_parquet('{f}') GROUP BY 1""").fetchall()
        arr = con.execute(f"""SELECT min(CAST("도착시간" AS INT)), max(CAST("도착시간" AS INT)) FROM read_parquet('{f}')""").fetchone()
        v = "CASE WHEN \"이동인구(합)_suppressed\" THEN 3 ELSE coalesce(\"이동인구(합)\",0) END"
        base = f"""SELECT CASE "요일" {WD} END wd,
                   (CAST("도착시간" AS INT) - LEAST(CAST(round(coalesce("평균 이동 시간(분)",0)/60.0) AS INT),3) + 24) % 24 AS hour,
                   "출발 행정동 코드" o, "도착 행정동 코드" k, CAST("나이" AS INT) age, {v} AS v
                   FROM read_parquet('{f}')"""
        AG = """sum(CASE WHEN age<10 THEN v ELSE 0 END) c00, sum(CASE WHEN age>=10 AND age<15 THEN v ELSE 0 END) c10,
                sum(CASE WHEN age>=15 AND age<20 THEN v ELSE 0 END) c15, sum(CASE WHEN age>=65 THEN v ELSE 0 END) c65, sum(v) tot"""
        tmp = SCR / "out_tmp"; tmp.mkdir(exist_ok=True)
        specs = {"dep": ("wd,hour,o,k", "length(o)=7 AND o LIKE '11%' AND length(k)=7 AND k LIKE '11%'"),
                 "oall": ("wd,hour,o", "length(o)=7 AND o LIKE '11%'"),
                 "city": ("wd,hour", "length(o)=7 AND o LIKE '11%'")}
        for name, (gb, wh) in specs.items():
            con.execute(f"COPY (SELECT {gb},{AG} FROM ({base}) WHERE {wh} GROUP BY {gb}) TO '{tmp}/{name}_{ym}.parquet' (FORMAT parquet, COMPRESSION zstd)")
        nrow = {n: con.execute(f"SELECT count(*) FROM read_parquet('{tmp}/{n}_{ym}.parquet')").fetchone()[0] for n in specs}
        ocodes = con.execute(f"""SELECT count(DISTINCT "출발 행정동 코드") FROM read_parquet('{f}') WHERE length("출발 행정동 코드")=7 AND "출발 행정동 코드" LIKE '11%'""").fetchone()[0]
        kinds = con.execute(f"""SELECT length("도착 행정동 코드") L, substr("도착 행정동 코드",1,2) p, sum({v}) FROM read_parquet('{f}')
                               WHERE length("출발 행정동 코드")=7 AND "출발 행정동 코드" LIKE '11%' GROUP BY 1,2 ORDER BY 3 DESC LIMIT 8""").fetchall()
    for n in specs:
        shutil.copyfile(tmp / f"{n}_{ym}.parquet", DD / f"{n}_{ym}.parquet")
        (tmp / f"{n}_{ym}.parquet").unlink()
    meta.append(dict(ym=ym, weekdays=str(sorted(wds)), arr_hour_min=arr[0], arr_hour_max=arr[1], seoul_o_codes=ocodes,
                     dest_kinds=str(kinds), **{f"rows_{k}": v for k, v in nrow.items()}))
    print(meta[-1], flush=True)
    con.close()
A = pd.concat(ages_all)
A["sup_share"] = A.n_sup / A.n_rows
for name, df in [("s04_d12_ages.csv", A), ("s04_d12_meta.csv", pd.DataFrame(meta))]:
    f = TAB / name
    if f.exists():
        old = pd.read_csv(f, dtype={"ym": str, "age": str})
        df = pd.concat([old[~old.ym.isin(df.ym)], df])
    save_tab(df, name)
print(A[A.ym == ym].to_string(index=False))
