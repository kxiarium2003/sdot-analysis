"""s06 - KT 검증 (D12 서울 생활이동, 최종 검증 용도만).

D12: Drive interim/seoul_living_migration/seoul_living_migration_admdong/YYYYMM.parquet (v5 s05_living.py 와 같은 원천)
  서울 출발(출발 행정동 코드 7자리)만, 모든 도착지·모든 시간. 마스킹(이동인구(합)_suppressed)은 하한 0 / 상한 3.
  행정동 연결: D12 7자리 코드 = dong8(통계청 8자리) 앞 7자리 (아래에서 대응 확인).
연령 대응(지시): 경로 = 65세+, 일반 = 20–64, 어린이 = 0–9 + 10–14 x 3/5, 청소년 = 10–14 x 2/5 + 15–19 x 4/5
  (15–19 x 1/5 = 19세는 지시 대응에 없어 어느 유형에도 넣지 않는다. 장애인은 연령 대응 없음)
비교:
  (1) 서울 전체 비중: KT 4유형 비중(4유형 합 1) 대 버스 추정 4유형 비중(장애인 제외 재정규화) - 수준은 해석하지 않음
  (2) 행정동(426) 스피어만: 동별 KT 유형 비중 대 동별 버스 유형 비중(Σ_정류장 유형 ÷ Σ B), v7a·d·v7b
입력: s03_stop_month_YM.csv, D12 parquet(스크래치에 한 달씩 받아 집계 후 삭제)
출력: s06_kt_city.csv, s06_kt_dong_spearman.csv, s06_kt_dong.csv, s06_kt_code_check.csv, s06_kt_masking.csv
사용: python3 -I s06_kt.py <SCRATCH> [agg]   (agg: D12 집계 캐시만 만든다)
"""
import sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd, duckdb
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

SCR = Path(sys.argv[1])
K4 = ["일반", "어린이", "청소년", "경로"]
AGEW = {"00": {"어린이": 1.0}, "10": {"어린이": 0.6, "청소년": 0.4}, "15": {"청소년": 0.8, "미배정(19세)": 0.2}}
for a in ["20", "25", "30", "35", "40", "45", "50", "55", "60"]:
    AGEW[a] = {"일반": 1.0}
for a in ["65", "70", "75", "80"]:
    AGEW[a] = {"경로": 1.0}

agg = []
for ym in MS:
    cache = SCR / f"d12/agg_{ym}.parquet"
    if not cache.exists():
        f = SCR / f"d12/{ym}.parquet"
        if not f.exists():
            subprocess.run(["rclone", "copy", f"{REMOTE}/seoul_living_migration/seoul_living_migration_admdong/{ym}.parquet", str(SCR / "d12")], check=True)
        q = f"""SELECT "출발 행정동 코드" AS o, CAST("나이" AS VARCHAR) AS age, "요일" AS wd,
                 sum(coalesce("이동인구(합)", 0)) AS lo,
                 sum(CASE WHEN "이동인구(합)_suppressed" THEN 3 ELSE coalesce("이동인구(합)", 0) END) AS hi,
                 sum(CASE WHEN "이동인구(합)_suppressed" THEN 1 ELSE 0 END) AS n_star, count(*) AS n_rows
               FROM read_parquet('{f}') WHERE length("출발 행정동 코드") = 7 GROUP BY ALL"""
        duckdb.sql(q).df().to_parquet(cache, index=False)
        f.unlink()
    agg.append(pd.read_parquet(cache).assign(ym=ym))
A = pd.concat(agg)
if len(sys.argv) > 2 and sys.argv[2] == "agg":  # D12 집계 캐시만 만들고 끝
    sys.exit(0)
ages = sorted(A.age.unique(), key=lambda x: int(x))
assert set(ages) <= set(AGEW), f"알 수 없는 나이 값: {set(ages) - set(AGEW)}"
L = []
for a, wmap in AGEW.items():
    for t, wt in wmap.items():
        x = A[A.age == a].copy()
        x["type"] = t; x["lo"] *= wt; x["hi"] *= wt
        L.append(x)
L = pd.concat(L)
ms = A.groupby("age")[["n_star", "n_rows", "lo", "hi"]].sum()
ms["star_share"] = ms.n_star / ms.n_rows
ms.reindex(ages).to_csv(OUT / "s06_kt_masking.csv", encoding="utf-8-sig")

# ---- 코드 대응
sm = pd.concat([pd.read_csv(OUT / f"s03_stop_month_{m}.csv", dtype={"node": str, "ars": str, "dong8": str}).assign(ym=m) for m in MS])
nt = pd.read_csv(ROOT / "outputs/bus65_v4/s02b_d24_dong_2024.csv", dtype={"dong8": str})
codes8 = set(nt.dong8)
k7 = set(A.o.astype(str))
cc = dict(sgis_dong8=len(codes8), dong8_last_digit_0=int(sum(c.endswith("0") for c in codes8)), d12_codes7=len(k7),
          d12_in_dong8_prefix=len(k7 & {c[:7] for c in codes8}), dong8_prefix_in_d12=len({c[:7] for c in codes8} & k7),
          bus_dong8=sm.dong8.dropna().nunique(), bus_dong8_not_in_sgis=len(set(sm.dong8.dropna()) - codes8))
pd.Series(cc).to_csv(OUT / "s06_kt_code_check.csv", header=["value"], encoding="utf-8-sig")
print(cc)
# 비교 단위: D12 는 분동 이전 경계(서울 424개). SGIS 2024·2025(426개) 중 8개 동이 D12 코드와 맞지 않아 이름·코드로 묶는다 [추정].
#   근거: outputs/eda_bus65/dong_crosswalk_8to7.csv(행안부 8자리 <-> 통계청 7자리)에서 1116064=가양1동(11500603), 1116072=방화3동(11500641),
#         1117068=오류2동(11530780), 1123074=개포3동(11680740), 1125051=강일동(11740515), 1125052=상일동(11740520)
GRP = {"G_가양1동": (["1116064"], ["11160751"]), "G_방화3동": (["1116072"], ["11160761"]),
       "G_오류2동+항동": (["1117068"], ["11170730", "11170740"]), "G_개포3동": (["1123074"], ["11230511"]),
       "G_강일+상일1·2동": (["1125051", "1125052"], ["11250750", "11250760", "11250770"])}
u7 = {c7: g for g, (c7s, _) in GRP.items() for c7 in c7s}
u8 = {c8: g for g, (_, c8s) in GRP.items() for c8 in c8s}
L["unit"] = [u7.get(o, o + "0") for o in L.o.astype(str)]
sm["unit"] = [u8.get(c, c) for c in sm.dong8]
exact = set(L.unit) & codes8  # 묶지 않고 1:1 로 맞는 동
cc.update(units_matched_1to1=len(exact), units_grouped=len(GRP), sgis_in_groups=len(u8), d12_in_groups=len(u7),
          bus_units=sm.unit.nunique(), d12_seoul_units=L.loc[L.o.astype(str).str.startswith("11"), "unit"].nunique())
pd.Series(cc).to_csv(OUT / "s06_kt_code_check.csv", header=["value"], encoding="utf-8-sig")
print(cc)

# ---- (1) 서울 전체
city = []
KT = L[L.type.isin(K4)]
for scope in MS + ["네 달 합"]:
    k = KT[(KT.ym == scope) | (scope == "네 달 합")]
    for bnd in ["lo", "hi"]:
        s = k.groupby("type")[bnd].sum().reindex(K4)
        for t in K4:
            city.append(dict(scope=scope, 계열=f"KT 연령({ 'lo 마스킹0' if bnd == 'lo' else 'hi 마스킹3'})", type=t, share=s[t] / s.sum()))
    b = sm[(sm.ym == scope) | (scope == "네 달 합")]
    for v in ["a", "d", "b"]:
        s = pd.Series({t: b[f"{v}_{TCOL[t]}"].sum() for t in TYPES})
        for t in K4:
            city.append(dict(scope=scope, 계열=f"버스 {v} (장애인 제외 4유형)", type=t, share=s[t] / s[K4].sum()))
        for t in TYPES:
            city.append(dict(scope=scope, 계열=f"버스 {v} (5유형)", type=t, share=s[t] / s.sum()))
CI = pd.DataFrame(city).pivot_table(index=["scope", "계열"], columns="type", values="share", sort=False).reindex(columns=TYPES).reset_index()
CI.to_csv(OUT / "s06_kt_city.csv", index=False, encoding="utf-8-sig")

# ---- (2) 행정동 스피어만
sp = []
for scope in MS + ["네 달 합"]:
  for bnd in ["lo", "hi"]:
    k = KT[(KT.ym == scope) | (scope == "네 달 합")].pivot_table(index="unit", columns="type", values=bnd, aggfunc="sum").reindex(columns=K4).fillna(0)
    kt = k.div(k.sum(1), axis=0)
    b = sm[(sm.ym == scope) | (scope == "네 달 합")].groupby("unit").sum(numeric_only=True)
    b = b[b.board > 0]
    j0 = kt.add_prefix("kt_").join(b, how="inner")
    for sel, j in [("비교단위 전체(묶음 포함)", j0), ("1:1 일치 동만", j0[j0.index.isin(exact)])]:
      for v in ["a", "d", "b"]:
        for t in K4:
            bs = j[f"{v}_{TCOL[t]}"] / j.board
            sp.append(dict(scope=scope, kt_masking=bnd, 단위=sel, version=v, type=t, 단위수=len(j), spearman=spearmanr(bs, j[f"kt_{t}"]).statistic))
    j = j0
    if scope == "네 달 합" and bnd == "lo":
        out = j[[f"kt_{t}" for t in K4] + ["board"]].copy()
        for v in ["a", "d", "b"]:
            for t in TYPES:
                out[f"{v}_{TCOL[t]}_share"] = j[f"{v}_{TCOL[t]}"] / j.board
        out["gu"] = out.index.str[:5].map(GU)
        out.reset_index().merge(nt[["dong8", "dong_nm"]], left_on="unit", right_on="dong8", how="left").to_csv(OUT / "s06_kt_dong.csv", index=False, encoding="utf-8-sig")
SP = pd.DataFrame(sp)
SP.to_csv(OUT / "s06_kt_dong_spearman.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(ms.reindex(ages).round(4).to_string()); print(CI.round(4).to_string())
print(SP.pivot_table(index=["단위", "kt_masking", "scope", "version"], columns="type", values="spearman", sort=False)[K4].round(3).to_string())
print(SP.groupby(["단위", "kt_masking"]).단위수.agg(["min", "max"]).to_string())
