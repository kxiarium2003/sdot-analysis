"""s05 - 특수 정류장 확인.

대상 NODE 7개: (a) 111000907(ARS 35331), 111000908(ARS 35341)  (b) v7 ars '0' NODE 5개 102000321, 117000936, 121000967, 121000968, 121001340
확인 자료:
  D21 서울시 버스정류소 위치정보 19개 판본(표본판 포함): NODE 검색 + 관련 ARS 검색
  D23 서울시 정류장마스터: 전 필드 (NODE 검색 + ARS 검색)
  D16 서울시 버스 정류장별 시간대별 승하차 데이터 2024-01~2025-12(로컬 24개월): 월별 ARS·역명·노선·승하차
  D25 서울시 정류장/역사별 수단 출발지/도착지 정보 원자료: 로컬 2025-08 zip(31일) + 2024-07-01 하루 표본 (압축 풀지 않고 스트림 검색)
     2024-07·08, 2025-07 원자료는 Drive에만 있고 크기가 커서 받지 않음 → 그 달은 v7 parquet(D25에서 만든 것)으로만 봄
  D24 서울시 정류장별 사용자유형별 환승 승객수 및 환승시간 정보: 로컬 2025-08 zip(31일)
  일별 승차(v7, s01_node_day), 좌표 → 행정동(2024_2Q·2025_2Q) + SGIS 2024 이름
출력: s05_special_nodes.csv (NODE 행), s05_special_daily.csv (NODE × 124일 승차), s05_portal_missing_d21.csv
사용: python3 -I -B s05_special_nodes.py
"""
import sys, os, subprocess, csv, io, zipfile
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

NODES = {"111000907": "a", "111000908": "a", **{n: "b" for n in ARS0_NODES}}
L = load_d21(complete_only=False)
d23 = load_d23()
P16 = pd.read_parquet(OUT / "s02_d16_pairs.parquet")
ND = pd.read_parquet(OUT / "s01_node_day.parquet")
DN = dong_names()


def zgrep(z: Path, ids):
    """zip 안 모든 csv를 풀지 않고 이어 읽어 ID가 든 줄만 돌려준다."""
    args = ["grep", "-a", "-F"] + sum((["-e", f'"{i}"'] for i in ids), [])
    p1 = subprocess.Popen(["unzip", "-p", str(z)], stdout=subprocess.PIPE)
    p2 = subprocess.run(args, stdin=p1.stdout, capture_output=True)
    p1.stdout.close(); p1.wait()
    return [r for r in csv.reader(io.StringIO(p2.stdout.decode("cp949", errors="replace")))]


ids = list(NODES)
d25 = zgrep(D25Z, ids)
d25s = zgrep(D25S, ids)
d24 = zgrep(D24Z, ids)
with zipfile.ZipFile(D25Z) as z:
    d25_days = len(z.namelist())
with zipfile.ZipFile(D24Z) as z:
    d24_days = len(z.namelist())


def d25_stat(rows, node):
    on = [r for r in rows if len(r) > 3 and r[1] == node]
    off = [r for r in rows if len(r) > 3 and r[2] == node]
    return dict(board=sum(int(r[3] or 0) for r in on), board_days=len({r[0] for r in on}), board_rows=len(on),
                alight=sum(int(r[3] or 0) for r in off), alight_days=len({r[0] for r in off}))


def d24_stat(rows, node):
    off = [r for r in rows if len(r) > 9 and r[1] == node]   # 환승 전 하차
    on = [r for r in rows if len(r) > 9 and r[2] == node]    # 환승 후 승차
    return dict(xfer_on=sum(int(r[4] or 0) for r in on), xfer_on_eld=sum(int(r[8] or 0) for r in on), xfer_on_days=len({r[0] for r in on}),
                xfer_off=sum(int(r[4] or 0) for r in off), xfer_off_days=len({r[0] for r in off}))


rows, daily = [], []
days = [d for m in MS for d in month_days(m)]
for node, grp in NODES.items():
    d = dict(node=node, group={"a": "(a) ARS 35331·35341", "b": "(b) v7 ars '0'"}[grp])
    # v7
    nd = ND[ND.node == node].set_index("date")
    d["v7_ars"] = ";".join(sorted(set(nd.ars.dropna())))
    d["v7_dong8"] = ";".join(sorted(set(nd.dong8.dropna())))
    for m in MS:
        x = nd[nd.ym == m]
        d[f"v7_{m}_board"] = float(x.board.sum())
        d[f"v7_{m}_days"] = int(((x.board > 0) & ~x.imputed).sum())
    s = nd.board.reindex(days).fillna(0)
    d["v7_first_active"] = s[s > 0].index.min() if (s > 0).any() else None
    d["v7_last_active"] = s[s > 0].index.max() if (s > 0).any() else None
    wk = pd.Series([pd.Timestamp(x).dayofweek >= 5 for x in days], index=days)
    d["v7_mean_weekday_active"] = float(s[(s > 0) & ~wk].mean()) if ((s > 0) & ~wk).any() else 0.0
    d["v7_mean_weekend_active"] = float(s[(s > 0) & wk].mean()) if ((s > 0) & wk).any() else 0.0
    daily.append(pd.DataFrame({"node": node, "date": days, "board": s.values, "imputed": [x in IMPUTED for x in days]}))
    # D16
    p = P16[P16.node == node]
    d["d16_months"] = ";".join(sorted(p.ym.unique()))
    d["d16_ars"] = ";".join(sorted(set(p.ars.dropna())))
    d["d16_nm"] = ";".join(sorted(set(p.d16_nm_base.dropna())))
    d["d16_board_24m"] = float(p.board.sum())
    d["d16_alight_24m"] = float(p.alight.sum())
    d["d16_routes_max"] = int(p.routes.max()) if len(p) else 0
    d["d16_study_board"] = ";".join(f"{m}:{int(p.loc[p.ym == m, 'board'].sum())}" for m in MS)
    rel_ars = set(p.ars.dropna()) | set(d["v7_ars"].split(";")) - {"", "0"}
    # D21
    x = L[L.node == node]
    d["d21_node_vers"] = ";".join(sorted(x.ver.unique())) or "없음"
    xa = L[L.ars.isin(rel_ars - {"00000"})]
    d["d21_related_ars_hits"] = " ; ".join(f"{r.ars}:{r.ver}:{r.node}:{r.stop_nm}" for r in xa.drop_duplicates(["ars", "node"]).itertuples()) or "없음"
    d["d21_related_ars_searched"] = ";".join(sorted(rel_ars))
    # D23
    q = d23[d23.CRTR_ID == node]
    if len(q):
        q = q.iloc[0]
        d.update(d23_nm=q.CRTR_NM, d23_ars=q.CRTR_NO, d23_type=q.CRTR_TYPE, d23_x=float(q.LOT), d23_y=float(q.LAT),
                 d23_arrival_info=str(q.BUS_ARVL_INFO_GUIDEM_INSTL).strip())
    qa = d23[d23.CRTR_NO.isin(rel_ars - {"00000"}) & (d23.CRTR_ID != node)]
    d["d23_same_ars_other_nodes"] = " ; ".join(f"{r.CRTR_NO}:{r.CRTR_ID}:{r.CRTR_NM}:{r.CRTR_TYPE}" for r in qa.itertuples()) or "없음"
    # D25 원자료, D24
    for k, v in d25_stat(d25, node).items():
        d[f"d25raw_202508_{k}"] = v
    for k, v in d25_stat(d25s, node).items():
        d[f"d25raw_20240701_{k}"] = v
    for k, v in d24_stat(d24, node).items():
        d[f"d24_202508_{k}"] = v
    d["v7_20240701_board"] = float(nd.board.get("20240701", 0))
    # 행정동
    if "d23_x" in d:
        for y in ["2024", "2025"]:
            c = to_dong(pd.Series([d["d23_x"]]), pd.Series([d["d23_y"]]), y).iloc[0]
            d[f"dong8_{y}"] = c
            d[f"dong_nm_{y}"] = f"{DN.gu_nm.get(c, '')} {DN.dong_nm.get(c, '')}".strip() if pd.notna(c) else None
    rows.append(d)
R = pd.DataFrame(rows)
R["d25raw_days_in_zip_202508"] = d25_days
R["d24_days_in_zip_202508"] = d24_days
R.to_csv(OUT / "s05_special_nodes.csv", index=False, encoding="utf-8-sig")
pd.concat(daily).to_csv(OUT / "s05_special_daily.csv", index=False, encoding="utf-8-sig")

# ---- 포털에 있으나 로컬에 없는 D21 판본 (metadata/D21_bus_stop_location.md 기준)
pd.DataFrame([
    dict(kind="월별 xlsx", period="2026-01-08판 ~ 2026-08-04판", count=8, exact_dates="[미확인] 메타에 시작·끝 날짜만 기록", note="연구 기간 이후"),
    dict(kind="연도별 CSV", period="2021년 각월 1일", count=1, exact_dates="", note="연구 기간 이전"),
    dict(kind="연도별 CSV", period="2022년 각월 1일", count=1, exact_dates="", note="연구 기간 이전"),
    dict(kind="연도별 CSV", period="2023년 각월 1일", count=1, exact_dates="", note="연구 기간 이전"),
    dict(kind="xlsx", period="2018·2019·2020", count=3, exact_dates="", note="연구 기간 이전"),
]).to_csv(OUT / "s05_portal_missing_d21.csv", index=False, encoding="utf-8-sig")

for r in R.to_dict("records"):
    print("\n==", r["node"])
    for k, v in r.items():
        if k.startswith("v7_2") and k.endswith("_days"):
            continue
        print(f"  {k}: {v}")
