"""s04 - v4b가 2024-08-20을 결측으로 보고 D16 서울시 버스 정류장별 시간대별 승하차 데이터로 채운 이유 확인 (출력 파일 없음, 화면 출력만).

근거 찾는 곳 (읽기만):
  data/raw/D25_stop_mode_od/file_list_drive.csv, metadata/D25_stop_mode_od.md
  outputs/est_v2/report_est_v2_eda.md (이상 발견), outputs/est_v3/s00_common.py·report_est_v3.md (사용자 지정 대체일)
  outputs/bus65_v4/report_v4.md, s03b_estimate.py (MISSING), s03b_check_202408.csv (버린 실제값)
  Drive: rclone lsjson 으로 D25 zip 크기·수정 시각만 (내려받지 않음)
사용: python3 -I -B s04_imputed_check.py
"""
import os, sys, subprocess, json
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *


def grep(path, *keys):
    p = ROOT / path
    for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if any(k in line for k in keys):
            print(f"  {path}:{i}: {line.strip()[:300]}")


print("[1] 목록 파일")
fl = pd.read_csv(RAW / "D25_stop_mode_od/file_list_drive.csv", dtype=str)
print(fl[["파일", "bytes", "상태"]].to_string(index=False))
print("[2] 메타")
grep("metadata/D25_stop_mode_od.md", "2024-08-21", "30/31")
print("[3] 이상 발견 (est_v2 EDA)")
grep("outputs/est_v2/report_est_v2_eda.md", "2024-08-20")
print("[4] 사용자 지정 대체일 (est_v3)")
grep("outputs/est_v3/s00_common.py", "20240820", "대체일")
grep("outputs/est_v3/report_est_v3.md", "2024-08-20")
print("[5] v4 / v4b")
grep("outputs/bus65_v4/report_v4.md", "2024-08-20", "[지시]")
grep("outputs/bus65_v4/s03b_estimate.py", "MISSING =")
c = pd.read_csv(ROOT / "outputs/bus65_v4/s03b_check_202408.csv", index_col=0).value
for k in ["d25_dropped_20240820", "d25_days_used", "d16_month_board", "d25_rest_board", "imputed_two_days_board"]:
    print(f"  s03b_check_202408 {k} = {c[k]}")
print("[6] Drive D25 zip (lsjson, 크기·시각만)")
r = subprocess.run(["rclone", "lsjson", "googledrive:sdot-analysis/data1/D25_stop_mode_od/"], capture_output=True, text=True)
for x in json.loads(r.stdout or "[]"):
    print(f"  {x['Name']} {x['Size']:,} {x['ModTime']}")
sz = {r.파일: int(r.bytes) for r in fl.itertuples()}
print("  목록 파일과 크기 같음:", all(sz.get(x["Name"]) == x["Size"] for x in json.loads(r.stdout or "[]") if x["Name"] in sz))
