"""s05 - Drive 업로드와 임시 폴더 정리.

1. <TMP> 안 파일이 모두 .csv 인지 확인 (아니면 중단)
2. rclone copy <TMP> googledrive:sdot-analysis/interim/bus_stop  (stops_union*.csv·schema_columns.csv 는 바로 아래, schema_example/ 은 구조 그대로)
3. rclone check <TMP> <REMOTE> (양방향, 해시) → 차이 0 이어야 함
4. 2·3 모두 성공하면 <TMP> 삭제 (시스템 임시 폴더 아래 tmp.* 인지 다시 확인). 하나라도 실패하면 지우지 않고 경로·실패 내용 출력
사용: python3 -I -B s05_upload.py <TMP>
"""
import os, sys, subprocess, shutil, tempfile
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

TMP = tmpdir()
files = sorted(p for p in TMP.rglob("*") if p.is_file())
bad = [p for p in files if p.suffix != ".csv"]
if bad or not files:
    sys.exit(f"중단: CSV가 아닌 파일 {bad} 또는 파일 없음. 임시 폴더 유지: {TMP}")
print("올릴 파일", len(files))
for p in files:
    print(" ", p.relative_to(TMP), p.stat().st_size)

r1 = subprocess.run(["rclone", "copy", str(TMP), REMOTE], capture_output=True, text=True)
print("rclone copy rc", r1.returncode, (r1.stderr or "").replace("\n", " | ")[-600:])
r2 = subprocess.run(["rclone", "check", str(TMP), REMOTE], capture_output=True, text=True)
print("rclone check rc", r2.returncode)
print("  " + "\n  ".join(l for l in (r2.stderr or "").splitlines() if "NOTICE: googledrive: This remote uses" not in l))
r3 = subprocess.run(["rclone", "lsl", REMOTE], capture_output=True, text=True)
print("Drive 목록:\n" + r3.stdout)

sysdir = Path(tempfile.gettempdir()).resolve()
safe_to_delete = TMP.name.startswith("tmp.") and sysdir in TMP.parents
if r1.returncode == 0 and r2.returncode == 0 and safe_to_delete:
    shutil.rmtree(TMP)
    print("임시 폴더 삭제:", TMP, "존재 여부:", TMP.exists())
else:
    print("임시 폴더 유지:", TMP, "| copy rc", r1.returncode, "| check rc", r2.returncode, "| 삭제 조건(tmp.*·시스템 임시 폴더)", safe_to_delete)
    sys.exit(1)
