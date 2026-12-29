# =============================================================
# STEP B0 (by ID) - Download the SAME 50 arXiv papers used in version 1.
# Avoids the arXiv search service (which can return HTTP 429 on Colab).
# Run in Colab:
#     !python stepB0b_download_by_id.py
# =============================================================
import os, time, requests

PAPER_IDS = [
    "2612.30022v1",
    "2612.29983v1",
    "2612.29935v1",
    "2612.29904v1",
    "2612.29891v1",
    "2612.29847v1",
    "2612.29811v1",
    "2612.29798v1",
    "2612.29739v1",
    "2612.29727v1",
    "2612.29723v1",
    "2612.29714v1",
    "2612.29711v1",
    "2612.29683v1",
    "2612.29679v1",
    "2612.29678v1",
    "2612.29676v1",
    "2612.29654v1",
    "2612.29582v1",
    "2612.29563v1",
    "2612.29372v1",
    "2612.29325v1",
    "2612.29300v1",
    "2612.29270v1",
    "2612.29134v1",
    "2612.29095v1",
    "2612.29076v1",
    "2612.29063v1",
    "2612.28960v1",
    "2612.28856v1",
    "2612.28787v1",
    "2612.28785v1",
    "2612.28778v1",
    "2612.28757v1",
    "2612.28701v1",
    "2612.29902v1",
    "2612.28644v1",
    "2612.28569v1",
    "2612.28412v1",
    "2612.28407v1",
    "2612.28362v1",
    "2612.28331v1",
    "2612.28317v1",
    "2612.28307v1",
    "2612.28210v1",
    "2612.28184v1",
    "2612.28163v1",
    "2612.28153v1",
    "2612.28113v1",
    "2612.28090v1"
]

os.makedirs("papers", exist_ok=True)
headers = {"User-Agent": "PRISM-research-script (academic use)"}
failed = []
for n, pid in enumerate(PAPER_IDS, 1):
    path = os.path.join("papers", f"{pid}.pdf")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        print(f"{n:2d}. {pid} already downloaded"); continue
    for attempt in range(5):
        try:
            r = requests.get(f"https://arxiv.org/pdf/{pid}", headers=headers, timeout=60)
            if r.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"    arXiv busy, waiting {wait} s ..."); time.sleep(wait); continue
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            with open(path, "wb") as f:
                f.write(r.content)
            print(f"{n:2d}. {pid} ok"); break
        except Exception as e:
            print(f"    {pid} attempt {attempt + 1} failed: {e}"); time.sleep(10)
    else:
        failed.append(pid)
    time.sleep(4)                       # be polite to arXiv

ok = len(PAPER_IDS) - len(failed)
print(f"\nDownloaded {ok} of {len(PAPER_IDS)} papers into ./papers")
if failed:
    print("Failed (run this script again later; finished files are skipped):", failed)
