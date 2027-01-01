"""Κατεβάζει τις 10 καταγραφές .mat (720 MB) από το figshare και ελέγχει τα MD5."""
import hashlib
import json
import urllib.request
from pathlib import Path

API = "https://api.figshare.com/v2/articles/27216219"
OUT = Path(__file__).resolve().parents[1] / "data"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    files = json.load(urllib.request.urlopen(API))["files"]
    for f in files:
        if not (f["name"].startswith("FILE") and f["name"].endswith(".mat")):
            continue
        dst = OUT / f["name"].replace(" ", "_")
        if not (dst.exists() and md5(dst) == f["computed_md5"]):
            print("λήψη", dst.name)
            urllib.request.urlretrieve(f["download_url"], dst)
        assert md5(dst) == f["computed_md5"], f"λάθος MD5: {dst.name}"
    print("ok")


if __name__ == "__main__":
    main()
