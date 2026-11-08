"""
Download the two public corpora used by the deployed-memory evaluation into
data/, pinned to fixed commits and checked against SHA-256 sums.

  Banking77 (Casanueva et al., 2020): PolyAI-LDN/task-specific-datasets
  AG News   (Zhang et al., 2015):     CSV copy in mhjabreel/CharCnn_Keras

Run once before run_local.py or run_defense_eval.py:

    python fetch_data.py
"""
from __future__ import annotations
import hashlib
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

BANKING = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
           "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/")
AGNEWS = ("https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/"
          "555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv/")

FILES = {
    "banking77_train.csv": (BANKING + "train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    "banking77_test.csv": (BANKING + "test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    "agnews_train.csv": (AGNEWS + "train.csv", "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"),
    "agnews_test.csv": (AGNEWS + "test.csv", "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699"),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    os.makedirs(DATA, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, path)
        digest = sha256(path)
        if digest != expected:
            raise SystemExit(f"{name}: checksum mismatch ({digest}); delete it and retry")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
