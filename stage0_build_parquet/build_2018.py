"""Stage 0 build for the Amazon-2018 Instruments dataset.

Input (DECOR preprocessing, genuinely 2018):
  dataset/Amazon_2018_Instruments/user_seqs.json         user id -> ordered item ids
  dataset/Amazon_2018_Instruments/metadata.sentence.json "i:<item>" -> metadata sentence

Output (mirrors the 2023 schema exactly):
  results/stage0_build_parquet_2018/{items,train,valid,test}.parquet

Split convention matches stage0_build_parquet/build_recbole_parquet.py: the last two
interactions of every session are the valid and test holdouts; every earlier prefix is a
train row.  Ids are remapped to dense ints (items by original numeric id, users likewise).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "dataset" / "Amazon_2018_Instruments"
OUT = REPO / "results" / "stage0_build_parquet_2018"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seqs = json.loads((SRC / "user_seqs.json").read_text())
    meta = json.loads((SRC / "metadata.sentence.json").read_text())

    items = sorted({i for seq in seqs.values() for i in seq}, key=lambda s: int(s))
    item_to_id = {asin: idx for idx, asin in enumerate(items)}
    users = sorted(seqs.keys(), key=lambda s: int(s))

    item_rows = []
    for asin in items:
        sentence = str(meta.get("i:" + asin, "") or "")
        item_rows.append({"item_id": item_to_id[asin], "title": sentence,
                          "categories": None, "features": None, "description": None})
    pd.DataFrame(item_rows).to_parquet(OUT / "items.parquet", index=False)

    train_rows, valid_rows, test_rows = [], [], []
    for user_idx, user in enumerate(users):
        session = [item_to_id[a] for a in seqs[user]]
        if len(session) < 3:
            continue
        for cut in range(1, len(session) - 2):
            train_rows.append({"user": user_idx, "history": np.asarray(session[:cut], dtype=np.int64),
                               "seen_history": np.asarray(session[:cut], dtype=np.int64),
                               "target": int(session[cut])})
        valid_rows.append({"user": user_idx,
                           "history": np.asarray(session[:-2], dtype=np.int64),
                           "seen_history": np.asarray(session[:-2], dtype=np.int64),
                           "target": int(session[-2])})
        test_rows.append({"user": user_idx,
                          "history": np.asarray(session[:-1], dtype=np.int64),
                          "seen_history": np.asarray(session[:-1], dtype=np.int64),
                          "target": int(session[-1])})

    pd.DataFrame(train_rows).to_parquet(OUT / "train.parquet", index=False)
    pd.DataFrame(valid_rows).to_parquet(OUT / "valid.parquet", index=False)
    pd.DataFrame(test_rows).to_parquet(OUT / "test.parquet", index=False)
    print(f"items={len(item_rows)} train={len(train_rows)} valid={len(valid_rows)} test={len(test_rows)}")


if __name__ == "__main__":
    main()
