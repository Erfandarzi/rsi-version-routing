"""Sentence embeddings (all-MiniLM-L6-v2, mean pooled, unit length) of every question in the four studies. Arg: model folder."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from data import *
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(4); need = {}
for r in searches(): need |= dict.fromkeys(r["vq"] + r["gq"])
for f in ("labels.json", "math.json"):
    for t in json.load(open(RAW / f)).values(): need |= dict.fromkeys(q["question"] for q in t["rows"])
D = questions(); pan, _ = loops()
for p in pan.values(): need |= dict.fromkeys(D[p["task"]][i]["question"] for i in p["ids"])
Q = sorted(need, key=len); tok, net = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True), AutoModel.from_pretrained(sys.argv[1], local_files_only=True).eval(); E = []
with torch.inference_mode():
    for i in range(0, len(Q), 128):
        b = tok(Q[i:i + 128], padding=True, truncation=True, max_length=256, return_tensors="pt"); h = net(**b).last_hidden_state; m = b["attention_mask"][..., None]
        E.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy())
np.savez_compressed(OUT / "embeddings.npz", q=np.array(Q), e=np.concatenate(E).astype(np.float32)); print(len(Q), "questions embedded")
