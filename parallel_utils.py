"""Parallel CPU helpers for nb01 vocab build + encode.

Workers spawned by multiprocess.Pool on Windows re-import __main__ to look up
function references. Jupyter's __main__ doesn't expose notebook-defined names,
so worker functions must live in a real importable module, hence this file.
"""
import re
from collections import Counter
import numpy as np

_URL  = re.compile(r"https?://\S+|www\.\S+")
_CNN  = re.compile(r"^\s*\(cnn\)\s*--\s*", flags=re.IGNORECASE)
_WS   = re.compile(r"\s+")
_KEEP = re.compile(r"[^a-z0-9\.\,\!\?\'\s]")


def clean_text(s: str) -> str:
    s = s.lower()
    s = _CNN.sub("", s)
    s = _URL.sub(" ", s)
    s = _KEEP.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def count_chunk(texts):
    c = Counter()
    for t in texts:
        c.update(clean_text(t).split())
    return c


def chunked(seq, n_chunks):
    n = len(seq)
    size = (n + n_chunks - 1) // n_chunks
    return [seq[i:i + size] for i in range(0, n, size)]


_WORKER_STATE = {}


def enc_init(stoi, unk, sos, eos, pad):
    _WORKER_STATE["stoi"] = stoi
    _WORKER_STATE["unk_id"] = stoi[unk]
    _WORKER_STATE["sos_id"] = stoi[sos]
    _WORKER_STATE["eos_id"] = stoi[eos]
    _WORKER_STATE["pad_id"] = stoi[pad]


def _pad_to(seq, max_len, pad_id):
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [pad_id] * (max_len - len(seq))


def encode_one(args):
    text, max_len, add_sos_eos = args
    s = _WORKER_STATE["stoi"]
    unk_id = _WORKER_STATE["unk_id"]
    toks = clean_text(text).split()
    ids = [s.get(w, unk_id) for w in toks]
    if add_sos_eos:
        ids = [_WORKER_STATE["sos_id"]] + ids[: max_len - 2] + [_WORKER_STATE["eos_id"]]
    else:
        ids = ids[:max_len]
    return _pad_to(ids, max_len, _WORKER_STATE["pad_id"])
