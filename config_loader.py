"""Loads config.yaml and re-exports every value as a module-level name.

Notebooks do `from config_loader import *` so they can use bare names
like SUBSAMPLE, BART_CKPT, NUM_BEAMS, BART_DIR, etc.

Also sets HF_HOME (and friends) and applies torch backend tweaks for
recent CUDA GPUs, so this has to be imported BEFORE transformers/datasets.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

_CONFIG_PATH = Path(__file__).with_name("config.yaml")
with open(_CONFIG_PATH, encoding="utf-8") as _f:
    _cfg = yaml.safe_load(_f)

# Run mode
SUBSAMPLE  = bool(_cfg["subsample"])
TRAIN_SIZE = int(_cfg["train_size"])
VAL_SIZE   = int(_cfg["val_size"])
TEST_SIZE  = int(_cfg["test_size"])

_fr = _cfg["force_rebuild"]
FORCE_REBUILD_DATA     = bool(_fr["data"])
FORCE_REBUILD_BASELINE = bool(_fr["baseline"])
FORCE_REBUILD_BART     = bool(_fr["bart"])
FORCE_REBUILD_PREDS    = bool(_fr["preds"])

# Reproducibility
SEED = int(_cfg["seed"])
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Cache layout
CACHE_ROOT      = os.path.abspath(_cfg["cache_root"])
HF_CACHE        = os.path.join(CACHE_ROOT, "hf")
DATA_CACHE      = os.path.join(CACHE_ROOT, "data")
CKPT_DIR        = os.path.join(CACHE_ROOT, "checkpoints")
DATASET_CACHE   = os.path.join(DATA_CACHE, "datasets_processed")
TOKENIZED_CACHE = os.path.join(DATA_CACHE, "tokenized")
for _d in (HF_CACHE, DATA_CACHE, CKPT_DIR, DATASET_CACHE, TOKENIZED_CACHE):
    os.makedirs(_d, exist_ok=True)

# Must be set BEFORE transformers/datasets are imported in the notebook.
os.environ.setdefault("HF_HOME",            HF_CACHE)
os.environ.setdefault("HF_DATASETS_CACHE",  os.path.join(HF_CACHE, "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_CACHE, "models"))

# Hardware / runtime
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP   = torch.cuda.is_available()
AMP_DTYPE = torch.bfloat16
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

# Baseline (BiLSTM + Bahdanau)
_b = _cfg["baseline"]
VOCAB_SIZE  = int(_b["vocab_size"])
MAX_ART_LEN = int(_b["max_art_len"])
MAX_SUM_LEN = int(_b["max_sum_len"])
EMB_DIM     = int(_b["emb_dim"])
ENC_UNITS   = int(_b["enc_units"])
DEC_UNITS   = 2 * ENC_UNITS
ENC_DIM     = 2 * ENC_UNITS
EPOCHS      = int(_b["epochs"])
BATCH_SIZE  = int(_b["batch_size"])
LR          = float(_b["lr"])
PATIENCE    = int(_b["patience"])
LOG_EVERY   = int(_b["log_every"])
BASELINE_TRAIN_LIMIT = (None if _b["train_limit"] in (None, "null")
                        else int(_b["train_limit"]))
MIN_SUM_LEN = int(_b["min_sum_len"])

# BART fine-tune
# Pick the active profile; fall back to the legacy `bart:` block if missing.
_BART_PROFILE = str(_cfg.get("bart_profile", "fast")).lower()
_profile_key  = f"bart_{_BART_PROFILE}"
if _profile_key in _cfg:
    _bt = _cfg[_profile_key]
else:
    _bt = _cfg["bart"]
BART_PROFILE       = _BART_PROFILE
BART_CKPT          = str(_bt["ckpt"])
MAX_INPUT          = int(_bt["max_input_smoke"]  if SUBSAMPLE else _bt["max_input_full"])
MAX_TARGET         = int(_bt["max_target_smoke"] if SUBSAMPLE else _bt["max_target_full"])
BART_NUM_EPOCHS    = int(_bt["num_epochs"])
BART_TRAIN_BS      = int(_bt["train_batch_size"])
BART_GRAD_ACCUM    = int(_bt.get("grad_accum_steps", 1))
BART_EVAL_BS_TRAIN = int(_bt["eval_bs_train_loop"])
BART_LR            = float(_bt["lr"])
BART_WD            = float(_bt["weight_decay"])
BART_WARMUP_RATIO  = float(_bt["warmup_ratio"])
BART_LABEL_SMOOTH  = float(_bt["label_smoothing"])
BART_LOG_STEPS     = int(_bt["logging_steps"])
BART_EVAL_STRATEGY = str(_bt.get("eval_strategy", "no"))
BART_LOAD_BEST     = bool(_bt.get("load_best_model", False))
_eval_sub          = _bt.get("eval_subset", None)
BART_EVAL_SUBSET   = (None if _eval_sub in (None, "null") else int(_eval_sub))
BART_PRED_WITH_GEN = bool(_bt.get("predict_with_generate", False))

# Eval / generation
_ev = _cfg["eval"]
N_EVAL          = int(_ev["n_eval_smoke"]      if SUBSAMPLE else _ev["n_eval_full"])
BART_EVAL_BS    = int(_ev["bart_eval_bs_smoke"] if SUBSAMPLE else _ev["bart_eval_bs_full"])
NUM_BEAMS       = int(_ev["num_beams_smoke"]   if SUBSAMPLE else _ev["num_beams_full"])
MAX_GEN         = int(_ev["max_gen_smoke"]     if SUBSAMPLE else _ev["max_gen_full"])
MIN_GEN         = int(_ev["min_gen_smoke"]     if SUBSAMPLE else _ev["min_gen_full"])
LENGTH_PENALTY  = float(_ev["length_penalty_smoke"] if SUBSAMPLE else _ev["length_penalty_full"])
EARLY_STOPPING  = bool(_ev["early_stopping_smoke"]  if SUBSAMPLE else _ev["early_stopping_full"])
NO_REPEAT_NGRAM = int(_ev["no_repeat_ngram"])

# Special tokens
PAD, UNK, SOS, EOS = "<pad>", "<unk>", "<sos>", "<eos>"
SPECIAL = [PAD, UNK, SOS, EOS]

# Derived helpers
SPLIT_TAG = f"sub_{TRAIN_SIZE}_{VAL_SIZE}_{TEST_SIZE}" if SUBSAMPLE else "full"
BART_TAG  = BART_CKPT.replace("/", "_")
BART_DIR  = os.path.join(CKPT_DIR, f"bart_{BART_TAG}_{BART_PROFILE}")
# Portable export folder is also profile-suffixed so multiple runs co-exist.
BART_EXPORT_DIR = os.path.join(CACHE_ROOT, f"bart_summarizer_{BART_PROFILE}")
HF_MODELS_DIR = os.path.join(HF_CACHE, "transformers")

VOCAB_CACHE_PATH  = os.path.join(DATA_CACHE, f"vocab_{VOCAB_SIZE}.pkl")
ARRAYS_CACHE_PATH = os.path.join(
    DATA_CACHE,
    f"encoded_{'sub' if SUBSAMPLE else 'full'}_v{VOCAB_SIZE}_a{MAX_ART_LEN}_s{MAX_SUM_LEN}.npz",
)
RAW_DATASET_PATH    = os.path.join(DATASET_CACHE, f"cnn_dailymail_{SPLIT_TAG}")
BART_TOKENIZED_PATH = os.path.join(
    TOKENIZED_CACHE, f"{BART_TAG}_{SPLIT_TAG}_in{MAX_INPUT}_tgt{MAX_TARGET}",
)
PREDS_CACHE_PATH = os.path.join(
    DATA_CACHE,
    f"preds_{'sub' if SUBSAMPLE else 'samp'}_n{N_EVAL}_v6_{BART_TAG}_b{NUM_BEAMS}.pkl",
)

def baseline_ckpt_paths():
    """Return (encoder_ckpt, decoder_ckpt, best_marker) for the current baseline config."""
    tag = f"e{EPOCHS}_n{BASELINE_TRAIN_LIMIT or 'all'}"
    return (
        os.path.join(CKPT_DIR, f"baseline_encoder_{tag}.pt"),
        os.path.join(CKPT_DIR, f"baseline_decoder_{tag}.pt"),
        os.path.join(CKPT_DIR, f"baseline_best_{tag}.pt"),
    )

def bart_done_marker():
    return os.path.join(BART_DIR, "FINETUNED.txt")

print(f"[config] SUBSAMPLE={SUBSAMPLE}  split={SPLIT_TAG}  BART={BART_CKPT}  "
      f"profile={BART_PROFILE} (epochs={BART_NUM_EPOCHS}, eff_bs={BART_TRAIN_BS*BART_GRAD_ACCUM}, "
      f"lr={BART_LR:g})  device={DEVICE}")
