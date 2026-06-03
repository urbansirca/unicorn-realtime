from time import time
import numpy as np
import torch
from torch import nn
from scipy.signal import butter, sosfiltfilt, resample_poly


patch_size = 200
n_patches = 4


from modules.neurorvq import NeuroRVQFM


from functools import partial


# --- NeuroRVQ-specific preprocessing ---------------------------------------
# NeuroRVQ was trained at 200 Hz with a 0.5-45 Hz bandpass + CAR. Anything we
# feed it must match that distribution. The clean_pipeline upstream already
# handles HP/line-noise/IMU/ASR; this stage only enforces the model's expected
# band/rate/reference. Bandpass keeps a 4th-order Butterworth shape identical
# to training; LP at 45 also serves as anti-alias for the 250 -> 200 decimation
# (well below the 100 Hz Nyquist of the target rate).
_FS_IN = 250
_FS_MODEL = 200
_BAND = (0.5, 45.0)
_RVQ_BANDPASS = butter(4, _BAND, btype="band", fs=_FS_IN, output="sos")


def preprocess_neurorvq(eeg_clean):
    """eeg_clean: (n_eeg, n_samples) @ 250 Hz, already cleaned upstream.
    Returns: (n_eeg, n_samples * 4/5) @ 200 Hz, model-ready (float32, contiguous)."""
    x = sosfiltfilt(_RVQ_BANDPASS, np.asarray(eeg_clean, dtype=np.float64), axis=-1)
    x = resample_poly(x, up=4, down=5, axis=-1)         # 250 -> 200 Hz
    x = x - np.mean(x, axis=0, keepdims=True)           # CAR (after artifact cleaning)
    return np.ascontiguousarray(x, dtype=np.float32)


# NeuroRVQ config (copied from flags_NeuroRVQ.yml and utils/functional.py)
EEG_size= 1600
patch_size= 200
n_patches= 256
n_code= 8192 # 8192
use_for_pretraining= False
in_chans_second_stage= 1
out_chans_second_stage= 8 # 8 (base), 16 (large), 32 (huge)
depth_second_stage= 12 # 12 (base), 24 (large), 48 (huge)
num_heads_second_stage= 10 # 10 (base), 16 (large), 16 (huge)
mlp_ratio_second_stage= 4.
qkv_bias_second_stage= True
drop_rate_second_stage= 0.
attn_drop_rate_second_stage= 0.
drop_path_rate_second_stage= 0.
init_values_second_stage= 1.e-5 # 0.1 (base), 1.e-5 (large), 1.e-6 (huge)
init_scale_second_stage= 0.001
embed_dim_second_stage= 200 # 200 (base), 400 (large), 800 (huge)
lr = 5e-4
layer_decay = 0.975
weight_decay = 1e-2
amp_dtype=torch.bfloat16
warmup_epochs = 4

ch_names_global = np.array([b'a1', b'a2', b'af3', b'af4', b'af7', b'af8', b'afz', b'c1', b'c2',
    b'c3', b'c4', b'c5', b'c6', b'ccp1', b'ccp2', b'ccp3', b'ccp4',
    b'ccp5', b'ccp6', b'ccp7', b'ccp8', b'cfc1', b'cfc2', b'cfc3',
    b'cfc4', b'cfc5', b'cfc6', b'cfc7', b'cfc8', b'cp1', b'cp2',
    b'cp3', b'cp4', b'cp5', b'cp6', b'cpz', b'cz', b'eog', b'f1',
    b'f10', b'f2', b'f3', b'f4', b'f5', b'f6', b'f7', b'f8', b'f9',
    b'fc1', b'fc2', b'fc3', b'fc4', b'fc5', b'fc6', b'fcz', b'fp1',
    b'fp2', b'fpz', b'ft7', b'ft8', b'fz', b'iz', b'loc', b'o1', b'o2',
    b'oz', b'p08', b'p1', b'p10', b'p2', b'p3', b'p4', b'p5', b'p6',
    b'p7', b'p8', b'p9', b'po1', b'po10', b'po2', b'po3', b'po4',
    b'po7', b'po8', b'po9', b'poz', b'pz', b'roc', b'sp1', b'sp2',
    b't1', b't10', b't2', b't3', b't4', b't5', b't6', b't7', b't8',
    b't9', b'tp10', b'tp7', b'tp8', b'tp9'])

def create_embedding_ix(n_time, max_n_patches, ch_names_sample, ch_names_global):
    """Creates temporal and spatial embedding indices for a sample with given regular shape.
    Args:
        n_time: Int. Number of patches along the time dimension
        max_n_patches: The maximum number of patches, for aligning the current time-point to the right.
        ch_names_sample (n_channels_sample,): The specific channel names of the sample
        ch_names_global (n_channels_global): The reference channel names of the model
    Returns:
        temp_embed_ix (1, n_patches): tensor
        spat_embed_ix (1, n_patches): tensor
    """

    # Temporal embedding ix
    temp_embed_ix = torch.arange(max_n_patches - n_time, max_n_patches)
    temp_embed_ix = temp_embed_ix.repeat(len(ch_names_sample))
    temp_embed_ix = temp_embed_ix.reshape(1, -1)

    # Spatial embedding ix
    spat_embed_ix = torch.tensor([np.where(ch_names_global == c)[0][0] for c in ch_names_sample])
    spat_embed_ix = torch.repeat_interleave(spat_embed_ix, n_time)
    spat_embed_ix = spat_embed_ix.reshape(1, -1)

    return temp_embed_ix, spat_embed_ix

# 'cpu' is the safest default on Mac — MPS support for some custom ops in
# NeuroRVQ is hit-or-miss. Switch to 'mps' to try the GPU.
DEVICE = "cpu"

# Channels reflect what each checkpoint was finetuned on — the names drive the
# spatial-embedding lookup, so they must match training. The Unicorn hardware
# emits Fz/C3/Cz/C4/Pz/PO7/Oz/PO8 in slot order (see preprocess.ELECTRODES);
# the ku_mi entry positionally relabels PO7→PO9 and PO8→PO10 to match how that
# model was trained (KU MI used PO9/PO10).
PRESETS = {
    "ku_mi": {
        "kind": "neurorvq",
        "weights": "weights/ku_mi_neurorvq.pt",
        "classes": ["left", "right"],
        "channels": ["FZ", "C3", "CZ", "C4", "PZ", "PO9", "OZ", "PO10"],
        "n_times": 4,
    },
    "high_gamma": {
        "kind": "neurorvq",
        "weights": "weights/high_gamma_neurorvq.pt",
        "classes": ["no_action", "left_fist", "right_fist", "both_feet"],
        "channels": ["FZ", "C3", "CZ", "C4", "PZ", "PO7", "OZ", "PO8"],
        "n_times": 4,
    },
    "riemann_clean": {
        "kind": "riemann",
        "input": "clean",   # uses HP + IMU regression + (fitted) subspace cleaner
        "weights": "weights/riemann_mi_clean.pkl",
        "classes": ["none", "left", "right"],
    },
    "riemann_raw": {
        "kind": "riemann",
        "input": "raw",     # uses HP-only (no IMU regression, no subspace cleaner)
        "weights": "weights/riemann_mi_raw.pkl",
        "classes": ["none", "left", "right"],
    },
}

DEFAULT_PRESET = "ku_mi"


def load_model(preset=DEFAULT_PRESET):
    """Load a model by preset name. Dispatches on cfg['kind']."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; available: {list(PRESETS)}")
    cfg = PRESETS[preset]
    kind = cfg.get("kind", "neurorvq")

    if kind == "riemann":
        from modules.riemann_mi import RiemannMI
        m = RiemannMI.load(cfg["weights"])
        m.preset = preset  # type: ignore[attr-defined]
        return m

    n_outputs = len(cfg["classes"])
    n_times = cfg["n_times"]

    m = NeuroRVQFM(n_patches=n_patches,
                        patch_size=patch_size,
                        in_chans=in_chans_second_stage, out_chans=out_chans_second_stage,
                        num_classes=0,
                        embed_dim=embed_dim_second_stage,
                        depth=depth_second_stage,
                        num_heads=num_heads_second_stage,
                        mlp_ratio=mlp_ratio_second_stage, qkv_bias=qkv_bias_second_stage,
                        qk_norm=partial(nn.LayerNorm, eps=1e-6), drop_rate=drop_rate_second_stage,
                        attn_drop_rate=attn_drop_rate_second_stage,
                        drop_path_rate=drop_path_rate_second_stage,
                        init_values=init_values_second_stage,
                        init_scale=init_scale_second_stage,
                        n_global_electrodes=len(ch_names_global),
                        use_as_encoder=True, vocab_size=n_code,
                        use_for_pretraining=use_for_pretraining)

    # the finetuned checkpoint includes a classification head; build it before loading.
    # binary tasks use a single sigmoid logit (BCE), >2 classes use one logit each (softmax).
    m.reset_classifier(n_outputs if n_outputs > 2 else 1)

    model_state_dict = torch.load(cfg["weights"], map_location='cpu')
    m.load_state_dict(model_state_dict, strict=False)
    m.to(DEVICE).eval()

    # channel names must be lowercase bytes to match ch_names_global
    ch_names_sample = np.array([c.lower().encode() for c in cfg["channels"]])
    m.chmask = np.isin(ch_names_sample, ch_names_global)
    m.n_time = n_times
    m.exit_block = None
    m.classes = cfg["classes"]
    m.preset = preset

    # cache embedding indices once
    m._temp_ix, m._spat_ix = create_embedding_ix(
        n_times, n_patches, ch_names_sample[m.chmask], ch_names_global
    )
    m._temp_ix = m._temp_ix.to(DEVICE)
    m._spat_ix = m._spat_ix.to(DEVICE)
    return m


def predict(model, x):
    """x: np.ndarray (n_channels, n_samples) where n_samples = n_time * patch_size.
    Returns (pred_class, probs)."""
    x = torch.from_numpy(x).float().unsqueeze(0)
    x = x[:, model.chmask, :]
    x = x.reshape(1, x.shape[1], model.n_time, patch_size).to(DEVICE)

    with torch.inference_mode():
        logits, _ = model(
            x, model._temp_ix, model._spat_ix, exit_block=model.exit_block
        )
        logits = logits.squeeze(-1).float().cpu()

    if logits.ndim == 2:
        prob = torch.softmax(logits, dim=-1)[0].numpy()
    else:
        p1 = float(torch.sigmoid(logits).item())
        prob = np.array([1 - p1, p1])
    return int(prob.argmax()), prob


if __name__ == "__main__":
    import sys
    preset = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PRESET
    model = load_model(preset)
    cfg = PRESETS[preset]
    dummy = np.random.randn(len(cfg["channels"]), cfg["n_times"] * patch_size).astype(np.float32)

    t0 = time()
    pred, prob = predict(model, dummy)
    t1 = time()
    print(f"preset={preset}  pred={model.classes[pred]}  probs={dict(zip(model.classes, prob.round(3)))}")
    print(f"Inference time: {t1 - t0:.4f} seconds")
