"""Visualize SmolVLA attention: which image patches each prompt token attends to."""
import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

POLICY_REPO = "minssuung/store_play_smolvla_en"
DATASET_REPO = "minssuung/store_play_v1_en"
RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist_left": "observation.images.camera2",
    "observation.images.wrist_right": "observation.images.camera3",
}
PROMPTS = [
    "give me strawberry",
    "give me broccoli",
    "give me grapes",
    "give me kiwi",
    "give me pineapple",
    "give me banana",   # OOD
]

VLM_SEQ_LEN = 241          # determined by probe
N_IMG_TOKENS = 192         # 3 cameras × 64
TOKENS_PER_CAMERA = 64
GRID = 8                   # 8×8 per camera
CAMERA_ORDER = ["camera1 (top)", "camera2 (wrist_left)", "camera3 (wrist_right)"]
CAMERA_KEYS = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]

# === capture state ===
vlm_self_probs_collected = []  # list of (n_heads, 241, 241) per VLM-self call

orig = SmolVLMWithExpertModel.eager_attention_forward

def patched(self, attention_mask, batch_size, head_dim, query_states, key_states, value_states):
    num_att_heads = self.num_attention_heads
    num_kv = self.num_key_value_heads
    grp = num_att_heads // num_kv
    seqlen = key_states.shape[1]
    k_exp = key_states[:, :, :, None, :].expand(batch_size, seqlen, num_kv, grp, head_dim).reshape(batch_size, seqlen, -1, head_dim)
    v_exp = value_states[:, :, :, None, :].expand(batch_size, seqlen, num_kv, grp, head_dim).reshape(batch_size, seqlen, -1, head_dim)
    q = query_states.to(torch.float32).transpose(1, 2)
    k = k_exp.to(torch.float32).transpose(1, 2)
    aw = torch.matmul(q, k.transpose(2, 3)) * (head_dim ** -0.5)
    big_neg = torch.finfo(aw.dtype).min
    masked = torch.where(attention_mask[:, None, :, :], aw, big_neg)
    probs = nn.functional.softmax(masked, dim=-1)

    if probs.shape[2] == VLM_SEQ_LEN and probs.shape[3] == VLM_SEQ_LEN:
        # capture only VLM self-attention
        vlm_self_probs_collected.append(probs.detach().cpu().float()[0])  # (n_heads, 241, 241)

    probs = probs.to(v_exp.dtype)
    att_output = torch.matmul(probs, v_exp.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(batch_size, -1, num_kv * grp * head_dim)
    return att_output

SmolVLMWithExpertModel.eager_attention_forward = patched


def deproject_image(img_tensor):
    """LeRobotDataset returns float [0,1] (3, H, W). Convert to uint8 (H, W, 3)."""
    arr = img_tensor.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return arr


def get_text_token_positions(tokenizer, prompt: str, max_length: int = 48):
    """Return [start, end) indices of real (non-padding) text tokens within the 48-token block."""
    enc = tokenizer(prompt + "\n", return_tensors="pt", padding="max_length", max_length=max_length, truncation=True)
    n_real = int(enc.attention_mask[0].sum().item())
    # padding is on the right (see config: padding_side="right")
    return 0, n_real


def main():
    device = "cuda"
    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=POLICY_REPO,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
        },
    )
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")

    ds = LeRobotDataset(DATASET_REPO, episodes=[5])
    sample = ds[400]
    print(f"Frame: ep 5, idx 400, original task = {sample.get('task')!r}")

    # Reference camera images (raw, for overlay)
    cam_imgs = {k: deproject_image(sample[k]) for k in CAMERA_KEYS}

    # Per prompt: average attention from prompt tokens → image patches per camera
    # attention_per_prompt[prompt] = {cam_key: (GRID, GRID) heatmap}
    attention_per_prompt = {}

    for prompt in PROMPTS:
        vlm_self_probs_collected.clear()
        batch = {k: v for k, v in sample.items() if k != "action"}
        batch["task"] = prompt
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(batch)
            _ = policy.predict_action_chunk(processed)

        print(f"\n=== {prompt!r} === captured {len(vlm_self_probs_collected)} VLM self-attn layers")
        if not vlm_self_probs_collected:
            print("WARNING no VLM self-attention captured")
            continue

        # Use last few layers (more semantic) — average them
        # Each is shape (n_heads, 241, 241)
        last_layers = torch.stack(vlm_self_probs_collected[-4:])  # (4, n_heads, 241, 241)
        # Average over layers and heads
        avg = last_layers.mean(dim=(0, 1))  # (241, 241)

        # Text token positions inside the 48-text-token block
        text_start, text_end = get_text_token_positions(tokenizer, prompt)
        # In the full VLM sequence, text block is the last 48 tokens; image block is first N_IMG_TOKENS+1
        # Actually layout is uncertain. Probe says total = 241 = 192 image + 48 text + 1 special
        # Assume order [special?, image..., text..., ] or [image..., text...]
        # Let's try: tokens [0 : 192] = image (3 cams), [192 : 240] = text (48), [240] = something
        # Or: [0:1] = bos, [1:193] = image, [193:241] = text
        # We'll try BOTH and pick whichever gives sharper image attention
        candidate_layouts = [
            ("layout_A: [0:192]=img, [192:240]=text", 0, 192, 192),
            ("layout_B: [1:193]=img, [193:241]=text", 1, 193, 193),
            ("layout_C: [0:192]=img, [193:241]=text", 0, 192, 193),
        ]

        # Pick the layout where text tokens' attention concentrates more on image tokens (entropy lower)
        best = None
        best_score = float("inf")
        for desc, img_lo, img_hi, txt_lo in candidate_layouts:
            text_idx = slice(txt_lo + text_start, txt_lo + text_end)
            img_idx = slice(img_lo, img_hi)
            att_block = avg[text_idx, img_idx]  # (n_real_text, N_IMG_TOKENS)
            if att_block.numel() == 0:
                continue
            row_sums = att_block.sum(dim=1)  # how much of text attention falls on image region
            score = -row_sums.mean().item()
            if score < best_score:
                best_score = score
                best = (desc, img_lo, img_hi, txt_lo, att_block.mean(dim=0))  # avg over text tokens → (N_IMG_TOKENS,)

        desc, img_lo, img_hi, txt_lo, att_over_img = best
        att_over_img = att_over_img.numpy()
        print(f"  best layout: {desc} (text→image attention mass = {-best_score:.4f})")

        # Split into 3 cameras and reshape to 8×8 grid
        cam_heatmaps = {}
        for ci, cam_key in enumerate(CAMERA_KEYS):
            start = ci * TOKENS_PER_CAMERA
            end = start + TOKENS_PER_CAMERA
            h = att_over_img[start:end]
            h = h.reshape(GRID, GRID)
            # normalize per camera for visibility
            cam_heatmaps[cam_key] = h
        attention_per_prompt[prompt] = cam_heatmaps

    # === Visualize: rows = prompts, cols = 3 cameras ===
    n_prompts = len(PROMPTS)
    n_cams = len(CAMERA_KEYS)
    fig, axes = plt.subplots(n_prompts, n_cams, figsize=(n_cams * 4.5, n_prompts * 3.2))
    for r, prompt in enumerate(PROMPTS):
        for c, cam_key in enumerate(CAMERA_KEYS):
            ax = axes[r, c] if n_prompts > 1 else axes[c]
            base = cam_imgs[cam_key]
            ax.imshow(base)
            if prompt in attention_per_prompt:
                heat = attention_per_prompt[prompt][cam_key]
                # upsample heatmap to image resolution
                heat_up = np.kron(heat, np.ones((base.shape[0] // GRID, base.shape[1] // GRID)))
                heat_up = heat_up[: base.shape[0], : base.shape[1]]
                # normalize 0-1 for display
                heat_norm = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-9)
                ax.imshow(heat_norm, cmap="jet", alpha=0.45)
            ax.set_title(f"{prompt!r}\n{CAMERA_ORDER[c]}", fontsize=8)
            ax.axis("off")
    plt.suptitle(f"Attention overlay: prompt tokens → image patches  (frame: ep 5, idx 400, original={sample.get('task')!r})", fontsize=11)
    plt.tight_layout()
    plt.savefig("/tmp/attention_overlay.png", dpi=110)
    plt.close()
    print("\nSaved: /tmp/attention_overlay.png")

    # === Also save raw heatmaps separately for clarity ===
    fig, axes = plt.subplots(n_prompts, n_cams, figsize=(n_cams * 3, n_prompts * 3))
    for r, prompt in enumerate(PROMPTS):
        for c, cam_key in enumerate(CAMERA_KEYS):
            ax = axes[r, c] if n_prompts > 1 else axes[c]
            if prompt in attention_per_prompt:
                heat = attention_per_prompt[prompt][cam_key]
                im = ax.imshow(heat, cmap="hot")
                plt.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title(f"{prompt.replace('give me ', '')}\n{cam_key.split('.')[-1]}", fontsize=8)
            ax.axis("off")
    plt.suptitle("Attention heatmaps (8×8 patch grid per camera)")
    plt.tight_layout()
    plt.savefig("/tmp/attention_heatmaps_raw.png", dpi=110)
    plt.close()
    print("Saved: /tmp/attention_heatmaps_raw.png")


if __name__ == "__main__":
    main()
