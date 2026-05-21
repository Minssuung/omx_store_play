"""Expert cross-attention visualization: action queries → VLM image tokens."""
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    "give me banana",
]
VLM_SEQ_LEN = 241
IMG_LO, IMG_HI = 1, 193           # layout_B from previous probe
TOKENS_PER_CAMERA = 64
GRID = 8
CAMERA_KEYS = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]
CAMERA_LABELS = ["top", "wrist_left", "wrist_right"]

# Capture expert→VLM cross-attention: q_len=50 (action chunk), k_len contains 241 VLM tokens
expert_cross_probs = []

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

    # Expert cross-attention: q_len=50, k_len contains VLM tokens
    if probs.shape[2] == 50 and probs.shape[3] >= VLM_SEQ_LEN:
        # take attention from action queries to first VLM_SEQ_LEN keys (= VLM tokens)
        # shape: (n_heads, 50, k_len) → trim to (n_heads, 50, 241)
        expert_cross_probs.append(probs.detach().cpu().float()[0, :, :, :VLM_SEQ_LEN])

    probs = probs.to(v_exp.dtype)
    att_output = torch.matmul(probs, v_exp.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(batch_size, -1, num_kv * grp * head_dim)
    return att_output

SmolVLMWithExpertModel.eager_attention_forward = patched


def deproject_image(img):
    arr = img.detach().cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    return np.clip(arr * 255, 0, 255).astype(np.uint8)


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

    ds = LeRobotDataset(DATASET_REPO, episodes=[5])
    sample = ds[400]
    print(f"Frame: ep 5, idx 400, original task = {sample.get('task')!r}")
    cam_imgs = {k: deproject_image(sample[k]) for k in CAMERA_KEYS}

    attention_per_prompt = {}
    summary_stats = {}

    for prompt in PROMPTS:
        expert_cross_probs.clear()
        batch = {k: v for k, v in sample.items() if k != "action"}
        batch["task"] = prompt
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(batch)
            _ = policy.predict_action_chunk(processed)

        n = len(expert_cross_probs)
        print(f"\n=== {prompt!r} === captured {n} expert→VLM cross-attn calls")
        if not expert_cross_probs:
            print("  WARN: nothing captured")
            continue

        # Use last few cross-attn calls (later flow-matching steps, more refined)
        # Each: (n_heads, 50, 241)
        last = torch.stack(expert_cross_probs[-16:])   # roughly last layer set
        # Average over (layers, heads, 50 action steps) → (241,)
        avg_per_key = last.mean(dim=(0, 1, 2))  # (241,)
        img_att = avg_per_key[IMG_LO:IMG_HI].numpy()   # (192,)
        text_att_mass = avg_per_key[IMG_HI:].sum().item()
        img_att_mass = img_att.sum()
        summary_stats[prompt] = {
            "img_mass": img_att_mass,
            "text_mass": text_att_mass,
            "img_max": float(img_att.max()),
            "img_min": float(img_att.min()),
        }
        print(f"  attention mass — image: {img_att_mass:.4f}, text: {text_att_mass:.4f}")
        print(f"  image patch range: min={img_att.min():.5f}, max={img_att.max():.5f}, ratio={img_att.max()/(img_att.min()+1e-9):.1f}")

        # Split per camera, reshape
        cam_heatmaps = {}
        for ci, cam_key in enumerate(CAMERA_KEYS):
            start = ci * TOKENS_PER_CAMERA
            end = start + TOKENS_PER_CAMERA
            h = img_att[start:end].reshape(GRID, GRID)
            cam_heatmaps[cam_key] = h
        attention_per_prompt[prompt] = cam_heatmaps

    # === Plot 1: Overlay ===
    n_prompts = len(PROMPTS)
    fig, axes = plt.subplots(n_prompts, 3, figsize=(13.5, n_prompts * 3.0))
    for r, prompt in enumerate(PROMPTS):
        for c, cam_key in enumerate(CAMERA_KEYS):
            ax = axes[r, c]
            base = cam_imgs[cam_key]
            ax.imshow(base)
            if prompt in attention_per_prompt:
                heat = attention_per_prompt[prompt][cam_key]
                heat_up = np.kron(heat, np.ones((base.shape[0] // GRID, base.shape[1] // GRID)))
                heat_up = heat_up[: base.shape[0], : base.shape[1]]
                heat_norm = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-9)
                ax.imshow(heat_norm, cmap="jet", alpha=0.45)
            tag = " (OOD)" if prompt == "give me banana" else ""
            ax.set_title(f"{prompt.replace('give me ', '')}{tag}  |  {CAMERA_LABELS[c]}", fontsize=9)
            ax.axis("off")
    plt.suptitle("Expert cross-attention overlay: action queries → image patches", fontsize=12)
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_overlay.png", dpi=110)
    plt.close()
    print("\nSaved: /tmp/expert_attn_overlay.png")

    # === Plot 2: Raw heatmaps ===
    fig, axes = plt.subplots(n_prompts, 3, figsize=(9.5, n_prompts * 2.7))
    for r, prompt in enumerate(PROMPTS):
        for c, cam_key in enumerate(CAMERA_KEYS):
            ax = axes[r, c]
            if prompt in attention_per_prompt:
                heat = attention_per_prompt[prompt][cam_key]
                im = ax.imshow(heat, cmap="hot")
                plt.colorbar(im, ax=ax, fraction=0.046)
            tag = " (OOD)" if prompt == "give me banana" else ""
            ax.set_title(f"{prompt.replace('give me ', '')}{tag}  |  {CAMERA_LABELS[c]}", fontsize=8)
            ax.axis("off")
    plt.suptitle("Expert cross-attention raw heatmaps (8×8 per camera)")
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_heatmaps_raw.png", dpi=110)
    plt.close()
    print("Saved: /tmp/expert_attn_heatmaps_raw.png")

    # === Cross-prompt similarity: do heatmaps differ between prompts? ===
    prompts_list = list(attention_per_prompt.keys())
    n = len(prompts_list)
    cam_corr = {cam: np.zeros((n, n)) for cam in CAMERA_KEYS}
    for cam in CAMERA_KEYS:
        for i, p1 in enumerate(prompts_list):
            for j, p2 in enumerate(prompts_list):
                a = attention_per_prompt[p1][cam].flatten()
                b = attention_per_prompt[p2][cam].flatten()
                cam_corr[cam][i, j] = np.corrcoef(a, b)[0, 1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    short = [p.replace("give me ", "") for p in prompts_list]
    for c, cam_key in enumerate(CAMERA_KEYS):
        ax = axes[c]
        im = ax.imshow(cam_corr[cam_key], vmin=0, vmax=1, cmap="RdYlGn")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(short, rotation=45, fontsize=8)
        ax.set_yticklabels(short, fontsize=8)
        ax.set_title(f"Pearson corr — {CAMERA_LABELS[c]}")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cam_corr[cam_key][i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="k" if cam_corr[cam_key][i, j] > 0.5 else "w")
        plt.colorbar(im, ax=ax)
    plt.suptitle("Cross-prompt heatmap similarity (1.0 = identical)")
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_correlation.png", dpi=110)
    plt.close()
    print("Saved: /tmp/expert_attn_correlation.png")

    print("\n=== Summary stats per prompt ===")
    for p, s in summary_stats.items():
        print(f"  {p!r:<32}  img_mass={s['img_mass']:.4f}  text_mass={s['text_mass']:.4f}  img_max/min ratio = {s['img_max']/(s['img_min']+1e-9):.1f}")


if __name__ == "__main__":
    main()
