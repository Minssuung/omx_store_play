"""Expert cross-attention on a frame where ALL 5 objects are visible (ep 0, frame 120)."""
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
PROMPTS_TRAINED = [
    "give me strawberry",
    "give me broccoli",
    "give me grapes",
    "give me kiwi",
    "give me pineapple",
]
PROMPTS_OOD = [
    "give me banana",
    "give me apple",
    "give me carrot",
]
ALL_PROMPTS = PROMPTS_TRAINED + PROMPTS_OOD
EP, FRAME = 0, 120  # all objects visible on wrist_right + top

VLM_SEQ_LEN = 241
IMG_LO, IMG_HI = 1, 193
TOKENS_PER_CAMERA = 64
GRID = 8
CAMERA_KEYS = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]
CAMERA_LABELS = ["top", "wrist_left", "wrist_right"]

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
    if probs.shape[2] == 50 and probs.shape[3] >= VLM_SEQ_LEN:
        expert_cross_probs.append(probs.detach().cpu().float()[0, :, :, :VLM_SEQ_LEN])
    probs = probs.to(v_exp.dtype)
    att_output = torch.matmul(probs, v_exp.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(batch_size, -1, num_kv * grp * head_dim)
    return att_output

SmolVLMWithExpertModel.eager_attention_forward = patched


def deproject(img):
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

    ds = LeRobotDataset(DATASET_REPO, episodes=[EP])
    sample = ds[FRAME]
    print(f"Frame: ep {EP}, idx {FRAME}, original task = {sample.get('task')!r}")
    cam_imgs = {k: deproject(sample[k]) for k in CAMERA_KEYS}

    attention_per_prompt = {}
    for prompt in ALL_PROMPTS:
        expert_cross_probs.clear()
        batch = {k: v for k, v in sample.items() if k != "action"}
        batch["task"] = prompt
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(batch)
            _ = policy.predict_action_chunk(processed)

        n = len(expert_cross_probs)
        last = torch.stack(expert_cross_probs[-16:])
        avg_per_key = last.mean(dim=(0, 1, 2))
        img_att = avg_per_key[IMG_LO:IMG_HI].numpy()
        print(f"  {prompt!r:<28}  img_max={img_att.max():.4f}, min={img_att.min():.5f}, ratio={img_att.max()/(img_att.min()+1e-9):.0f}")
        cam_heatmaps = {}
        for ci, cam_key in enumerate(CAMERA_KEYS):
            start = ci * TOKENS_PER_CAMERA
            end = start + TOKENS_PER_CAMERA
            h = img_att[start:end].reshape(GRID, GRID)
            cam_heatmaps[cam_key] = h
        attention_per_prompt[prompt] = cam_heatmaps

    # === Overlay (rows = prompts, cols = 3 cameras) ===
    n_prompts = len(ALL_PROMPTS)
    fig, axes = plt.subplots(n_prompts, 3, figsize=(13.5, n_prompts * 3))
    for r, prompt in enumerate(ALL_PROMPTS):
        for c, cam_key in enumerate(CAMERA_KEYS):
            ax = axes[r, c]
            base = cam_imgs[cam_key]
            ax.imshow(base)
            heat = attention_per_prompt[prompt][cam_key]
            heat_up = np.kron(heat, np.ones((base.shape[0] // GRID, base.shape[1] // GRID)))
            heat_up = heat_up[: base.shape[0], : base.shape[1]]
            heat_norm = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-9)
            ax.imshow(heat_norm, cmap="jet", alpha=0.5)
            tag = " (OOD)" if prompt in PROMPTS_OOD else ""
            ax.set_title(f"{prompt.replace('give me ', '')}{tag}  |  {CAMERA_LABELS[c]}", fontsize=9)
            ax.axis("off")
    plt.suptitle(f"Cross-attention overlay (ep {EP}, frame {FRAME} — all 5 objects visible)", fontsize=12)
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_all_visible_overlay.png", dpi=110)
    plt.close()
    print("\nSaved: /tmp/expert_attn_all_visible_overlay.png")

    # === Correlation matrix per camera ===
    n = len(ALL_PROMPTS)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    short = [p.replace("give me ", "") + (" *" if p in PROMPTS_OOD else "") for p in ALL_PROMPTS]
    for c, cam_key in enumerate(CAMERA_KEYS):
        cm = np.zeros((n, n))
        for i, p1 in enumerate(ALL_PROMPTS):
            for j, p2 in enumerate(ALL_PROMPTS):
                a = attention_per_prompt[p1][cam_key].flatten()
                b = attention_per_prompt[p2][cam_key].flatten()
                cm[i, j] = np.corrcoef(a, b)[0, 1]
        ax = axes[c]
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="RdYlGn")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(short, rotation=45, fontsize=8)
        ax.set_yticklabels(short, fontsize=8)
        ax.set_title(f"Pearson corr — {CAMERA_LABELS[c]}")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="k" if cm[i, j] > 0.5 else "w")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.suptitle(f"Cross-prompt attention similarity (1.0=identical)  — all objects visible (ep {EP} frame {FRAME})")
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_all_visible_corr.png", dpi=110)
    plt.close()
    print("Saved: /tmp/expert_attn_all_visible_corr.png")

    # === Wrist-right zoom: most informative camera since it shows tray ===
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, prompt in enumerate(ALL_PROMPTS[:8]):
        ax = axes[i]
        base = cam_imgs["observation.images.wrist_right"]
        ax.imshow(base)
        heat = attention_per_prompt[prompt]["observation.images.wrist_right"]
        heat_up = np.kron(heat, np.ones((base.shape[0] // GRID, base.shape[1] // GRID)))
        heat_up = heat_up[: base.shape[0], : base.shape[1]]
        heat_norm = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-9)
        ax.imshow(heat_norm, cmap="jet", alpha=0.55)
        tag = " (OOD)" if prompt in PROMPTS_OOD else ""
        ax.set_title(f"{prompt.replace('give me ', '')}{tag}", fontsize=11)
        ax.axis("off")
    plt.suptitle(f"wrist_right cross-attention — all 5 objects visible (ep {EP} frame {FRAME})")
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_wright_zoom.png", dpi=110)
    plt.close()
    print("Saved: /tmp/expert_attn_wright_zoom.png")

    # === top zoom ===
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, prompt in enumerate(ALL_PROMPTS[:8]):
        ax = axes[i]
        base = cam_imgs["observation.images.top"]
        ax.imshow(base)
        heat = attention_per_prompt[prompt]["observation.images.top"]
        heat_up = np.kron(heat, np.ones((base.shape[0] // GRID, base.shape[1] // GRID)))
        heat_up = heat_up[: base.shape[0], : base.shape[1]]
        heat_norm = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-9)
        ax.imshow(heat_norm, cmap="jet", alpha=0.55)
        tag = " (OOD)" if prompt in PROMPTS_OOD else ""
        ax.set_title(f"{prompt.replace('give me ', '')}{tag}", fontsize=11)
        ax.axis("off")
    plt.suptitle(f"top cross-attention — all 5 objects visible (ep {EP} frame {FRAME})")
    plt.tight_layout()
    plt.savefig("/tmp/expert_attn_top_zoom.png", dpi=110)
    plt.close()
    print("Saved: /tmp/expert_attn_top_zoom.png")


if __name__ == "__main__":
    main()
