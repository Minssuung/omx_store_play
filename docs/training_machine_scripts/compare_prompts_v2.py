"""Extended prompt comparison: multiple frames, right hand only, OOD prompts."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

POLICY_REPO = "minssuung/store_play_smolvla_en"
DATASET_REPO = "minssuung/store_play_v1_en"
RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist_left": "observation.images.camera2",
    "observation.images.wrist_right": "observation.images.camera3",
}

TRAINED = [
    "give me strawberry",
    "give me broccoli",
    "give me grapes",
    "give me kiwi",
    "give me pineapple",
]
OOD = [
    "give me banana",
    "give me apple",
    "give me orange",
    "give me carrot",
    "give me water",
]
ALL_PROMPTS = TRAINED + OOD

# 1 episode per trained task, sampled at a mid-frame
FRAMES = [
    ("strawberry", 5, 400),
    ("broccoli",   60, 400),
    ("grapes",    110, 400),
    ("kiwi",      160, 400),
    ("pineapple", 210, 400),
]

# Joint indices: action dim 12 = [left 0-5, right 6-11]
# Names per info.json: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
RIGHT_JOINT_NAMES = ["R_shoulder_pan", "R_shoulder_lift", "R_elbow_flex",
                     "R_wrist_flex", "R_wrist_roll", "R_gripper"]
RIGHT_IDX = list(range(6, 12))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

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

    # Get one sample per task type; we need to load episodes carefully
    all_results = {}  # {frame_label: {prompt: (50, 12) array}}
    all_samples = {}  # for reference

    for label, ep_idx, frame_offset in FRAMES:
        print(f"\n--- Loading ep {ep_idx} ({label}), frame offset {frame_offset} ---")
        ds = LeRobotDataset(DATASET_REPO, episodes=[ep_idx])
        # Adjust offset if episode shorter
        idx = min(frame_offset, len(ds) - 1)
        sample = ds[idx]
        all_samples[label] = {
            "ep": ep_idx,
            "frame": idx,
            "original_task": sample.get("task"),
        }
        print(f"  original task: {sample.get('task')!r}, total frames: {len(ds)}")

        all_results[label] = {}
        for prompt in ALL_PROMPTS:
            batch = {k: v for k, v in sample.items() if k != "action"}
            batch["task"] = prompt
            policy.reset()
            with torch.no_grad():
                processed = preprocessor(batch)
                chunk = policy.predict_action_chunk(processed)
                chunk = postprocessor(chunk)
            arr = chunk.cpu().numpy()
            if arr.ndim == 3:
                arr = arr.squeeze(0)
            all_results[label][prompt] = arr

    # === Plot 1: Right-hand joint trajectories — one figure per frame ===
    for label, _, _ in FRAMES:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        for jj, jname in enumerate(RIGHT_JOINT_NAMES):
            ax = axes[jj]
            for prompt in TRAINED:
                ax.plot(all_results[label][prompt][:, RIGHT_IDX[jj]],
                        label=prompt.replace("give me ", ""), linewidth=2)
            for prompt in OOD:
                ax.plot(all_results[label][prompt][:, RIGHT_IDX[jj]],
                        label=prompt.replace("give me ", "") + " (OOD)",
                        linewidth=1.5, linestyle="--", alpha=0.7)
            ax.set_title(jname)
            ax.set_xlabel("step")
            ax.set_ylabel("position")
            ax.grid(True, alpha=0.3)
            if jj == 0:
                ax.legend(loc="best", fontsize=7)
        s = all_samples[label]
        plt.suptitle(f"Right-hand action chunk — {label} (ep {s['ep']}, frame {s['frame']}, original task: {s['original_task']!r})")
        plt.tight_layout()
        fname = f"/tmp/prompt_right_{label}.png"
        plt.savefig(fname, dpi=100)
        plt.close()
        print(f"Saved: {fname}")

    # === Plot 2: Distance matrices for each frame ===
    fig, axes = plt.subplots(1, 5, figsize=(28, 6))
    n = len(ALL_PROMPTS)
    short = [p.replace("give me ", "") + (" *" if p in OOD else "") for p in ALL_PROMPTS]
    for ax_idx, (label, _, _) in enumerate(FRAMES):
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                dist[i, j] = np.linalg.norm(all_results[label][ALL_PROMPTS[i]]
                                             - all_results[label][ALL_PROMPTS[j]])
        ax = axes[ax_idx]
        im = ax.imshow(dist, cmap="viridis", vmin=0)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(short, rotation=90, fontsize=7)
        ax.set_yticklabels(short, fontsize=7)
        ax.set_title(f"frame: {label}")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{dist[i,j]:.0f}", ha="center", va="center",
                        color="w" if dist[i, j] < dist.max() * 0.6 else "k",
                        fontsize=6)
    plt.suptitle("Action chunk L2 distance per frame  (* = OOD prompt, not in training)")
    plt.tight_layout()
    plt.savefig("/tmp/prompt_distances_per_frame.png", dpi=100)
    plt.close()
    print("Saved: /tmp/prompt_distances_per_frame.png")

    # === OOD analysis: for each OOD prompt, find nearest trained prompt ===
    print("\n=== OOD analysis: nearest trained prompt per frame ===")
    print(f"{'frame':<12} {'OOD prompt':<22} {'nearest trained':<14} {'L2':<8}  {'(2nd nearest, L2)'}")
    for label, _, _ in FRAMES:
        for ood in OOD:
            ood_short = ood.replace("give me ", "")
            dists = []
            for t in TRAINED:
                d = np.linalg.norm(all_results[label][ood] - all_results[label][t])
                dists.append((t.replace("give me ", ""), d))
            dists.sort(key=lambda x: x[1])
            print(f"{label:<12} {ood_short:<22} {dists[0][0]:<14} {dists[0][1]:<8.2f}  ({dists[1][0]}, {dists[1][1]:.2f})")

    # === Summary statistics ===
    print("\n=== Statistics summary per frame ===")
    print(f"{'frame':<12} {'mean L2 (TRAINED vs TRAINED)':<32} {'mean L2 (OOD vs TRAINED)':<28}  {'mean L2 (OOD vs OOD)':<22}")
    for label, _, _ in FRAMES:
        tt = []
        ot = []
        oo = []
        for i, p1 in enumerate(ALL_PROMPTS):
            for j, p2 in enumerate(ALL_PROMPTS):
                if i >= j:
                    continue
                d = np.linalg.norm(all_results[label][p1] - all_results[label][p2])
                if p1 in TRAINED and p2 in TRAINED:
                    tt.append(d)
                elif (p1 in OOD and p2 in TRAINED) or (p1 in TRAINED and p2 in OOD):
                    ot.append(d)
                else:
                    oo.append(d)
        print(f"{label:<12} {np.mean(tt):<32.2f} {np.mean(ot):<28.2f}  {np.mean(oo):<22.2f}")


if __name__ == "__main__":
    main()
