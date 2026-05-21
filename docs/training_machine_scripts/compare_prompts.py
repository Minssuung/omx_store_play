"""Compare predicted action chunks for the same visual+state but different prompts."""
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
PROMPTS = [
    "give me strawberry",
    "give me broccoli",
    "give me grapes",
    "give me kiwi",
    "give me pineapple",
]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading policy...")
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).to(device).eval()

    print("Loading processors...")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=POLICY_REPO,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
        },
    )

    print("Loading one sample from dataset...")
    dataset = LeRobotDataset(DATASET_REPO, episodes=[0])
    sample = dataset[100]
    print(f"Sample keys: {list(sample.keys())}")
    print(f"Original task: {sample.get('task')!r}")

    results = {}
    for prompt in PROMPTS:
        batch = {k: v for k, v in sample.items() if k != "action"}
        batch["task"] = prompt
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(batch)
            action_chunk = policy.predict_action_chunk(processed)
            action_chunk = postprocessor(action_chunk)
        arr = action_chunk.cpu().numpy()
        if arr.ndim == 3:
            arr = arr.squeeze(0)
        results[prompt] = arr
        print(f"  {prompt}: chunk shape {arr.shape}")

    short = [p.replace("give me ", "") for p in PROMPTS]
    n = len(PROMPTS)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = np.linalg.norm(results[PROMPTS[i]] - results[PROMPTS[j]])

    # distance matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(dist, cmap="viridis")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(short, rotation=45); ax.set_yticklabels(short)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{dist[i,j]:.2f}", ha="center", va="center",
                    color="w" if dist[i, j] < dist.max() * 0.6 else "k")
    plt.colorbar(im, ax=ax, label="L2 distance")
    plt.title("Action chunk distance between prompts\n(same visual+state input)")
    plt.tight_layout()
    plt.savefig("/tmp/prompt_action_distance.png", dpi=100)
    print("Saved: /tmp/prompt_action_distance.png")

    # per-joint trajectories
    action_dim = next(iter(results.values())).shape[1]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    joint_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5"]
    for j in range(min(6, action_dim)):
        ax = axes[j]
        for p in PROMPTS:
            ax.plot(results[p][:, j], label=p.replace("give me ", ""))
        ax.set_title(joint_names[j]); ax.set_xlabel("step"); ax.set_ylabel("position")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc="best", fontsize=8)
    plt.suptitle(f"Action chunk per joint (original task: {sample.get('task')!r})")
    plt.tight_layout()
    plt.savefig("/tmp/prompt_action_trajectory.png", dpi=100)
    print("Saved: /tmp/prompt_action_trajectory.png")

    print("\n=== Distance matrix (L2) ===")
    print(f"{'':<12}", end="")
    for p in short:
        print(f"{p:>11}", end="")
    print()
    for i, p1 in enumerate(short):
        print(f"{p1:<12}", end="")
        for j in range(n):
            print(f"{dist[i,j]:>11.3f}", end="")
        print()

    off_diag = dist[~np.eye(n, dtype=bool)]
    print(f"\nMean L2 between different prompts: {off_diag.mean():.3f}")
    print(f"Max: {off_diag.max():.3f}, Min: {off_diag.min():.3f}")
    norms = [np.linalg.norm(r) for r in results.values()]
    print(f"Action chunk norm range: {min(norms):.3f} - {max(norms):.3f}")

if __name__ == "__main__":
    main()
