"""Validate grounding: does each prompt's predicted action chunk endpoint
   match that object's true grasp pose (averaged from training data)?"""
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

# episode → task mapping (sequential block per task, 50 eps each, confirmed earlier)
TASK_TO_EPS = {
    "strawberry": list(range(0, 50)),
    "broccoli":   list(range(50, 100)),
    "grapes":     list(range(100, 150)),
    "kiwi":       list(range(150, 200)),
    "pineapple":  list(range(200, 250)),
}
OBJECTS = list(TASK_TO_EPS.keys())

N_GT_EPS = 12              # episodes per object to build GT grasp pose
N_GRASP_FRAMES = 20        # last N frames of episode = grasp pose
N_TEST_FRAMES = 8          # how many test frames (1 per episode) to average over
TEST_FRAME_IDX = 120       # frame where all objects visible
TEST_EPS = [0, 10, 60, 110, 160, 210, 30, 230]  # diverse episodes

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

# === Step 1: build GT grasp pose per object ===
print(f"\nBuilding GT grasp pose ({N_GT_EPS} eps × last {N_GRASP_FRAMES} frames per object)...")
gt_grasp = {}
for obj, eps in TASK_TO_EPS.items():
    chosen = eps[:N_GT_EPS]
    poses = []
    for ep in chosen:
        ds = LeRobotDataset(DATASET_REPO, episodes=[ep])
        L = len(ds)
        for fi in range(max(0, L - N_GRASP_FRAMES), L):
            poses.append(ds[fi]["action"].numpy())
    arr = np.stack(poses)  # (N_GT_EPS * N_GRASP_FRAMES, 12)
    gt_grasp[obj] = arr.mean(axis=0)
    print(f"  GT[{obj}]: mean joints = [{', '.join(f'{x:+.2f}' for x in gt_grasp[obj])}]")

# === Step 2: predict endpoint per prompt at multiple test frames ===
print(f"\nTesting at {len(TEST_EPS)} different episodes (frame {TEST_FRAME_IDX} each)...")
all_predictions = {}   # {ep_idx: {prompt_obj: endpoint (12,)}}
ep_actual_task = {}    # {ep_idx: actual task name}

for ep_idx in TEST_EPS:
    ds = LeRobotDataset(DATASET_REPO, episodes=[ep_idx])
    fi = min(TEST_FRAME_IDX, len(ds) - 1)
    sample = ds[fi]
    ep_actual_task[ep_idx] = sample.get("task", "?").replace("give me ", "").strip()
    all_predictions[ep_idx] = {}
    for obj in OBJECTS:
        batch = {k: v for k, v in sample.items() if k != "action"}
        batch["task"] = f"give me {obj}"
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(batch)
            chunk = policy.predict_action_chunk(processed)
            chunk = postprocessor(chunk)
        arr = chunk.cpu().numpy()
        if arr.ndim == 3:
            arr = arr.squeeze(0)
        all_predictions[ep_idx][obj] = arr[-10:].mean(axis=0)  # last 10 steps as endpoint
    print(f"  ep {ep_idx} (actual: {ep_actual_task[ep_idx]:<11}): done")

# === Step 3: distance matrices and grounding accuracy ===
n = len(OBJECTS)

# Per-frame distance matrix
print("\n=== Per-frame analysis ===")
correct_total = 0
trials = 0
for ep_idx in TEST_EPS:
    dist = np.zeros((n, n))
    for i, p in enumerate(OBJECTS):     # row = prompt object
        for j, q in enumerate(OBJECTS): # col = GT object
            dist[i, j] = np.linalg.norm(all_predictions[ep_idx][p] - gt_grasp[q])
    # Check: for each prompt, is its own GT the nearest?
    row_argmin = np.argmin(dist, axis=1)
    correct_in_frame = sum(1 for i in range(n) if row_argmin[i] == i)
    correct_total += correct_in_frame
    trials += n
    print(f"  ep {ep_idx} (actual={ep_actual_task[ep_idx]:<11}): {correct_in_frame}/{n} prompts → correct nearest GT")
    print(f"    row_argmin: {[OBJECTS[k] for k in row_argmin]} (correct order: {OBJECTS})")

acc = correct_total / trials
print(f"\n=== Overall grounding accuracy: {correct_total}/{trials} = {acc*100:.1f}% ===")
print("(Random baseline: 1/5 = 20%)")

# Average distance matrix
print("\n=== Average distance matrix (predicted endpoint → GT grasp pose) ===")
avg_dist = np.zeros((n, n))
for ep_idx in TEST_EPS:
    for i, p in enumerate(OBJECTS):
        for j, q in enumerate(OBJECTS):
            avg_dist[i, j] += np.linalg.norm(all_predictions[ep_idx][p] - gt_grasp[q])
avg_dist /= len(TEST_EPS)

print(f"{'prompt\\GT':<12}", end="")
for o in OBJECTS:
    print(f"{o:>11}", end="")
print()
for i, p in enumerate(OBJECTS):
    print(f"{p:<12}", end="")
    for j in range(n):
        marker = "*" if j == np.argmin(avg_dist[i]) else " "
        print(f"{avg_dist[i,j]:>10.3f}{marker}", end="")
    print()
print("(* = predicted is nearest to this GT; diagonal '*' = correct grounding)")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
im = axes[0].imshow(avg_dist, cmap="viridis")
axes[0].set_xticks(range(n)); axes[0].set_yticks(range(n))
axes[0].set_xticklabels(OBJECTS, rotation=45)
axes[0].set_yticklabels(OBJECTS)
axes[0].set_xlabel("GT grasp pose (target object)")
axes[0].set_ylabel("Predicted endpoint (prompt object)")
for i in range(n):
    for j in range(n):
        is_min = (j == np.argmin(avg_dist[i]))
        is_diag = (i == j)
        if is_diag and is_min:
            txt = f"{avg_dist[i,j]:.2f}✓"
            col = "lime"
        elif is_diag:
            txt = f"{avg_dist[i,j]:.2f}✗"
            col = "red"
        elif is_min:
            txt = f"{avg_dist[i,j]:.2f}*"
            col = "yellow"
        else:
            txt = f"{avg_dist[i,j]:.2f}"
            col = "w" if avg_dist[i,j] < avg_dist.max() * 0.6 else "k"
        axes[0].text(j, i, txt, ha="center", va="center", color=col, fontsize=9, fontweight="bold")
plt.colorbar(im, ax=axes[0], label="L2 distance (joint space)")
axes[0].set_title(f"Avg distance: predicted endpoint vs GT grasp pose\nGrounding accuracy: {correct_total}/{trials} = {acc*100:.0f}%")

# Bar chart: per-prompt correct count
per_prompt_correct = {p: 0 for p in OBJECTS}
for ep_idx in TEST_EPS:
    dist = np.zeros((n, n))
    for i, p in enumerate(OBJECTS):
        for j, q in enumerate(OBJECTS):
            dist[i, j] = np.linalg.norm(all_predictions[ep_idx][p] - gt_grasp[q])
    for i, p in enumerate(OBJECTS):
        if np.argmin(dist[i]) == i:
            per_prompt_correct[p] += 1
axes[1].bar(range(n), [per_prompt_correct[p] for p in OBJECTS], color="steelblue")
axes[1].set_xticks(range(n)); axes[1].set_xticklabels(OBJECTS, rotation=45)
axes[1].set_ylabel(f"Correct frames (out of {len(TEST_EPS)})")
axes[1].axhline(y=len(TEST_EPS) * 0.2, color="r", linestyle="--", label="random baseline (20%)")
axes[1].axhline(y=len(TEST_EPS), color="g", linestyle="--", label="perfect")
axes[1].set_title("Per-prompt grounding accuracy")
axes[1].legend()
plt.tight_layout()
plt.savefig("/tmp/grounding_validation.png", dpi=110)
plt.close()
print("\nSaved: /tmp/grounding_validation.png")
