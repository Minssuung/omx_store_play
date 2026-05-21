"""v3: REAL grasp moment detection (first R_gripper close) + more test episodes.

For each test episode:
  - Find the first grasp frame (first time R_gripper closes below threshold)
  - GT grasp pose = action at that grasp frame
  - At a frame BEFORE the grasp (e.g., frame where all objects still visible),
    run inference with all 5 prompts → 5 predicted endpoints
  - Compare each predicted endpoint vs THIS episode's actual grasp pose
"""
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
TASK_TO_EPS = {
    "strawberry": list(range(0, 50)),
    "broccoli":   list(range(50, 100)),
    "grapes":     list(range(100, 150)),
    "kiwi":       list(range(150, 200)),
    "pineapple":  list(range(200, 250)),
}
OBJECTS = list(TASK_TO_EPS.keys())
N = len(OBJECTS)

N_TEST_PER_OBJ = 15        # 15 eps per object → 75 total
GRASP_GRIPPER_OPEN = 60    # observed open value
GRASP_THRESHOLD = 40       # below this = gripper closing (object grasped)
SKIP_INITIAL = 50          # skip initial frames (robot homing etc.)


def find_grasp_frame(actions):
    """Find first frame where R_gripper (idx 11) closes below threshold."""
    rg = actions[:, 11]
    L = len(rg)
    rg_smooth = np.convolve(rg, np.ones(7) / 7, mode="same")
    for i in range(SKIP_INITIAL, L):
        if rg_smooth[i] < GRASP_THRESHOLD:
            return i
    return None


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

# === Step 1: gather per-episode GT grasp poses ===
print(f"\nGathering GT grasp pose per episode (real grasp moment = first R_gripper close < {GRASP_THRESHOLD})...")
ep_grasp_info = {}  # ep_idx → {grasp_frame, grasp_pose}
for obj, all_eps in TASK_TO_EPS.items():
    chosen = all_eps[:N_TEST_PER_OBJ]
    for ep in chosen:
        ds = LeRobotDataset(DATASET_REPO, episodes=[ep])
        L = len(ds)
        acts = np.stack([ds[i]["action"].numpy() for i in range(L)])
        gf = find_grasp_frame(acts)
        if gf is None:
            print(f"  WARN ep {ep} ({obj}): no grasp detected")
            continue
        # Use a small window around grasp (more robust)
        win = acts[max(0, gf - 3):min(L, gf + 4)].mean(axis=0)
        ep_grasp_info[ep] = {"obj": obj, "grasp_frame": gf, "pose": win, "length": L}
    sample_grasps = [ep_grasp_info[e]["grasp_frame"] for e in chosen if e in ep_grasp_info]
    print(f"  {obj:<12}  {len(sample_grasps)} eps, grasp frame range: {min(sample_grasps)}~{max(sample_grasps)}, mean: {np.mean(sample_grasps):.0f}")

# === Step 2: inference at a frame BEFORE grasp (use earliest = frame 120, before any grasp) ===
TEST_FRAME = 120  # all objects visible, before any grasp typically
print(f"\nRunning inference at frame {TEST_FRAME} per episode...")
ep_predictions = {}  # ep_idx → {prompt_obj: predicted_endpoint (12,)}
ep_chunks = {}       # ep_idx → {prompt_obj: full chunk (50,12)}

for ep, info in ep_grasp_info.items():
    if TEST_FRAME >= info["grasp_frame"]:
        # Skip eps where grasp happens before our test frame
        continue
    ds = LeRobotDataset(DATASET_REPO, episodes=[ep])
    fi = min(TEST_FRAME, len(ds) - 51)
    sample = ds[fi]
    ep_predictions[ep] = {}
    ep_chunks[ep] = {}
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
        ep_chunks[ep][obj] = arr
        ep_predictions[ep][obj] = arr[-10:].mean(axis=0)
print(f"  inferred on {len(ep_predictions)} episodes")

# === Step 3: per-episode evaluation ===
# Approach A: for each test ep, compare each prompt's predicted endpoint
# to THIS episode's own grasp pose. nearest should be the actual task.
print("\n=== Evaluation A: endpoint nearest to OWN grasp pose ===")
correct_A = 0
per_obj_A = {o: [0, 0] for o in OBJECTS}  # [correct, total]
for ep, preds in ep_predictions.items():
    own_grasp = ep_grasp_info[ep]["pose"]
    actual = ep_grasp_info[ep]["obj"]
    dists = {obj: np.linalg.norm(preds[obj] - own_grasp) for obj in OBJECTS}
    nearest = min(dists, key=dists.get)
    is_correct = (nearest == actual)
    correct_A += int(is_correct)
    per_obj_A[actual][0] += int(is_correct)
    per_obj_A[actual][1] += 1
acc_A = correct_A / len(ep_predictions)
print(f"Accuracy A: {correct_A}/{len(ep_predictions)} = {acc_A*100:.1f}%   (random 20%)")
for obj, (c, t) in per_obj_A.items():
    print(f"  {obj:<12}  {c}/{t}  ({c/t*100 if t else 0:.0f}%)")

# Approach B: confusion matrix — actual vs nearest prompt
print("\n=== Evaluation B: confusion ===")
confusion = np.zeros((N, N), dtype=int)
for ep, preds in ep_predictions.items():
    actual = ep_grasp_info[ep]["obj"]
    own_grasp = ep_grasp_info[ep]["pose"]
    dists = {obj: np.linalg.norm(preds[obj] - own_grasp) for obj in OBJECTS}
    nearest = min(dists, key=dists.get)
    confusion[OBJECTS.index(actual), OBJECTS.index(nearest)] += 1

# Approach C: trajectory matching (like v2 but with real grasp frame)
# Compare predicted chunk to the actual future trajectory leading TO the grasp
print("\n=== Evaluation C: chunk vs actual trajectory leading to grasp ===")
correct_C = 0
per_obj_C = {o: [0, 0] for o in OBJECTS}
for ep, chunks in ep_chunks.items():
    ds = LeRobotDataset(DATASET_REPO, episodes=[ep])
    fi = min(TEST_FRAME, len(ds) - 51)
    actual = ep_grasp_info[ep]["obj"]
    actual_traj = np.stack([ds[fi + k]["action"].numpy() for k in range(50)])  # (50, 12)
    dists = {obj: np.linalg.norm(chunks[obj] - actual_traj) for obj in OBJECTS}
    nearest = min(dists, key=dists.get)
    correct_C += int(nearest == actual)
    per_obj_C[actual][0] += int(nearest == actual)
    per_obj_C[actual][1] += 1
acc_C = correct_C / len(ep_chunks)
print(f"Accuracy C: {correct_C}/{len(ep_chunks)} = {acc_C*100:.1f}%   (random 20%)")
for obj, (c, t) in per_obj_C.items():
    print(f"  {obj:<12}  {c}/{t}  ({c/t*100 if t else 0:.0f}%)")

# === Plots ===
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Confusion matrix
im = axes[0].imshow(confusion, cmap="Blues")
axes[0].set_xticks(range(N)); axes[0].set_yticks(range(N))
axes[0].set_xticklabels(OBJECTS, rotation=45)
axes[0].set_yticklabels(OBJECTS)
axes[0].set_xlabel("Nearest prompt (smallest L2 to grasp pose)")
axes[0].set_ylabel("Actual task")
for i in range(N):
    for j in range(N):
        axes[0].text(j, i, str(confusion[i, j]), ha="center", va="center",
                     color="w" if confusion[i, j] > confusion.max() * 0.5 else "k", fontsize=11)
plt.colorbar(im, ax=axes[0])
axes[0].set_title(f"Confusion (Evaluation A: endpoint vs grasp pose)\nAccuracy: {correct_A}/{len(ep_predictions)} = {acc_A*100:.0f}%")

# Per-object bars
xs = np.arange(N)
vals_A = [per_obj_A[o][0] / per_obj_A[o][1] * 100 if per_obj_A[o][1] else 0 for o in OBJECTS]
vals_C = [per_obj_C[o][0] / per_obj_C[o][1] * 100 if per_obj_C[o][1] else 0 for o in OBJECTS]
axes[1].bar(xs - 0.2, vals_A, 0.4, label="A: endpoint → grasp pose")
axes[1].bar(xs + 0.2, vals_C, 0.4, label="C: chunk → trajectory")
axes[1].axhline(20, color="r", linestyle="--", label="random (20%)")
axes[1].set_xticks(xs); axes[1].set_xticklabels(OBJECTS, rotation=45)
axes[1].set_ylabel("Accuracy %")
axes[1].set_title("Per-object accuracy")
axes[1].legend()
axes[1].set_ylim(0, 100)

plt.tight_layout()
plt.savefig("/tmp/grounding_v3.png", dpi=110)
plt.close()
print("\nSaved: /tmp/grounding_v3.png")
