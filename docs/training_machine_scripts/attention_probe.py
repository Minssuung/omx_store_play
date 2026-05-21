"""Probe SmolVLA attention shapes before building the full visualization."""
import torch
import torch.nn as nn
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

captured = []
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
    captured.append({"q_len": probs.shape[2], "k_len": probs.shape[3], "n_heads": probs.shape[1]})
    probs = probs.to(v_exp.dtype)
    att_output = torch.matmul(probs, v_exp.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(batch_size, -1, num_kv * grp * head_dim)
    return att_output

SmolVLMWithExpertModel.eager_attention_forward = patched

device = "cuda"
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
print(f"Original task: {sample.get('task')!r}")
batch = {k: v for k, v in sample.items() if k != "action"}
batch["task"] = "give me strawberry"
policy.reset()
with torch.no_grad():
    processed = preprocessor(batch)
    print(f"Tokenizer keys in processed: lang_tokens={processed.get('observation.language_tokens', None).shape if 'observation.language_tokens' in processed else 'N/A'}")
    _ = policy.predict_action_chunk(processed)

print(f"\n# of attention captures: {len(captured)}")
for i, c in enumerate(captured[:5]):
    print(f"  Layer {i}: q_len={c['q_len']}, k_len={c['k_len']}, n_heads={c['n_heads']}")
print(f"  ...")
for i, c in enumerate(captured[-3:]):
    print(f"  Layer (last-{2-i}): q_len={c['q_len']}, k_len={c['k_len']}, n_heads={c['n_heads']}")

# Tokenizer info
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
print(f"\nTokenizer test for 'give me strawberry\\n':")
enc = tok("give me strawberry\n", return_tensors="pt", padding="max_length", max_length=48, truncation=True)
print(f"  input_ids shape: {enc.input_ids.shape}")
print(f"  non-pad token count: {(enc.attention_mask[0] == 1).sum().item()}")
print(f"  tokens (decoded): {tok.convert_ids_to_tokens(enc.input_ids[0][:10])}...")
