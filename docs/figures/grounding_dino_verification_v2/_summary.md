# Grounding-DINO Step 0 검증 v2 (객체별 inference)

- model: `IDEA-Research/grounding-dino-tiny`
- box_threshold=0.2, text_threshold=0.15
- text prompt 형식: `"a <item>."` (객체당 1번 inference)

## target 객체 max confidence
| target | camera | ep | frame | strawberry max | broccoli max | grape max | kiwi max | pineapple max |
|---|---|---|---|---|---|---|---|---|
| strawberry | top | 0 | 54/1083 | **0.78** | 0.51 | 0.50 | 0.48 | 0.85 |
| strawberry | wrist_left | 0 | 54/1083 | **0.38** | 0.35 | 0.51 | 0.37 | 0.50 |
| strawberry | wrist_right | 0 | 54/1083 | **0.44** | 0.50 | 0.49 | 0.33 | 0.28 |
| strawberry | top | 0 | 541/1083 | **0.51** | 0.44 | 0.35 | 0.48 | 0.90 |
| strawberry | wrist_left | 0 | 541/1083 | **0.35** | 0.32 | 0.20 | 0.23 | 0.45 |
| strawberry | wrist_right | 0 | 541/1083 | **0.87** | 0.57 | 0.76 | 0.44 | 0.66 |
| broccoli | top | 50 | 57/1156 | 0.50 | **0.42** | 0.63 | 0.66 | 0.50 |
| broccoli | wrist_left | 50 | 57/1156 | 0.26 | **0.34** | 0.30 | 0.30 | 0.31 |
| broccoli | wrist_right | 50 | 57/1156 | 0.49 | **0.50** | 0.42 | 0.41 | 0.57 |
| broccoli | top | 50 | 578/1156 | 0.44 | **0.35** | 0.42 | 0.54 | 0.40 |
| broccoli | wrist_left | 50 | 578/1156 | 0.44 | **0.28** | 0.30 | 0.21 | 0.37 |
| broccoli | wrist_right | 50 | 578/1156 | 0.79 | **0.71** | 0.53 | 0.79 | 0.78 |
| grape | top | 84 | 37/755 | 0.57 | 0.44 | **0.38** | 0.46 | 0.79 |
| grape | wrist_left | 84 | 37/755 | 0.38 | 0.33 | **0.55** | 0.32 | 0.45 |
| grape | wrist_right | 84 | 37/755 | 0.45 | 0.48 | **0.35** | 0.28 | 0.44 |
| grape | top | 84 | 377/755 | 0.39 | 0.40 | **0.36** | 0.33 | 0.85 |
| grape | wrist_left | 84 | 377/755 | - | 0.29 | **0.24** | - | 0.21 |
| grape | wrist_right | 84 | 377/755 | 0.71 | 0.51 | **0.77** | 0.53 | 0.57 |
| kiwi | top | 134 | 39/789 | 0.66 | 0.39 | 0.46 | **0.47** | 0.66 |
| kiwi | wrist_left | 134 | 39/789 | 0.37 | 0.38 | 0.39 | **0.45** | 0.40 |
| kiwi | wrist_right | 134 | 39/789 | 0.39 | 0.44 | 0.34 | **0.32** | 0.39 |
| kiwi | top | 134 | 394/789 | 0.61 | 0.39 | 0.39 | **0.28** | 0.34 |
| kiwi | wrist_left | 134 | 394/789 | 0.22 | 0.26 | 0.30 | **0.22** | 0.25 |
| kiwi | wrist_right | 134 | 394/789 | 0.62 | 0.60 | 0.66 | **0.62** | 0.78 |
| pineapple | top | 184 | 42/847 | 0.71 | 0.51 | 0.40 | 0.30 | **0.51** |
| pineapple | wrist_left | 184 | 42/847 | 0.37 | 0.43 | 0.36 | 0.34 | **0.43** |
| pineapple | wrist_right | 184 | 42/847 | 0.37 | 0.42 | 0.35 | 0.37 | **0.54** |
| pineapple | top | 184 | 423/847 | 0.72 | 0.44 | 0.40 | 0.34 | **0.67** |
| pineapple | wrist_left | 184 | 423/847 | 0.30 | 0.31 | 0.34 | 0.30 | **0.36** |
| pineapple | wrist_right | 184 | 423/847 | 0.84 | 0.78 | 0.69 | 0.67 | **0.89** |

## camera별 target 객체 detection 성공률 (max_score > 0)
| camera | strawberry | broccoli | grape | kiwi | pineapple |
|---|---|---|---|---|---|
| top | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| wrist_left | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| wrist_right | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |