# Grounding-DINO Step 0 검증 v2 (객체별 inference)

- model: `IDEA-Research/grounding-dino-base`
- box_threshold=0.2, text_threshold=0.15
- text prompt 형식: `"a <item>."` (객체당 1번 inference)

## target 객체 max confidence
| target | camera | ep | frame | strawberry max | broccoli max | grape max | kiwi max | pineapple max |
|---|---|---|---|---|---|---|---|---|
| strawberry | top | 0 | 54/1083 | **0.46** | 0.40 | 0.48 | 0.62 | 0.74 |
| strawberry | wrist_left | 0 | 54/1083 | **0.29** | 0.34 | 0.29 | 0.37 | 0.33 |
| strawberry | wrist_right | 0 | 54/1083 | **0.29** | 0.47 | 0.28 | 0.26 | 0.24 |
| strawberry | top | 0 | 541/1083 | **0.54** | 0.37 | 0.40 | 0.32 | 0.79 |
| strawberry | wrist_left | 0 | 541/1083 | **0.36** | 0.31 | 0.26 | 0.23 | 0.33 |
| strawberry | wrist_right | 0 | 541/1083 | **0.81** | 0.67 | 0.79 | 0.49 | 0.72 |
| broccoli | top | 50 | 57/1156 | 0.43 | **0.34** | 0.40 | 0.61 | 0.35 |
| broccoli | wrist_left | 50 | 57/1156 | 0.28 | **0.35** | 0.50 | 0.42 | 0.31 |
| broccoli | wrist_right | 50 | 57/1156 | 0.34 | **0.33** | 0.29 | 0.42 | 0.43 |
| broccoli | top | 50 | 578/1156 | 0.38 | **0.37** | 0.36 | 0.48 | 0.37 |
| broccoli | wrist_left | 50 | 578/1156 | 0.41 | **0.22** | 0.27 | 0.31 | 0.41 |
| broccoli | wrist_right | 50 | 578/1156 | 0.71 | **0.77** | 0.55 | 0.63 | 0.78 |
| grape | top | 84 | 37/755 | 0.32 | 0.33 | **0.56** | 0.67 | 0.58 |
| grape | wrist_left | 84 | 37/755 | 0.29 | 0.32 | **0.49** | 0.40 | 0.40 |
| grape | wrist_right | 84 | 37/755 | 0.32 | 0.28 | **0.28** | 0.34 | 0.32 |
| grape | top | 84 | 377/755 | 0.41 | 0.41 | **0.52** | 0.58 | 0.65 |
| grape | wrist_left | 84 | 377/755 | 0.23 | 0.29 | **0.32** | 0.24 | 0.24 |
| grape | wrist_right | 84 | 377/755 | 0.62 | 0.61 | **0.53** | 0.47 | 0.53 |
| kiwi | top | 134 | 39/789 | 0.41 | 0.40 | 0.42 | **0.60** | 0.56 |
| kiwi | wrist_left | 134 | 39/789 | 0.34 | 0.57 | 0.28 | **0.44** | 0.32 |
| kiwi | wrist_right | 134 | 39/789 | 0.35 | 0.39 | 0.34 | **0.47** | 0.34 |
| kiwi | top | 134 | 394/789 | 0.38 | 0.29 | 0.49 | **0.33** | 0.56 |
| kiwi | wrist_left | 134 | 394/789 | 0.41 | 0.26 | 0.40 | **0.41** | 0.38 |
| kiwi | wrist_right | 134 | 394/789 | 0.61 | 0.66 | 0.82 | **0.50** | 0.60 |
| pineapple | top | 184 | 42/847 | 0.47 | 0.33 | 0.43 | 0.32 | **0.45** |
| pineapple | wrist_left | 184 | 42/847 | 0.38 | 0.35 | 0.38 | 0.37 | **0.36** |
| pineapple | wrist_right | 184 | 42/847 | 0.28 | 0.27 | 0.32 | 0.31 | **0.29** |
| pineapple | top | 184 | 423/847 | 0.52 | 0.35 | 0.40 | 0.34 | **0.54** |
| pineapple | wrist_left | 184 | 423/847 | 0.28 | 0.33 | 0.37 | 0.46 | **0.39** |
| pineapple | wrist_right | 184 | 423/847 | 0.80 | 0.70 | 0.76 | 0.71 | **0.82** |

## camera별 target 객체 detection 성공률 (max_score > 0)
| camera | strawberry | broccoli | grape | kiwi | pineapple |
|---|---|---|---|---|---|
| top | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| wrist_left | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| wrist_right | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |