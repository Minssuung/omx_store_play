# Grounding-DINO Step 0 검증 결과

- model: `IDEA-Research/grounding-dino-tiny`
- box_threshold=0.25, text_threshold=0.2
- text prompt: `strawberry. broccoli. grape. kiwi. pineapple.`

| target | camera | ep | frame | #dets | target hits |
|---|---|---|---|---|---|
| strawberry | top | 0 | 54/1083 | 5 | strawberry:0.63 |
| strawberry | wrist_left | 0 | 54/1083 | 0 | (none) |
| strawberry | wrist_right | 0 | 54/1083 | 0 | (none) |
| strawberry | top | 0 | 541/1083 | 1 | (none) |
| strawberry | wrist_left | 0 | 541/1083 | 0 | (none) |
| strawberry | wrist_right | 0 | 541/1083 | 1 | strawberry:0.31 |
| broccoli | top | 50 | 57/1156 | 3 | broccoli pineapple:0.26, broccoli:0.27 |
| broccoli | wrist_left | 50 | 57/1156 | 0 | (none) |
| broccoli | wrist_right | 50 | 57/1156 | 0 | (none) |
| broccoli | top | 50 | 578/1156 | 0 | (none) |
| broccoli | wrist_left | 50 | 578/1156 | 0 | (none) |
| broccoli | wrist_right | 50 | 578/1156 | 2 | broccoli:0.35 |
| grape | top | 84 | 37/755 | 7 | (none) |
| grape | wrist_left | 84 | 37/755 | 0 | (none) |
| grape | wrist_right | 84 | 37/755 | 0 | (none) |
| grape | top | 84 | 377/755 | 1 | (none) |
| grape | wrist_left | 84 | 377/755 | 0 | (none) |
| grape | wrist_right | 84 | 377/755 | 1 | grape:0.25 |
| kiwi | top | 134 | 39/789 | 7 | kiwi:0.40, broccoli kiwi pineapple:0.33 |
| kiwi | wrist_left | 134 | 39/789 | 0 | (none) |
| kiwi | wrist_right | 134 | 39/789 | 0 | (none) |
| kiwi | top | 134 | 394/789 | 0 | (none) |
| kiwi | wrist_left | 134 | 394/789 | 0 | (none) |
| kiwi | wrist_right | 134 | 394/789 | 2 | grape kiwi:0.34 |
| pineapple | top | 184 | 42/847 | 5 | strawberry pineapple:0.48, broccoli pineapple:0.39, broccoli pineapple:0.35 |
| pineapple | wrist_left | 184 | 42/847 | 0 | (none) |
| pineapple | wrist_right | 184 | 42/847 | 0 | (none) |
| pineapple | top | 184 | 423/847 | 4 | broccoli pineapple:0.38, strawberry pineapple:0.45 |
| pineapple | wrist_left | 184 | 423/847 | 0 | (none) |
| pineapple | wrist_right | 184 | 423/847 | 1 | (none) |