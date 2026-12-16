# Historical ResNet18 checkpoints

These spatial ResNet18 weights reproduce the v3 baselines. The currently integrated direction classifier is [DINOv2 D3](../ml/d3/README.md).

| Checkpoint | SHA-256 |
| --- | --- |
| `spatial-v3-seed42.pt` | `6efcea7896a4e2e47289ecb5915fd91981589ed3cc40299b1dd3d1121083e8e6` |
| `spatial-v3-seed43.pt` | `64fcc721286fedb542acc68c870156c37ddb747baad7581f11a8d26b567385d5` |
| `spatial-v3-seed44.pt` | `2eadada1096d6fad6af7a00b2765a0e77536388382cf6950826c3bdc9429e9b5` |
| `spatial-v3-seed45.pt` | `642369744f4ccb0e90f78e6e7b3642730ffe6243fbe40cc18370e031ff300171` |
| `spatial-v3-soft3-seed45.pt` | `64d182ca65bf18a79ecbfaa6dc590d361fb7bc64c2101a8922fccb5a794ee752` |

The checkpoints pack the source-dependent kart mask flag, normalization, label order and input size. The [reproduction commands](../README.md#evaluation-and-reproducibility) use the original circuit split and evaluation batch size.
