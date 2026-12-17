# Final v3 test evaluation

The 17 December 2026 run scored seven direction configurations on the historical train-disjoint and validation-disjoint test split of six circuits and 6,178 frames. The same run replayed 3,897 historical validation frames. The selected DINOv2 checkpoints and evaluation settings were frozen beforehand. These test circuits had previously been scored in a ResNet18 Hard comparison with and without a kart mask, so the project-level history includes earlier exposure.

| Artifact | Contents |
| --- | --- |
| [FINAL_TEST_REPORT.md](FINAL_TEST_REPORT.md) | Original report with class-level scores, matrices, circuit results, limitations and an English scientific paragraph |
| [metrics.json](metrics.json) | Full-precision aggregate metrics. Test matrices are under `test.<configuration>.global.confusion` and circuit results under `test.<configuration>.by_circuit`. |
| [validation_test.csv](validation_test.csv) | Original validation/test comparison and differences for all seven configurations |
| [final_test_table.tex](final_test_table.tex) | Original comparison table for LaTeX |
| [protocol_lock.json](protocol_lock.json) | Timestamp and locked evaluator, release and manifest identities |
| [evaluate_final.py](evaluate_final.py) | Original evaluation script with explicit input paths |
| [SHA256SUMS](SHA256SUMS) | SHA-256 of each original artifact |

The six artifacts are preserved byte-for-byte. The report's links to historical experiment directories refer to the team's local research archive. The matrices and circuit results were stored in the original Markdown and JSON. No separate files were produced for them.

## Reproduce the archived evaluation

Use Python 3.11 with the [CUDA dependencies documented in the repository](../../../README.md#installation-and-environments), including PyTorch 2.9.1 with CUDA 13.0 and matching torchvision. From the root of the current checkout, create a separate checkout of the exact release recorded by the protocol lock. The evaluator validates that release, the checkpoint fingerprints and the test manifest SHA-256. It reads the original v3 dataset with its producer `labels.csv` and original road crops. The private historical test manifest must be supplied by an authorized team member. The public extraction command prepares train and validation crops.

```sh
git worktree add --detach ../kartificial-frozen-evaluation 4542065c7db1cd9398c4bd69c6b67b6e3eb3d55d
python -m ml.d3 --assets-dir data/d3-assets fetch
python docs/evaluation/final_test/evaluate_final.py --release ../kartificial-frozen-evaluation --dataset-root /path/to/original-v3 --test-manifest /path/to/authorized-test.csv --assets data/d3-assets --output data/metrics-reproduction.json
```

Use a new output path for each run. The command performs inference only and writes aggregate metrics. It exports no test images, labels or per-frame predictions. The published results came from an RTX 4090 Laptop GPU. Hardware and backend differences can affect exact ties.

To verify the archived files on systems with GNU coreutils, run `sha256sum -c SHA256SUMS` from this directory. PowerShell users can compare `Get-FileHash -Algorithm SHA256` against the recorded digests.
