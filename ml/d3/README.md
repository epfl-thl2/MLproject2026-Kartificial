# Kartificial D3 · DINOv2 direction classifier

D3 is the E04/E05 model for Kartificial, an accessibility-oriented Mario Kart copilot. It classifies the current gameplay image into **LEFT**, **STRAIGHT** or **RIGHT** so the application can present direction cues, including through speech. D3 identifies the historical P1 direction class. The geometric Current and Future outputs used in later research are separate tasks.

## Data and automatic supervision

Dataset v3 was divided by circuit. E04 trained on **25,343 images from 29 circuits**. E04/E05 used the historical validation split of **3,897 images from six other circuits** for selection and reporting. The independent test was kept closed. All headline metrics below use the historical P1 labels on validation.

P1 tracks the player's minimap icon offline at **5 Hz**. It smooths positions with a centered median over five samples and then a centered mean over three. From position t it constructs chords t → t+0.6 s and t+0.6 s → t+1.6 s. Their signed angle yields LEFT below −15°, RIGHT above +15°, and STRAIGHT in between. P1 excludes unusable tracking segments, pre-start frames and the final 20 samples. The future observations supply automatic labels during data preparation. The classifier's inputs are pixels from one frame.

Hard targets give one class probability 1. Soft3 mixes the hard turn class with STRAIGHT in a band extending 3° on each side of the decision threshold. For example, at +15° the target assigns 0.5 each to RIGHT and STRAIGHT. Training uses cross-entropy on this distribution. Validation uses hard P1 labels.

## Historical input and architecture

The Ghosts reference frame is 1920×1012. Full-screen 16:9 capture is resized to 1800×1012 and padded by 60 pixels on both sides. The road rectangle (330, 120) to (1430, 890) is resized to 448×314 with OpenCV bilinear interpolation, matching the video adapter. Dataset v3 already provides 448×314 road crops. D3 applies the historical source-specific rectangles below before resizing. The numerical verification uses the original stored validation crops.

| Source | Mask rectangles in the 448×314 crop (x0, y0, x1, y1) |
|---|---|
| Ghosts | (185, 160, 330, 225), (155, 220, 360, 314) |
| NML | (195, 118, 320, 215), (160, 210, 355, 314) |

The masked RGB image is resized to 224×224 with PIL bilinear interpolation, converted to FP32 in [0, 1], then normalized with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).

```mermaid
flowchart TD
    A["Gameplay frame or v3 road crop"] --> B["Crop, mask, resize and normalize"]
    B --> C["Batch original and horizontal mirror"]
    C --> D["ViT-S/14 patch / position embeddings and CLS"]
    D --> E["Shared frozen blocks 1–8"]
    E --> S42["FT3 seed 42 blocks 9–12"]
    E --> S43["FT3 seed 43 blocks 9–12"]
    E --> S44["FT3 seed 44 blocks 9–12"]
    E --> S45["FT3 seed 45 blocks 9–12"]
    S42 --> H["Per member: LayerNorm → 2×3 patch pooling → MLP → softmax"]
    S43 --> H
    S44 --> H
    S45 --> H
    H --> M["Swap LEFT and RIGHT on mirror outputs"]
    M --> P["Mean of eight probability vectors"]
    P --> L["LEFT / STRAIGHT / RIGHT"]
```

DINOv2 uses width 384, 12 attention blocks and 14×14 patches. The input gives 256 spatial tokens arranged on a 16×16 grid and one CLS token. There are zero register tokens. After final LayerNorm, the spatial tokens are average-pooled to a **2×3** grid. Flattening yields 2,304 features. Each member has its own **Linear(2304,256) → GELU → Dropout(0.2) → Linear(256,3)** head. Dropout is disabled in evaluation.

E04 fit a frozen-backbone MLP for each seed, then initialized FT3 from that seed's head. FT3 fine-tuned the last four blocks and the head. The final backbone LayerNorm remained frozen. For D3, E05 verified equality of the frozen prefix and reused it across all four members. The two views share one batched prefix computation per input batch. The mirror swaps LEFT and RIGHT with permutation (2,1,0), then D3 averages probabilities equally across four seeds and both views.

| Historical setting | Frozen head stage | FT3 |
|---|---|---|
| Seeds | 42, 43, 44, 45 | 42, 43, 44, 45 |
| Objective | Soft3 cross-entropy | Soft3 cross-entropy |
| Optimizer | AdamW, weight decay 1e−4 | AdamW, weight decay 1e−4 |
| Head learning rate | 1e−3 | 1e−4 |
| Backbone learning rate | frozen | 1e−5 for last four blocks |
| Batch size | 256 | 32 |
| Maximum epochs / early-stop patience | 30 / 5 | 12 / 3 |
| Selection | validation macro-F1, improvement >0.001 | same |
| Training precision | FP32 | BF16 autocast on the RTX 4090 Laptop, loss in FP32 |
| Gradient clipping | none | global norm 1 |

The released FT3 epochs are **3, 1, 1 and 1** for seeds 42–45. The original frozen features and prefixes were cached during E04. The portable training command below computes features online and supports new experiments. Historical results are reproduced by loading the supplied weights.

## Validation results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| ResNet18 Hard | 68.33% | 0.6637 |
| ResNet18 Soft3 | 70.67% | 0.6816 |
| ResNet18 Ensemble + TTA | 74.88% | 0.7226 |
| DINOv2 FT3 — mean of four individual metrics with TTA | 79.12% | 0.7798 |
| D3 — DINOv2 Ensemble + TTA | **80.11%** | **0.7903** |

E01 measured the Soft3 gain on the same validation split. E03 found a further gain from averaging ResNet18 members with mirror TTA. E04 compared spatial representations under a common linear probe. The 2×3 pooling probe obtained 0.7181 macro-F1, ahead of the global patch mean at 0.6656 and CLS at 0.5921. E05 found that mirror TTA added 16 correct predictions and 0.0041 macro-F1 versus the same four-member ensemble without a mirror. D3 improved macro-F1 over the strongest individual seed 43 by 0.0012, while seed 43 classified six more images correctly. The end-to-end gain over ResNet18 spans several changes and does not isolate the backbone's contribution.

**3,122 of 3,897 predictions were correct.** Rows below are P1 targets and columns are D3 predictions.

| P1 ↓ / D3 → | LEFT | STRAIGHT | RIGHT |
|---|---:|---:|---:|
| LEFT | **726** | 187 | 23 |
| STRAIGHT | 154 | **1,747** | 216 |
| RIGHT | 4 | 191 | **649** |

There were 370 false turns, 378 missed turns, and 27 left/right inversions. LEFT, STRAIGHT and RIGHT recall were 77.56%, 82.52% and 76.90%. Thwomp Ruins was the most difficult validation circuit (0.6476 macro-F1). Adjacent frames are correlated, and a model can be wrong through several consecutive frames. Automatic P1 labels describe the tracked driver's movement, which also depends on drift, speed, line choice, occlusion and tracking errors. The mask can leave visible parts of the kart, glider, shadows or effects and cover useful road pixels. Camera changes can shift the input distribution. Further validation needs independent circuits and stronger road-geometry supervision.

The historical FP32 GPU benchmark on RTX 4090 Laptop measured **8.13 ms P50 and 16.93 ms P95** for shared and grouped inference, using 40 warm-ups and 150 batch-of-one measurements. Decoding, overlay rendering and encoding are outside those timings.

## Install and verify

From the repository root with Python 3.11 or newer, create a virtual environment and activate it. Install FFmpeg with the `libx264` encoder for annotated MP4 export. Set `--ffmpeg` if its executable is outside PATH.

```sh
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r ml/d3/requirements.txt
python -m ml.d3 fetch
python -m unittest ml.d3.tests
```

Install the matching CUDA build of PyTorch for `--device cuda`. The plain requirements also support a CPU-only wheel. A clean install can use `python -m pip install -r ml/d3/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` on Windows or Linux for CPU testing. The four exact FT3 checkpoints are regular Git blobs, totaling 123,147,476 bytes. The pinned Meta source ZIP and the complete official 88,283,115-byte backbone are fetched to `~/.cache/kartificial/d3` from their upstream URLs. The loader checks each file's byte length and SHA-256. Use `--assets-dir` or `KARTIFICIAL_D3_CACHE` for a different cache location. Meta publishes its implementation and the original ViT-S/14 backbone under Apache 2.0. The FT3 deltas contain modifications to four blocks of that backbone and the Kartificial-trained routing heads. [Checkpoint manifest](weights.json) · [DINOv2 Apache 2.0 license](LICENSE.DINOv2) · [Pinned official implementation](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

## Run inference

```sh
python -m ml.d3 image road_crop.jpg --source ghosts --geometry crop
python -m ml.d3 --device cuda video race.mp4 --source nml --geometry fullscreen --csv predictions.csv --annotated annotated.mp4
```

Set `--source` to the historical mask family matching the capture. `--geometry auto` detects the historical reference and 16:9 aspect ratios. Use `--geometry crop` for road crops that have already been prepared. Camera footage of a monitor needs its own screen calibration. The video command emits predictions, probabilities and an optional silent MP4 at 5 Hz.

```python
from PIL import Image
from ml.d3 import D3

model = D3.load(device="cpu")  # use "cuda" for GPU inference
with Image.open("road_crop.jpg") as image:
    result = model.predict(image, source="ghosts", geometry="crop")
print(result["label"], result["probabilities"])

def on_gameplay_frames(timestamped_rgb_images):
    # Iterable of (monotonic_seconds_from_start, PIL.Image).
    # Keep the first available image in each 200 ms bin.
    for prediction in model.stream(timestamped_rgb_images, source="nml", geometry="fullscreen"):
        yield prediction["timestamp_s"], prediction["label"]
```

## Inspect and fine-tune a member

Each FT3 delta contains the four fine-tuned blocks and its MLP. The official base supplies all other weights, including patch and position embeddings, CLS, frozen blocks and final LayerNorm. `load_individual` returns an editable `torch.nn.Module` with all 12 blocks and the head. Its forward pass expects a tensor preprocessed with `ml.d3.preprocess.preprocess_crop`.

```python
from torch import nn
from ml.d3 import load_individual

member = load_individual(43)
member.set_trainable(blocks=6, embeddings=False, norm=True)
# Example of an architecture change that retains three output classes.
member.head[-1] = nn.Linear(256, 3)
```

Generate P1 labels from locally authorized, pretrimmed race footage and a template cropped from the correct player's icon. Alternatively, use an existing P1 `minimap_track.csv`. Keep capture metadata and inspect the tracking before training, especially when a ghost overlaps the player.

```sh
python -m ml.d3.track race.mp4 --geometry fullscreen --icon player_icon.png --output-dir prepared
python -m ml.d3.labels prepared
```

Provide separate train and validation manifests with fields `image_path,source,label,angle,track,split`. Use road crops, labels `LEFT` / `STRAIGHT` / `RIGHT` (map P1's `gauche` / `tout_droit` / `droite`) and signed angles in degrees. Exclude `NA`. Keep all races on a circuit in its original split. The training command evaluates a hard P1 validation target and saves a full editable model state to a new path.

```sh
python -m ml.d3.train --train train.csv --val val.csv --dataset-root local_v3 --seed 43 --from-release --device cuda --out ft3_seed43_next.pt
python -m ml.d3.evaluate val.csv --dataset-root local_v3 --device cuda
```

Omit `--from-release` to first fit a fresh frozen-backbone MLP, then fine-tune. Use `--blocks`, `--unfreeze-embeddings` and `--unfreeze-norm` to change the trainable subset. The release includes model weights. Continuation initializes a new optimizer. Uploaded artifacts contain no gameplay media or validation data. The [verification record](verification.json) reports the release checks and historical validation metrics.
