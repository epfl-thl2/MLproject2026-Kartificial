# Kartificial

**[Read the final scientific report (PDF)](docs/report/Kartificial_Final_Report.pdf)**

Kartificial is a prototype voice copilot for people with visual impairments playing Mario Kart 8 Deluxe. It watches a gameplay capture and announces turns, held items and race position. The player keeps control of the kart. The integrated demo was designed around Smart Steering and English cues. This is an EPFL CS-433 Machine Learning project.

## System architecture

```mermaid
flowchart LR
    A[Camera or recorded gameplay] --> B[Screen crop and perspective correction]
    B --> C[DINOv2 direction prediction]
    B --> D[Item HUD template matching]
    B --> E[Ranking Sensor V3]
    C --> F[Direction, item and rank cue policy]
    D --> F
    E --> F
    F --> G[Local audio clips and status]
```

The labeling pipeline prepares supervised labels offline. The direction model learns LEFT, STRAIGHT and RIGHT from the current image. The live application rectifies the capture and schedules cues. The web demo reads the latest frame in a target loop of eight observations per second. The offline labeling and D3 video tools run at 5 Hz. Actual live throughput depends on capture and inference speed.

## Repository structure

| Path | Contents |
| --- | --- |
| [`p1/minimap/`](p1/minimap/) | Producer's v3 extraction, minimap tracking and labeling tools |
| [`ml/d3/`](ml/d3/) | Direction architecture, training, inference, evaluation and four FT3 deltas |
| [`ml/ranking/`](ml/ranking/) | Ranking Sensor V3, reference images and integration guide |
| [`demo_try/`](demo_try/) | Integrated web and OpenCV apps, HUD detectors and voice assets |
| [`app/`](app/) | CLI for simulation, CSV replay or full D3 direction inference |
| [`models/`](models/) | Historical ResNet18 hard-label and Soft3 checkpoints |
| [`reproduction/`](reproduction/) | Fixed v3 manifests, baseline settings and archived validation predictions |
| [`docs/ML_EXPERIMENTS.md`](docs/ML_EXPERIMENTS.md) | Historical ML experiment registry |
| [`tests/`](tests/) | ML, data pipeline, HUD, ranking and decision tests |

## Installation and environments

Run all commands from the repository root. Use Python 3.11. On Windows PowerShell, create and activate a virtual environment.

```powershell
py -3.11 -m venv .venv
. ./.venv/Scripts/Activate.ps1
```

On macOS or Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`. For Windows or Linux CPU, install the official CPU wheels first.

```sh
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m ml.d3 fetch
```

For the historical Windows GPU setup, use the same first command with `https://download.pytorch.org/whl/cu130` as the index. On macOS, use `python -m pip install -r requirements.txt` to select native wheels, and use `--device cpu` as the portable option. The clean Windows CPU check used PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, NumPy 2.4.6, Pillow 13.0.0, OpenCV 4.14.0.94 and scikit-learn 1.9.1. The historical GPU evaluation used PyTorch 2.9.1+cu130 on an NVIDIA GeForce RTX 4090 Laptop GPU.

Install [FFmpeg](https://ffmpeg.org/download.html) with `libx264` to use the labeling video commands and export an annotated D3 MP4. FFmpeg 9.0.2 was used in the Windows check. Put it on PATH or supply `--ffmpeg` where available. Install one OpenCV distribution per environment. The full requirements select the desktop build for the OpenCV UI.

The integrated voice demo targets macOS `afplay` for the shipped MP3 files and `say` for fallback speech. On other systems the web app can run in mute mode. Camera availability depends on the operating system, permissions and capture device.

## Dataset sources and preparation

The team's [Kartificial dataset folder](https://drive.google.com/drive/folders/1tNVUVE-Yofwk_gwPlgE_Ovv5LK-IOcLc) lists `kart_dataset_v3_final.zip`, our dataset from 25 November 2026. Download that named archive to `data/kart_dataset_v3_final.zip`. The [dataset notes](p1/minimap/README.md) give the gameplay sources and capture conventions. Source videos are credited to ghostsofsociety and No More Lines. The v2 and v5 archives belong to separate experiments.

```sh
python -m reproduction.prepare_v3 data/train-val.csv --archive data/kart_dataset_v3_final.zip --dataset-root data/v3
```

The command copies only the road images listed in the frozen train and validation manifests, checking ZIP entry integrity on read. It also produces the combined manifest used by the ResNet18 trainer. With the original v3 directory already available, use `python -m reproduction.prepare_v3 data/train-val.csv` and pass the existing directory as the dataset root in the commands below.

| Historical split | Circuits | Labeled images |
| --- | ---: | ---: |
| Train | 29 | 25,343 |
| Validation | 6 | 3,897 |
| Circuit-held-out test | 6 | 6,178 |

All captures of a circuit are assigned to the same split. The fixed [train](reproduction/v3/train.csv) and [validation](reproduction/v3/val.csv) manifests contain relative paths. [Split provenance](reproduction/v3/README.md) records the held-out circuit identifiers. The 17 December evaluation reports aggregate results for the six held-out circuits. The test images, labels and manifest remain outside Git.

## Automatic labeling

The labeling pipeline samples at 5 Hz, extracts a 448 × 314 road crop and tracks the player's icon on the minimap. The pipeline filters non-race frames and smooths the positions with a five-sample centered median and a three-sample centered mean. For time *t*, it compares the two chords from *t* to *t* + 0.6 s and from *t* + 0.6 s to *t* + 1.6 s. Angles below −15° are LEFT, above +15° are RIGHT and the intervening range is STRAIGHT. It removes unusable trajectories and the end of each race. Future positions are used in label generation. Both shipped direction architectures take current-frame pixels.

Use a pretrimmed 16:9 race and a template of the correct player icon at the reference scale for the portable labeling example.

```sh
python -m ml.d3.track race.mp4 --geometry fullscreen --icon player_icon.png --output-dir data/prepared
python -m ml.d3.labels data/prepared
```

For matching original capture geometry and race segmentation, use the producer pipeline and inspect its track and label CSVs. The optional `--normalize` flag converts clean 16:9 footage to the reference capture geometry described in the [D3 technical guide](ml/d3/README.md).

```sh
python p1/minimap/tools/process_video.py race.mp4 --name local_race --root data/p1 --normalize --icon player_icon.png
```

## Models and training

The ResNet18 baseline initializes from Torchvision ImageNet weights. It uses 2 × 3 spatial pooling and a three-class head. The released hard-label ensemble averages the four seeds 42–45 and their horizontally mirrored views, correcting LEFT and RIGHT before averaging. Soft3 linearly mixes a turn target with STRAIGHT within 3° of the corresponding threshold.

D3 uses Meta's zero-register DINOv2 ViT-S/14. Each of four seeds trains an MLP from 2 × 3 pooled patches, then fine-tunes the last four transformer blocks and that head. At inference the four members share their frozen prefix. They average eight probability vectors across four seeds and two views. The [D3 technical guide](ml/d3/README.md) records preprocessing, optimizer settings, selection, exact model hashes and historical ablations. The base model and pinned source archive are downloaded and SHA-256 verified by `python -m ml.d3 fetch`. The delta files are in Git. Set `KARTIFICIAL_D3_CACHE` or the D3 command's `--assets-dir` to use an alternate cache.

The integrated web demo defaults to the released **seed 43 with its mirror**. `--model fast` uses seed 43 once and `--model full` uses the exact evaluated four-member D3. The OpenCV demo defaults to `fast`. The D3 CLI and `app.run_demo --source d3` load the full ensemble.

Use a new output path for every run. The first two commands are the v3 ResNet18 seed-45 recipes. Use separate runs with seeds 42, 43 and 44 to repeat the other hard-label members.

```sh
python -m ml.train --csv data/train-val.csv --root data/v3 --architecture resnet18_spatial --split-by-track --mask-kart --seed 45 --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --out runs/resnet18-hard-45
python -m ml.train --csv data/train-val.csv --root data/v3 --architecture resnet18_spatial --split-by-track --mask-kart --soft3 --seed 45 --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --out runs/resnet18-soft3-45
python -m ml.d3.train --train reproduction/v3/train.csv --val reproduction/v3/val.csv --dataset-root data/v3 --seed 43 --device cuda --out ft3-seed43.pt
```

Repeat the D3 command for seeds 42, 44 and 45 to train four members. The portable D3 training command writes full editable member states. It computes features online. The supplied historical deltas reproduce the released ensemble directly. Add `--from-release` to start a new fine-tune from a released delta.

## Evaluation and reproducibility

Run the tests and recover the historical metrics from archived, aligned predictions without downloading the gameplay crops.

```sh
python -m unittest discover -s tests -t .
python -m unittest ml.d3.tests
python -m ml.baseline --csv data/train-val.csv --split-by-track
python -m ml.d3.evaluate reproduction/predictions/resnet18-hard.csv --archived-predictions
python -m ml.d3.evaluate reproduction/predictions/resnet18-soft3.csv --archived-predictions
python -m ml.d3.evaluate reproduction/predictions/resnet18-ensemble-tta.csv --archived-predictions
python -m ml.d3.evaluate reproduction/predictions/d3.csv --archived-predictions
```

To reproduce predictions from the actual validation images, run the following. You can use `--device cpu` for the last two commands.

```sh
python -m ml.evaluate --csv reproduction/v3/val.csv --root data/v3 --checkpoint models/spatial-v3-seed45.pt --batch-size 32
python -m ml.evaluate --csv reproduction/v3/val.csv --root data/v3 --checkpoint models/spatial-v3-soft3-seed45.pt --batch-size 32
python -m reproduction.resnet18_ensemble reproduction/v3/val.csv --dataset-root data/v3 --device cuda
python -m ml.d3.evaluate reproduction/v3/val.csv --dataset-root data/v3 --device cuda
```

## Ranking, items and voice

Ranking Sensor V3 checks the SHA-256 of its frozen inventory and 61 reference images. It extracts the lower-right HUD, uses a hybrid edge/template and color recognizer, then requires two distinct and consecutive agreeing captures. A rank expires after 600 ms without a valid update. The voice policy schedules place announcements every 20–30 seconds with lower priority than direction and items. See the [ranking integration guide](ml/ranking/SENSOR_INTEGRATION.md).

The item detector checks for a plausible upper-left HUD disk, matches grayscale templates with color vetoes and confirms that the icon has stabilized after the roulette. Only confirmed held items are eligible for speech. See the [item detector notes](demo_try/rapport_detection_objets.md). The shipped ElevenLabs clips play locally, with macOS speech fallback. Cues use the priority direction, then item, then rank.

## Live demo and replay

```sh
python demo_try/web_demo.py --device cpu --log-dir=
python demo_try/web_demo.py --input race.mp4 --model full --source nml --device cpu --log-dir=
python -m app.run_demo --source sim --speed 0 --no-audio
python -m ml.d3 video race.mp4 --source nml --geometry fullscreen --csv predictions.csv --annotated annotated.mp4
python demo_try/test_rank_detector.py --video race.mp4
python demo_try/test_item_detector.py --video race.mp4
```

Open the web page at [localhost:8000](http://localhost:8000), select the camera or recorded video, select the four screen corners for camera footage, and start the session. Use the Voice control on macOS, or Mute for visual verification. For a clean 16:9 recording, calibration is skipped. For recorded footage of a monitor, add `--rectify-video`. Select `--source ghosts` for Ghosts footage. A letterboxed file can be cropped with `--crop x0,y0,x1,y1`. The optional event/frame logger writes to the directory passed in `--log-dir`; the examples disable it.

## Results and limitations

All rows below are measured on the same **historical validation split**. The last row uses the full D3 ensemble.

| Direction method | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Always STRAIGHT | 54.32% | 0.2347 |
| ResNet18, hard targets | 68.33% | 0.6637 |
| ResNet18, Soft3 | 70.67% | 0.6816 |
| Four ResNet18 hard-label members + mirror TTA | 74.88% | 0.7226 |
| D3, four FT3 members + mirror TTA | **80.11%** | **0.7903** |

D3 predicted 3,122 of 3,897 frames correctly, with 370 false turns, 378 missed turns and 27 opposite-direction errors. Its historical batch-of-one GPU inference was 8.13 ms median and 16.93 ms at the 95th percentile, excluding capture, decoding, HUD processing and playback. The automatic targets follow the driver's movement, which can reflect drift and line choice. Adjacent frames are correlated. HUD geometry, capture quality and track coverage limit generalization. The system is a prototype with remaining work on camera robustness, live playback and accessibility outcomes.

## Final v3 test evaluation

On 17 December 2026, seven frozen direction configurations were evaluated over **6,178 frames from six circuits excluded from training and validation**. The evaluation used the original P1 labels and the published preprocessing and checkpoints. The three classes contribute equally to macro-F1.

| Configuration | Validation accuracy / macro-F1 | Test accuracy / macro-F1 |
| --- | ---: | ---: |
| D3, four FT3 members with mirror TTA | 80.11% / 0.7903 | 78.62% / 0.7549 |
| Live demo, FT3 seed 43 with mirror TTA | 80.27% / 0.7891 | 77.84% / 0.7443 |

The project previously used these test circuits to compare ResNet18 Hard with and without a kart mask, so the split was not fully blind at project level. The final DINOv2 configurations were frozen before the December evaluation. No optimization used the new test results. Six circuits and correlated neighboring frames limit the scope of generalization, and the labels describe driver motion inferred from the minimap.

The [final evaluation archive](docs/evaluation/final_test/README.md) contains the original seven-model comparison, confusion matrices, per-circuit results, hashes, and instructions for reproducing the run.

With the pinned software environment and access to the original v3 dataset and test manifest, run the frozen evaluator from the repository root. Replace the uppercase paths with authorized local paths. The fresh output path must be outside version control.

```sh
git worktree add --detach ../kartificial-frozen-evaluation 4542065c7db1cd9398c4bd69c6b67b6e3eb3d55d
python -m ml.d3 --assets-dir data/d3-assets fetch
python docs/evaluation/final_test/evaluate_final.py --release ../kartificial-frozen-evaluation --dataset-root /path/to/original-v3 --test-manifest /path/to/authorized-test.csv --assets data/d3-assets --output data/metrics-reproduction.json
```

## References and acknowledgements

- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*. The [pinned implementation and pretrained ViT-S/14](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) are by Meta AI. [Paper](https://arxiv.org/abs/2304.07193)
- He et al., *Deep Residual Learning for Image Recognition*. The ResNet18 experiments initialize using the Torchvision implementation and ImageNet weights. [Paper](https://arxiv.org/abs/1512.03385) · [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [PyTorch](https://pytorch.org/), [Torchvision](https://github.com/pytorch/vision), [NumPy](https://numpy.org/), [Pillow](https://python-pillow.org/), [OpenCV](https://opencv.org/), [scikit-learn](https://scikit-learn.org/) and [FFmpeg](https://ffmpeg.org/) provide training, preprocessing, evaluation and video support. [ElevenLabs](https://elevenlabs.io/) generated the shipped speech clips.
- Thanks to the gameplay creators listed in the [dataset source table](p1/minimap/README.md) and the [EPFL Machine Learning course](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/). Mario Kart 8 Deluxe and its game artwork belong to Nintendo.

See the [submission checklist](SUBMISSION_CHECKLIST.md) for verification and remaining limitations.
