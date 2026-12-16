# Kartificial submission checklist

## Release source

The integrated application was taken from `origin/p3/mar` at `0f9e3071729f9f15e5bcdd72e684cf12e6e5121c`. That commit contains the complete web demo with D3, Ranking Sensor V3, item detection, and prerecorded speech. `backup/p3-mar-final-submission` records the original integrated commit locally. The Ranking Sensor code and runtime assets match `origin/feat/p2-ml` at `f7f08a721f943744eb492db36328bdd3ee57f627`.

The handover's D3 weight manifest and four FT3 checkpoint files match byte for byte. The application policy and capture cadence are the integrated branch's configuration. Its web default is seed 43 plus the horizontal mirror. Its metrics table labels the full four-seed ensemble separately.

## Repository audit and cleanup

- Removed five byte-identical copies within the same class in the legacy rank bank. The canonical copies are `demo_try/rank_templates/{4/wa_046,5/wa_038,6/wa_048,8/wa_062,11/wa_052}.jpg`. The legacy detector takes the class maximum, so removing exact same-class copies leaves its scores unchanged.
- Replaced machine-specific desktop paths in the demo commands and expanded ignore rules for environments, credentials, logs and temporary output.
- Retained both rank template banks because the legacy comparator and V3 bank have different contracts. V3 checks its fixed inventory and 61 training images by SHA-256. Retained the 87 item templates and all 43 audio clips.
- Retained the existing historical ML code and checkpoints. Added the exact v3 P1 producer code, approved train and validation manifests, the four hard-label ResNet18 members, the Soft3 checkpoint, archived P1 validation predictions, and the corresponding training configurations. Test partition metadata contains circuit identifiers and aggregate counts.
- The integrated tree contained no tracked environments, caches or raw videos. All release blobs are below the GitHub 100 MB per-file limit. Targeted tracked text checks for common credentials and private keys returned no matches. The retained images are in-game HUD crops and small minimap templates.
- Adapted the historic ResNet18 and majority baseline commands to support the v3 circuit split. Restored the source-dependent masks in checkpoint evaluation and aligned the defaults in documentation with the shipped application. The rank replay tool now follows the integrated V3 sensor and its clock.

## Reproduction and dependencies

Install and verify with the main [README](README.md#installation-and-environments). It gives exact commands for preparing the v3 dataset, running P1, training, loading and evaluating models, and starting the app.

```sh
python -m pip check
python -m ml.d3 fetch
python -m unittest discover -s tests -t .
python -m unittest ml.d3.tests
python -m ml.d3.evaluate reproduction/predictions/d3.csv --archived-predictions
python -m app.run_demo --source sim --speed 0 --no-audio
```

The external P1 archive is listed in the [existing team dataset folder](https://drive.google.com/drive/folders/1tNVUVE-Yofwk_gwPlgE_Ovv5LK-IOcLc). The extraction command reads only the shipped train/validation paths. The archive's Drive listing was verified, the extractor was exercised on a fixture, and the full image evaluation used the authorized local v3 copy. The DINOv2 downloader retrieved and verified both files from the locations in [`weights.json`](ml/d3/weights.json) in an empty cache. FFmpeg is required for the video preparation and annotated export commands. The Windows CPU run used Python 3.11.9 with the versions in the README. The video and audio checks used FFmpeg 9.0.2.

## Verification

| Check | Result |
| --- | --- |
| Unit and integration suite | 103 run, 99 passed, four historical fixture skips |
| D3 test suite | Seven passed |
| P1 | The producer and portable pipelines tracked 45 frames and generated 24 right-turn labels for a synthetic arc. The ZIP test extracted just the two allowed fixture images. |
| Full D3 inference | Pinned weights loaded from an isolated CPU environment. Image prediction and video export passed, with 10 predictions at 5 Hz and an H.264 annotated MP4. |
| Full historical validation from images | D3 reproduced 3,122/3,897, 80.11% accuracy and 0.7903 macro-F1. ResNet18 Hard reproduced 68.33% and 0.6637, Soft3 70.67% and 0.6816, and the four-model TTA baseline 74.88% and 0.7226. |
| Ranking and items | Verified bank load, timed recognition and transition tests, loaded 87 item templates, and ran both HUD replay tools. |
| Web application | Served the UI and both MJPEG previews, calibrated a replayed recording through the four-corner workflow, got real mirror-mode D3 predictions with rank and item state, and stopped the session. |
| Voice integration | Exercised place announcement timing and selected and routed turn, item and rank MP3 paths to a mock player. FFmpeg decoded all 43 shipped MP3s. |

The four skipped tests require a legacy E0 checkpoint or historical temporal CSVs. Physical camera and Continuity Camera checks and audible macOS playback require the corresponding hardware and operating system. Evaluation used the historical validation split. The protected test remained closed.

## Written report

The course brief requires the main LaTeX report to fit four pages, with baseline comparisons, reproducibility details and citations. It also requires 200–400 words on ethical risks outside the main limit and an AI-use statement in the appendix. The available 11-page November 30 P2 technical note predates the integrated project report. The final report was unavailable for review, so its page count, contents and consistency with the release remain unverified.

## Final GitHub link

The enclosing Git commit supplies its own identifier. After checking out the published revision, run this command to print the exact URL for the submission form.

```sh
python -c "import subprocess; print('https://github.com/epfl-thl2/MLproject2026-Kartificial/tree/' + subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())"
```
