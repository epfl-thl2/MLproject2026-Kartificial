# Data and labels — Mario Kart 8 Deluxe (P1)

Pipeline that turns YouTube videos of Mario Kart 8 Deluxe (time trials) into a dataset
**image → upcoming direction** (`gauche` = left / `tout_droit` = straight / `droite` = right),
without recording the controller inputs.

Current dataset (v5): **62,877 images, 87 tracks, 13 videos** (47 base-game tracks + 40 tracks of the
Booster Course Pass DLC; no track is counted twice). The images and label files (~1 GB)
are on the group's shared Google Drive; this folder contains the code needed to rebuild them.

## Pipeline

```
YouTube video ─► frames (5/s) ─► keep race frames ─► track the player icon on the minimap ─► labels
```

| Step | Script | How it works |
|---|---|---|
| 1. Extraction | `process_video.py` (ffmpeg) | 5 frames/s; `--normalize` maps a 16:9 video to the 1920×1012 reference format |
| 2. Filtering + cropping | `prepare_frames.py` | A frame is kept if the **lap-counter flag** is visible (template matching, score ≥ 0.8). The road area (without HUD or watermark) and the minimap are cropped |
| 3. Minimap tracking | `track_minimap.py` | The player icon is found (grey ring shared by all characters, then a video-specific template) and tracked on every frame. `--icon` forces a template (useful when a ghost also appears on the map). The environment variable `MINIMAP_BOX="x0,y0,x1,y1"` changes the search area if the minimap is elsewhere |
| 4. Labels | `minimap_labels.py` | For frame *t*: angle between the direction *t → t+0.6 s* and *t+0.6 s → t+1.6 s*. > +15°: `droite`, < −15°: `gauche`, otherwise `tout_droit`. Excluded: countdown, finish, races without a minimap |

Future frames are used **only to build the label**: the model only sees frame *t*, so it has to
**anticipate** the turn.

### Control tools

| Script | Purpose |
|---|---|
| `annotate.py` | Manual annotation with the keyboard (`g` / `t` / `d` / `a`), showing frame *t* and frame *t+1 s* |
| `compare_annotations.py` | Agreement between annotators and with the automatic labels |
| `label_video.py` | Control video: the race with the label drawn as an arrow |
| `pseudo_labels.py` | Discarded method (optical flow), kept for comparison |
| `video_to_frames.py` | Cuts any video into frames in the dataset format, without labels (testing) |

## Rebuilding the dataset

```bash
pip3 install opencv-python numpy matplotlib yt-dlp   # + ffmpeg
yt-dlp -f "bv*[height<=1080]" -o "videos/ghosts_mushroom_cup.%(ext)s" "https://www.youtube.com/watch?v=UqpmV689_ec"
python3 tools/process_video.py videos/ghosts_mushroom_cup.webm
# 16:9 video with a ghost on the map:
python3 tools/process_video.py videos/nml_48_tracks.mp4 --name nml_48_tracks --normalize --icon tools/icons/nml_mii.png
python3 tools/process_video.py videos/ytsunny_48_tracks.mp4 --name ytsunny_48_tracks --normalize --icon tools/icons/yts_drybowser.png
python3 tools/process_video.py videos/uta_mUVgGTsKc3U.mp4 --name uta_mUVgGTsKc3U --normalize --icon tools/icons/uta_inkling.png
```

Track names come from the cup order (ghosts, NML, YTSunny) or from the YouTube chapters (UTA videos).
New tracks were checked against the existing ones by comparing minimap trajectories; duplicates were removed.

### Source videos

| Name | Channel | Link |
|---|---|---|
| ghosts_mushroom_cup | ghostsofsociety | https://www.youtube.com/watch?v=UqpmV689_ec |
| ghosts_flower_cup | ghostsofsociety | https://www.youtube.com/watch?v=9w2pe207bF4 |
| ghosts_star_cup | ghostsofsociety | https://www.youtube.com/watch?v=IepHcd-RjCI |
| ghosts_special_cup | ghostsofsociety | https://www.youtube.com/watch?v=3EVAYEu64do |
| ghosts_egg_cup | ghostsofsociety | https://www.youtube.com/watch?v=1YE9vT3GeqQ |
| nml_48_tracks | No More Lines | https://www.youtube.com/watch?v=wnM8GxHEsSo |
| ytsunny_48_tracks (6 new tracks kept) | YTSunny | https://www.youtube.com/watch?v=krN6lZMa9hQ |
| uta_mUVgGTsKc3U (DLC wave 1) | UTAGaming | https://www.youtube.com/watch?v=mUVgGTsKc3U |
| uta_NaW1q1fy4fE (DLC wave 2) | UTAGaming | https://www.youtube.com/watch?v=NaW1q1fy4fE |
| uta_1Z4z0byIBDc (DLC wave 3) | UTAGaming | https://www.youtube.com/watch?v=1Z4z0byIBDc |
| uta__sHjutNVZ18 (DLC wave 4) | UTAGaming | https://www.youtube.com/watch?v=_sHjutNVZ18 |
| uta_AVqyDZM7_j4 (DLC wave 5) | UTAGaming | https://www.youtube.com/watch?v=AVqyDZM7_j4 |
| uta_fldMejUoKSc (DLC wave 6) | UTAGaming | https://www.youtube.com/watch?v=fldMejUoKSc |

## Choice of labelling method (preliminary results)

Agreement with manual annotations (small samples, single annotator):

| Method | Agreement with human |
|---|---|
| Always `tout_droit` (reference) | ≈ 50–58 % |
| Optical flow (background motion) | ≈ 31–42 % |
| Labelling by an AI model, no examples | 52 % |
| Labelling by an AI model, 30 examples | 66 % |
| **Minimap (selected)** | **≈ 79–88 % (Mushroom Cup), 58 % (Special Cup)** |

The minimap almost never confuses left and right; its errors are mostly "slight turn" vs
"straight". It is less reliable on strongly 3D tracks (anti-gravity, climbs).

## Rule for training

Split train / validation / test **by the `piste` (track) column**: 11 tracks appear in two videos.

Kart mask: the player's kart is hidden before training (see `KART_MASK` in the ML code); the UTA and
YTSunny videos use the same box as the NML video.
