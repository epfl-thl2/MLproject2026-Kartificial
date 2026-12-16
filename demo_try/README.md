# Integrated Kartificial demo

Follow the [installation and live demo guide](../README.md#live-demo-and-replay). Launch from the repository root.

```sh
python demo_try/web_demo.py --device cpu --log-dir=
python demo_try/web_demo.py --input race.mp4 --model full --device cpu --log-dir=
```

The browser demo defaults to DINOv2 seed 43 with mirror TTA. Use `--model full` for all four released D3 members. The OpenCV entry point `python demo_try/live_demo.py --camera 0` defaults to a single seed-43 forward pass.

Use Smart Steering for the intended player experience. Left and right voice cues ask for a gentle turn. Hold cues can repeat in sustained turns. The turn-entry confidence threshold is 0.60 and a strong prediction can trigger at 0.80. Voice mode returns to straight silently. The beep mode uses direction ticks and a centered release click. The voice player prefers the [ElevenLabs clips](voice_eleven/) and falls back to macOS `say` for missing clips.

## HUD tools

```sh
python demo_try/test_rank_detector.py --video race.mp4
python demo_try/test_item_detector.py --video race.mp4
python demo_try/collect_items.py --video race.mp4
python demo_try/collect_ranks.py --video race.mp4
```

Add `--crop x0,y0,x1,y1` for letterboxed footage and `--show` to the replay commands for an OpenCV visualization. The rank replay uses the [live Ranking Sensor V3](../ml/ranking/SENSOR_INTEGRATION.md) and video timestamps. The earlier [rank template bank](rank_templates/) remains available for legacy template comparisons. Reference images for the live system are in [`ml/ranking/samples`](../ml/ranking/samples/). Item references are in [`item_templates`](item_templates/) and method details are in the [item detector notes](rapport_detection_objets.md).
