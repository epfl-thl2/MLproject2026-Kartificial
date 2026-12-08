"""Démo : flux de prédictions -> Decision Engine -> voix, avec journal et résumé.

Exemples (depuis la racine du dépôt) :
    python3 -m app.run_demo                                  # scénario simulé, voix réelle
    python3 -m app.run_demo --no-audio --speed 0             # simulé, instantané, sans voix
    python3 -m app.run_demo --source csv --csv predictions.csv --log runs/annonces.jsonl
    .venv/bin/python -m app.run_demo --source d3 --video course.mp4 --mask nml   # modèle D3 de P2
    .venv/bin/python -m app.run_demo --source d3 --video 0                       # caméra
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from app.audio import PHRASES, MacVoice, PrintVoice
from app.decision_engine import DecisionConfig, DecisionEngine
from app.prediction import CLASSES
from app.sources import d3_live, replay_csv, simulated


def play_in_quicktime(video: Path):
    script = (f'tell application "QuickTime Player"\n activate\n set doc to open POSIX file "{video}"\n'
              f' play doc\nend tell')
    subprocess.run(["osascript", "-e", script], check=True, capture_output=True)


def turn_segments(truths):
    """Plages [début, fin) de chaque virage du scénario : (label, t_début, t_fin)."""
    segments, start = [], None
    for i, (t, label) in enumerate(truths):
        if i == 0 or label != truths[i - 1][1]:
            if start is not None and start[1] != "STRAIGHT":
                segments.append((start[1], start[0], t))
            start = (t, label)
    if start is not None and start[1] != "STRAIGHT":
        segments.append((start[1], start[0], truths[-1][0]))
    return segments


def summarize(announcements, truths, duration_s):
    print(f"\n{len(announcements)} annonces en {duration_s:.1f} s "
          f"({60 * len(announcements) / max(duration_s, 1e-9):.1f} / min)")
    if not truths:
        return
    truth_at = dict(truths)
    wrong = [a for a in announcements if truth_at.get(a["timestamp_s"]) != a["label"]]
    print(f"Annonces fausses au moment où elles sont dites : {len(wrong)} "
          f"({60 * len(wrong) / max(duration_s, 1e-9):.1f} / min)")
    segments = turn_segments(truths)
    delays = []
    for label, start, end in segments:
        hits = [a["timestamp_s"] for a in announcements if a["label"] == label and start <= a["timestamp_s"] < end]
        if hits:
            delays.append(hits[0] - start)
    print(f"Virages annoncés : {len(delays)} / {len(segments)}"
          + (f", retard moyen {sum(delays) / len(delays):.2f} s après le début du virage" if delays else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("sim", "csv", "d3"), default="sim")
    ap.add_argument("--csv", type=Path, help="CSV de prédictions (avec --source csv)")
    ap.add_argument("--video", help="avec --source d3 : chemin d'une vidéo, ou numéro de caméra (0, 1…)")
    ap.add_argument("--mask", choices=("ghosts", "nml"), default="nml", help="masque du kart utilisé par D3")
    ap.add_argument("--geometry", choices=("auto", "reference", "fullscreen", "crop"), default="auto")
    ap.add_argument("--device", default="cpu", help="cpu (le GPU du Mac, mps, n'est pas supporté par D3)")
    ap.add_argument("--crop", help="zone de jeu x0,y0,x1,y1 en pixels (avec --source d3) ; valeurs hors image = bandes noires")
    ap.add_argument("--record", type=Path, help="enregistre les prédictions brutes en CSV (rejouables avec --source csv)")
    ap.add_argument("--play", action="store_true",
                    help="avec --source d3 et un fichier : lance la vidéo dans QuickTime, synchronisée avec la voix")
    ap.add_argument("--accuracy", type=float, default=0.8, help="précision du modèle simulé")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = temps réel, 0 = sans attente")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--log", type=Path, help="journal JSONL des annonces")
    ap.add_argument("--mode", choices=("direct", "smooth"), default="direct",
                    help="direct = décision de P2 telle quelle ; smooth = lissage, seuil et délai entre annonces")
    defaults = DecisionConfig()
    ap.add_argument("--window", type=int, default=defaults.window)
    ap.add_argument("--min-confidence", type=float, default=defaults.min_confidence)
    ap.add_argument("--min-consecutive", type=int, default=defaults.min_consecutive)
    ap.add_argument("--cooldown", type=float, default=defaults.cooldown_s)
    ap.add_argument("--no-straight", action="store_true", help="ne jamais dire « tout droit »")
    args = ap.parse_args()

    if args.source == "csv" and args.csv is None:
        ap.error("--source csv demande --csv")
    if args.source == "d3" and args.video is None:
        ap.error("--source d3 demande --video")
    if args.play and (args.source != "d3" or args.video.isdigit()):
        ap.error("--play demande --source d3 avec un fichier vidéo")
    if args.source == "csv":
        stream = replay_csv(args.csv)
    elif args.source == "d3":
        crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
        stream = d3_live(args.video, mask=args.mask, geometry=args.geometry, device=args.device, crop=crop)
    else:
        stream = simulated(accuracy=args.accuracy, seed=args.seed)
    if args.mode == "direct":
        config = DecisionConfig.direct(announce_straight=not args.no_straight)
    else:
        config = DecisionConfig(
            window=args.window, min_confidence=args.min_confidence, min_consecutive=args.min_consecutive,
            cooldown_s=args.cooldown, announce_straight=not args.no_straight)
    engine = DecisionEngine(config)
    voice = PrintVoice() if args.no_audio else MacVoice(voice=args.voice)

    announcements, truths, predictions = [], [], []
    start_wall = time.perf_counter()
    last_t = 0.0
    for prediction, truth in stream:
        if not predictions:
            if args.play:
                play_in_quicktime(Path(args.video).expanduser().resolve())
            start_wall = time.perf_counter() - prediction.timestamp_s / max(args.speed, 1e-9)
        predictions.append(prediction)
        if args.speed > 0:
            delay = start_wall + prediction.timestamp_s / args.speed - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        if truth is not None:
            truths.append((prediction.timestamp_s, truth))
        last_t = prediction.timestamp_s

        received = time.perf_counter()
        announcement = engine.update(prediction)
        if announcement is None:
            continue
        voice.speak(announcement.label)
        record = {"timestamp_s": announcement.timestamp_s, "label": announcement.label,
                  "phrase": PHRASES[announcement.label], "confidence": round(announcement.confidence, 3),
                  "decision_to_audio_ms": round(1000 * (time.perf_counter() - received), 2), "truth": truth}
        announcements.append(record)
        print(f"{record['timestamp_s']:7.1f} s  {record['phrase']:<10}  conf {record['confidence']:.2f}"
              + (f"  (vérité : {truth})" if truth else ""))

    voice.close()
    wall = time.perf_counter() - start_wall
    print(f"\n{len(predictions)} prédictions pour {last_t:.1f} s de jeu, traitées en {wall:.1f} s")
    summarize(announcements, truths, last_t)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(("timestamp_s", "prediction", *CLASSES))
            writer.writerows((f"{p.timestamp_s:.3f}", p.label, *p.probabilities) for p in predictions)
        print(f"Prédictions : {args.record}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in announcements))
        print(f"Journal : {args.log}")


if __name__ == "__main__":
    main()
