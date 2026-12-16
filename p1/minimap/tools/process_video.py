"""Pipeline complet pour UNE vidéo Mario Kart 8 Deluxe (format ghostsofsociety).

  vidéo -> images (5/s) -> tri des images de course -> suivi minimap
        -> labels gauche / tout_droit / droite -> figure de contrôle

Usage (depuis un répertoire de données local) :
    python3 tools/process_video.py videos/ghosts_flower_cup.webm

Résultats :
    frames/<nom>/            toutes les images extraites
    prepared/<nom>/road/     images recadrées sur la route (entrée du CNN)
    prepared/<nom>/minimap/  images de la minimap
    prepared/<nom>/index.csv, minimap_track.csv, minimap_labels.csv
    prepared/<nom>/check_trajectoires.png   à regarder : un circuit par course
"""
import argparse, csv, subprocess, sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
LABEL_ARGS = ["--a", "3", "--b", "8", "--threshold", "15"]  # réglage validé (≈85 %)


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def check_plot(prepared):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(prepared / "minimap_track.csv")))
    segs = sorted({int(r["segment"]) for r in rows})
    fig, ax = plt.subplots(1, len(segs), figsize=(3.5 * len(segs), 3.5), squeeze=False)
    for a, g in zip(ax[0], segs):
        pts = [(float(r["x"]), float(r["y"])) for r in rows if int(r["segment"]) == g]
        xs, ys = zip(*pts)
        a.scatter(xs, ys, c=range(len(xs)), s=3, cmap="viridis")
        a.invert_yaxis(); a.set_aspect("equal"); a.set_title(f"course {g} ({len(pts)} img)")
    plt.tight_layout(); plt.savefig(prepared / "check_trajectoires.png", dpi=70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--normalize", action="store_true",
                    help="vidéo plein écran 16:9 (ex. 1920x1080) : ramenée au format "
                         "de référence 1920x1012 avec bandes noires")
    ap.add_argument("--icon", type=Path, default=None,
                    help="modèle d'icône du joueur imposé (sinon détection auto)")
    a = ap.parse_args()
    name = a.name or a.video.stem
    frames = a.root / "frames" / name
    prepared = a.root / "prepared" / name
    frames.mkdir(parents=True, exist_ok=True)

    if not any(frames.glob("*.jpg")):
        vf = "fps=5,scale=1800:1012,pad=1920:1012:60:0" if a.normalize else "fps=5"
        run(["ffmpeg", "-loglevel", "error", "-i", a.video, "-vf", vf,
             "-q:v", "2", frames / f"{name}_%05d.jpg"])
    else:
        print(f"Images déjà extraites dans {frames}, étape sautée.")
    py = sys.executable
    run([py, TOOLS / "prepare_frames.py", frames, prepared])
    run([py, TOOLS / "track_minimap.py", frames, prepared] + ([a.icon] if a.icon else []))
    run([py, TOOLS / "minimap_labels.py", prepared, *LABEL_ARGS])
    try:
        check_plot(prepared)
    except ImportError:
        print("matplotlib absent : figure de contrôle non générée (pip3 install matplotlib)")
    print(f"\nTerminé. Regarde {prepared / 'check_trajectoires.png'} : "
          "chaque course doit dessiner un circuit fermé.")


if __name__ == "__main__":
    main()
