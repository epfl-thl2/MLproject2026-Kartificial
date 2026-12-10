"""Redresse l'écran de la télé filmé par une caméra (téléphone, webcam).

1) Calibration, une seule fois (caméra fixe) : on clique les 4 coins de l'écran
   dans l'ordre haut-gauche, haut-droite, bas-droite, bas-gauche.
       python3 screen_rectify.py calibrate --camera 0            # caméra en direct
       python3 screen_rectify.py calibrate --image photo.jpg     # ou une photo
   -> écrit corners.json
2) Ensuite, chaque image filmée est « dépliée » en 1920x1080 (format plein écran 16:9),
   prête pour le pipeline habituel (road_crop geometry='fullscreen', masque, modèle).
       from screen_rectify import Rectifier
       rect = Rectifier("corners.json"); flat = rect(frame_bgr)
   Vérification visuelle :
       python3 screen_rectify.py preview --camera 0
"""
import argparse, json, sys
import cv2
import numpy as np

OUT_W, OUT_H = 1920, 1080
TARGET = np.float32([[0, 0], [OUT_W - 1, 0], [OUT_W - 1, OUT_H - 1], [0, OUT_H - 1]])
NAMES = ["haut-gauche", "haut-droite", "bas-droite", "bas-gauche"]


class Rectifier:
    def __init__(self, corners_path="corners.json"):
        corners = np.float32(json.load(open(corners_path))["corners"])
        self.H = cv2.getPerspectiveTransform(corners, TARGET)

    def __call__(self, frame_bgr):
        return cv2.warpPerspective(frame_bgr, self.H, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)


def grab(args):
    if args.image:
        return cv2.imread(args.image)
    cap = cv2.VideoCapture(args.camera)
    for _ in range(10):  # laisser la caméra régler l'exposition
        ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Caméra illisible : essaie --camera 1")
    return frame


def calibrate(args):
    frame = grab(args)
    pts = []
    win = "Clique les 4 coins : " + ", ".join(NAMES) + "  (r = recommencer, Entrée = valider)"
    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        view = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, tuple(p), 8, (0, 0, 255), -1)
            cv2.putText(view, NAMES[i], (p[0] + 10, p[1] - 10), 0, 0.8, (0, 0, 255), 2)
        if len(pts) == 4:
            cv2.polylines(view, [np.int32(pts)], True, (0, 255, 0), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k in (13, 10) and len(pts) == 4:
            break
        if k == 27:
            sys.exit("Annulé")
    cv2.destroyAllWindows()
    json.dump({"corners": pts, "camera_size": [frame.shape[1], frame.shape[0]]}, open(args.out, "w"))
    cv2.imwrite(args.out.replace(".json", "_check.jpg"), Rectifier(args.out)(frame))
    print(f"OK -> {args.out} (+ image redressée de contrôle *_check.jpg)")


def preview(args):
    rect = Rectifier(args.out)
    cap = cv2.VideoCapture(args.camera)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Ecran redresse (q pour quitter)", cv2.resize(rect(frame), (960, 540)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "preview"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--image")
    ap.add_argument("--out", default="corners.json")
    a = ap.parse_args()
    calibrate(a) if a.mode == "calibrate" else preview(a)
