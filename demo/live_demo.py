"""Kartificial - démo en direct : caméra (iPhone/webcam) -> écran redressé -> D3 -> son.

Lancer depuis la racine du dépôt (branche avec ml/d3) :
    python3 demo/live_demo.py                       # caméra 0, calibration des 4 coins
    python3 demo/live_demo.py --camera 1            # ex. l'iPhone (Caméra de continuité)
    python3 demo/live_demo.py --input course.mp4 --no-rectify   # plan B : une vidéo propre
    python3 demo/live_demo.py --dummy               # tester l'interface sans le modèle
Touches : Entrée/clic = START, c = recalibrer, m = couper le son, v = voix/bips, q = quitter.
"""
import argparse, math, os, shutil, subprocess, sys, tempfile, threading, time, wave
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_rectify import TARGET, OUT_W, OUT_H

LABELS = ("LEFT", "STRAIGHT", "RIGHT")            # model order
COLORS = ((235, 160, 60), (120, 200, 90), (60, 140, 245))  # BGR : bleu, vert, orange
W, H = 1280, 720
BG = (40, 30, 21)


# ---------------------------------------------------------------- modèle
class Predictor:
    """Renvoie les probabilités (gauche, tout droit, droite) pour une image plein écran 16:9."""

    def __init__(self, mode, source, geometry, device):
        self.source, self.geometry, self.mode = source, geometry, mode
        if mode == "dummy":
            return
        import torch
        from PIL import Image
        from ml.d3 import D3, load_individual
        from ml.d3.preprocess import preprocess_crop, road_crop
        self.torch, self.Image, self.prep, self.crop = torch, Image, preprocess_crop, road_crop
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        print(f"Loading the model ({mode}) on {device}...", flush=True)
        if mode == "full":
            self.model = D3.load(device=device)
        else:
            self.model = load_individual(43, device=device).eval()

    def __call__(self, frame_bgr):
        if self.mode == "dummy":
            t = time.time()
            p = np.array([max(0, math.sin(t)), 0.6, max(0, -math.sin(t))]) + 0.05
            return p / p.sum()
        torch = self.torch
        image = self.Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        crop = image if self.geometry == "crop" else self.crop(image, self.geometry)
        x = self.prep(crop, source=self.source).unsqueeze(0)
        try:
            return self._infer(x.to(self.device))
        except (RuntimeError, NotImplementedError) as e:
            if self.device == "cpu":
                raise
            print(f"The GPU ({self.device}) does not support an operation of the model: switching to the CPU.\n  ({e})", flush=True)
            self.model, self.device = self.model.to("cpu"), "cpu"
            return self._infer(x)

    def _infer(self, x):
        torch = self.torch
        with torch.inference_mode():
            if self.mode == "full":
                return self.model.probabilities(x)[0].float().cpu().numpy()
            a = self.model(x).softmax(-1)
            if self.mode == "mirror":
                a = (a + self.model(x.flip(-1)).softmax(-1)[:, [2, 1, 0]]) / 2
            return a[0].float().cpu().numpy()


# ---------------------------------------------------------------- sound
class Announcer:
    """Decides WHEN to speak (hysteresis on the probabilities) and plays the cue.

    Events: "left", "right", "straight", "left_again", "right_again".
    - a turn starts when its probability stays >= ENTER for `confirm` predictions in a row;
    - it ends when it stays < EXIT for `confirm` predictions (then "straight" if the turn lasted);
    - the same side again within AGAIN_S seconds after a turn ended -> "<side>_again".
    The newest cue always cuts the previous one. P3 can replace play() with his own voice."""

    ENTER, EXIT, AGAIN_S, MIN_TURN_S = 0.55, 0.35, 3.0, 0.25
    SWITCH, SWITCH_CONFIRM, EMA = 0.65, 4, 0.5      # left <-> right needs a strong, longer signal
    REPEAT_TURN_S, REPEAT_STRAIGHT_S = 3.0, 6.0     # remind the current direction if it lasts
    TICK_S, TICK_AFTER_CUE_S = 0.35, 0.6             # ticks while a turn lasts ('Voice + ticks' mode)
    STRONG = 0.75                                   # one very clear frame is enough (short chicanes)
    WORDS = {"left": "Left", "right": "Right", "straight": "Straight",
             "left_again": "Left again", "right_again": "Right again"}

    def __init__(self, confirm=2, voice_name="Samantha"):
        self.confirm, self.voice_name = confirm, voice_name
        self.state, self.pending, self.count = 1, None, 0      # 0 left, 1 straight, 2 right
        self.ema = None
        self.last_cue_time = time.time()
        self.turn_start = self.turn_end = 0.0
        self.last_turn = None
        self.last_event, self.proc = None, None
        self.muted, self.voice = False, False
        self.player = shutil.which("afplay") or shutil.which("aplay") or shutil.which("paplay")
        self.say = shutil.which("say")
        self.dir = Path(tempfile.mkdtemp(prefix="kart_sounds_"))
        self._write("left", [(880, 0, 0.14)])
        self._write("right", [(880, 1, 0.14)])
        self._write("left_again", [(880, 0, 0.09), (0, 0, 0.06), (880, 0, 0.09)])
        self._write("right_again", [(880, 1, 0.09), (0, 1, 0.06), (880, 1, 0.09)])
        self._write("straight", [(440, 2, 0.12)])
        self._write("tick_left", [(1300, 0, 0.035)])
        self._write("tick_right", [(1300, 1, 0.035)])
        self.ticks, self.last_tick = False, 0.0
        self.voice_files = {}
        if self.say:                                     # pre-render the words once: no synthesis delay later
            for event, words in self.WORDS.items():
                out = self.dir / f"voice_{event}.aiff"
                try:
                    subprocess.run([self.say, "-v", voice_name, "-r", "240", "-o", str(out), words],
                                   check=True, timeout=20, stderr=subprocess.DEVNULL)
                    self.voice_files[event] = out
                except Exception:
                    pass

    def _write(self, name, parts, rate=44100):
        chunks = []
        for freq, side, dur in parts:                   # side 0 left, 1 right, 2 both (softer)
            t = np.arange(int(rate * dur)) / rate
            tone = np.sin(2 * np.pi * freq * t) * np.hanning(len(t)) * (0.35 if side == 2 else 0.6) * (freq > 0)
            st = np.zeros((len(t), 2))
            if side in (0, 2): st[:, 0] = tone
            if side in (1, 2): st[:, 1] = tone
            chunks.append(st)
        data = (np.concatenate(chunks) * 32767).astype(np.int16)
        with wave.open(str(self.dir / f"{name}.wav"), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate); w.writeframes(data.tobytes())

    def reset(self):
        self.state, self.pending, self.count, self.last_turn, self.last_event = 1, None, 0, None, None
        self.ema = None
        self.last_cue_time = time.time()

    def play(self, event):
        if self.muted:
            return
        if self.proc and self.proc.poll() is None:      # newest cue wins
            self.proc.terminate()
        if self.voice and event in self.voice_files and self.player:
            self.proc = subprocess.Popen([self.player, str(self.voice_files[event])])
        elif self.voice and self.say:
            self.proc = subprocess.Popen([self.say, "-v", self.voice_name, "-r", "240", self.WORDS[event]],
                                         stderr=subprocess.DEVNULL)
        elif self.player:
            self.proc = subprocess.Popen([self.player, str(self.dir / f"{event}.wav")])

    def _target(self, probs):
        """Which state the probabilities point to, with hysteresis around the current state.
        A turn is kept while it is still the top class (or above EXIT and straight is not on top);
        it ends as soon as straight becomes the top class."""
        top = int(np.argmax(probs))
        if self.state != 1:
            other = 2 - self.state
            if probs[other] >= self.SWITCH:              # direct switch left <-> right (strict)
                return other
            if top == 1 or probs[self.state] < self.EXIT:
                return 1
            return self.state
        for side in (0, 2):
            if probs[side] >= self.ENTER and top == side:
                return side
        return 1

    def _reminder(self):
        """Same direction for a long time: say it again ("Right", "Straight")."""
        wait = self.REPEAT_STRAIGHT_S if self.state == 1 else self.REPEAT_TURN_S
        if time.time() - self.last_cue_time < wait:
            return None
        event = ("left", "straight", "right")[self.state]
        self.last_cue_time, self.last_event = time.time(), event
        self.play(event)
        return event

    def update(self, probs):
        event = self._decide(probs)
        self._tick()
        return event

    def _tick(self):
        """While a turn lasts, a short tick in the ear of the turn: keep turning while it ticks, silence = straight.
        It never cuts the voice (separate process) and waits a little after each spoken cue."""
        if not self.ticks or self.muted or self.state == 1:
            return
        now = time.time()
        if now - self.last_tick < self.TICK_S or now - self.last_cue_time < self.TICK_AFTER_CUE_S:
            return
        self.last_tick = now
        if self.player:
            subprocess.Popen([self.player, str(self.dir / ("tick_left.wav" if self.state == 0 else "tick_right.wav"))])

    def _decide(self, probs):
        # smooth the probabilities over time: a single uncertain frame cannot flip the decision
        probs = np.asarray(probs, float)
        self.ema = probs if self.ema is None else self.EMA * probs + (1 - self.EMA) * self.ema
        target = self._target(self.ema)
        raw_top, strong = int(np.argmax(probs)), False
        if self.state == 1 and raw_top != 1 and probs[raw_top] >= self.STRONG:
            target, strong = raw_top, True                # short but clear turn (chicane): fast path
        if target == self.state:
            self.pending, self.count = None, 0
            return self._reminder()
        self.count = self.count + 1 if target == self.pending else 1
        self.pending = target
        needed = self.SWITCH_CONFIRM if (target != 1 and self.state != 1) else (1 if strong else self.confirm)
        if self.count < needed:
            return None
        now, previous = time.time(), self.state
        self.state, self.pending, self.count = target, None, 0
        if target == 1:                                  # end of a turn
            self.turn_end, self.last_turn = now, previous
            event = "straight" if now - self.turn_start >= self.MIN_TURN_S else None
        else:
            side = "left" if target == 0 else "right"
            again = previous == 1 and self.last_turn == target and now - self.turn_end < self.AGAIN_S
            event = f"{side}_again" if again else side
            self.turn_start = now
        if event:
            self.last_event = event
            self.play(event)
        self.last_cue_time = now                         # a change of state also restarts the reminder clock
        return event


# ---------------------------------------------------------------- capture + inférence en fond
class Camera(threading.Thread):
    """Lit la caméra en continu et garde seulement la dernière image (aucun retard accumulé)."""

    def __init__(self, src, is_file):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {src} (try another number)")
        self.is_file = is_file
        self.delay = 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 30) if is_file else 0
        self.frame, self.running, self.flip = None, True, False

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue
            if self.flip:                               # mirrored camera: flip back
                frame = cv2.flip(frame, 1)
            self.frame = (frame, time.time())
            if self.delay:
                time.sleep(self.delay)
        self.cap.release()


class Brain(threading.Thread):
    """Prédit en boucle sur la dernière image redressée, au rythme --hz."""

    def __init__(self, cam, predictor, announcer, hz):
        super().__init__(daemon=True)
        self.cam, self.predict, self.announcer, self.period = cam, predictor, announcer, 1 / hz
        self.H = None
        self.result = None          # (probas, label, latence_ms)
        self.history = deque(maxlen=60)
        self.active = False
        self.error = None
        self.smooth = 0.0
        self.log = None

    def run(self):
        while True:
            start = time.time()
            if self.active and self.cam is not None and self.cam.frame is not None:
                frame, t_cap = self.cam.frame
                flat = cv2.warpPerspective(frame, self.H, (OUT_W, OUT_H)) if self.H is not None else frame
                if self.smooth > 0:                     # filmed screen: soften moire stripes and noise
                    flat = cv2.GaussianBlur(flat, (0, 0), self.smooth)
                try:
                    probs = self.predict(flat)
                except Exception as e:          # never let the thread die silently
                    import traceback; traceback.print_exc()
                    self.error = f"{type(e).__name__}: {e}"
                    time.sleep(1)
                    continue
                self.error = None
                label = int(np.argmax(probs))
                cue = self.announcer.update(probs)
                if self.log:
                    self.log.add(flat, probs, label, self.announcer.state, cue)
                self.result = (probs, label, (time.time() - t_cap) * 1000, flat)
                self.history.append(label)
            time.sleep(max(0, self.period - (time.time() - start)))


# ---------------------------------------------------------------- interface
def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s))), s


def text(img, s, xy, size=0.8, color=(235, 235, 235), bold=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)


def arrow(img, label, cx, cy, color):
    if label == 1:
        pts = [(0, -90), (60, -20), (25, -20), (25, 80), (-25, 80), (-25, -20), (-60, -20)]
    else:
        d = -1 if label == 0 else 1
        pts = [(d * 90, 0), (d * 20, -60), (d * 20, -25), (-d * 80, -25), (-d * 80, 25), (d * 20, 25), (d * 20, 60)]
    cv2.fillPoly(img, [np.int32([(cx + x, cy + y) for x, y in pts])], color, cv2.LINE_AA)


class App:
    def __init__(self, args):
        self.args = args
        try:
            self.cam = Camera(args.input if args.input else args.camera, bool(args.input))
        except RuntimeError as e:
            sys.exit(str(e))
        self.announcer = Announcer()
        self.brain = Brain(self.cam, Predictor(args.model, args.source, args.geometry, args.device),
                           self.announcer, args.hz)
        self.state, self.clicks, self.view = "home", [], (0, 0, 1.0)
        self.cam.start(); self.brain.start()
        cv2.namedWindow("Kartificial", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Kartificial", W, H)
        cv2.setMouseCallback("Kartificial", self.on_mouse)

    def on_mouse(self, event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.state == "home" and 490 <= x <= 790 and 420 <= y <= 500:
            self.start()
        elif self.state == "calib" and len(self.clicks) < 4:
            ox, oy, s = self.view
            self.clicks.append(((x - ox) / s, (y - oy) / s))

    def start(self):
        self.state = "live" if self.args.no_rectify else "calib"
        self.clicks = []
        self.brain.active = self.state == "live"

    def screen_home(self, c):
        text(c, "KARTIFICIAL", (410, 230), 2.2, (255, 255, 255), 4)
        text(c, "Mario Kart copilot for visually impaired players", (330, 290), 0.9, (190, 200, 210))
        cv2.rectangle(c, (490, 420), (790, 500), (60, 140, 245), -1, cv2.LINE_AA)
        text(c, "START", (575, 475), 1.4, (255, 255, 255), 3)
        text(c, "Point the phone at the screen, then click START (or Enter)", (300, 580), 0.7, (170, 180, 190))

    def screen_calib(self, c):
        if self.cam.frame is None:
            text(c, "Waiting for the camera...", (450, 360)); return
        img, s = fit(self.cam.frame[0], W - 40, H - 120)
        ox, oy = (W - img.shape[1]) // 2, 80
        self.view = (ox, oy, s)
        c[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        names = ["top-left", "top-right", "bottom-right", "bottom-left"]
        msg = f"Click the {names[len(self.clicks)]} corner of the game screen" if len(self.clicks) < 4 \
            else "Enter = confirm   r = restart"
        text(c, msg, (20, 50), 0.9, (255, 255, 255))
        pts = [(int(ox + x * s), int(oy + y * s)) for x, y in self.clicks]
        for p in pts:
            cv2.circle(c, p, 8, (60, 140, 245), -1, cv2.LINE_AA)
        if len(pts) == 4:
            cv2.polylines(c, [np.int32(pts)], True, (120, 200, 90), 2, cv2.LINE_AA)

    def screen_live(self, c):
        r = self.brain.result
        if r is None:
            text(c, "Loading...", (540, 360)); return
        probs, label, latency, flat = r
        img, _ = fit(flat, 820, 470)
        c[40:40 + img.shape[0], 30:30 + img.shape[1]] = img
        px = 880
        cv2.rectangle(c, (px, 40), (W - 30, 510), (60, 48, 36), -1)
        arrow(c, label, (px + W - 30) // 2, 190, COLORS[label])
        text(c, LABELS[label], (px + 30, 340), 1.5, COLORS[label], 4)
        for i, name in enumerate(LABELS):
            y = 390 + i * 38
            text(c, name, (px + 20, y + 18), 0.55, (200, 205, 210), 1)
            cv2.rectangle(c, (px + 160, y), (px + 340, y + 22), (90, 75, 60), -1)
            cv2.rectangle(c, (px + 160, y), (px + 160 + int(180 * probs[i]), y + 22), COLORS[i], -1)
            text(c, f"{probs[i]:.0%}", (px + 345, y + 18), 0.55, (220, 220, 220), 1)
        text(c, "History", (30, 560), 0.6, (190, 200, 210), 1)
        hist = list(self.brain.history)
        for i, l in enumerate(hist):
            x0 = 30 + i * (W - 60) // 60
            cv2.rectangle(c, (x0, 575), (x0 + (W - 60) // 60 - 2, 610), COLORS[l], -1)
        a = self.announcer
        status = f"latency {latency:.0f} ms   sound: {'mute' if a.muted else ('voice' if a.voice else 'beeps')}"
        text(c, status, (30, 660), 0.6, (170, 180, 190), 1)
        text(c, "c recalibrate   m mute   v voice/beeps   q quit", (W - 520, 660), 0.6, (170, 180, 190), 1)

    def run(self):
        while True:
            c = np.full((H, W, 3), BG, np.uint8)
            getattr(self, f"screen_{self.state}")(c)
            cv2.imshow("Kartificial", c)
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27):
                break
            if self.state == "home" and k in (13, 10):
                self.start()
            elif self.state == "calib":
                if k == ord("r"):
                    self.clicks = []
                elif k in (13, 10) and len(self.clicks) == 4:
                    self.brain.H = cv2.getPerspectiveTransform(np.float32(self.clicks), TARGET)
                    self.state, self.brain.active = "live", True
            elif self.state == "live":
                if k == ord("c") and not self.args.no_rectify:
                    self.brain.active, self.state, self.clicks = False, "calib", []
                elif k == ord("m"):
                    self.announcer.muted = not self.announcer.muted
                elif k == ord("v"):
                    self.announcer.voice = not self.announcer.voice
        self.cam.running = False
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--input", help="vidéo à la place de la caméra (plan B)")
    ap.add_argument("--no-rectify", action="store_true", help="image déjà propre (vidéo YouTube)")
    ap.add_argument("--model", choices=("fast", "mirror", "full", "dummy"), default="fast",
                    help="fast = 1 modèle (le plus rapide), full = D3 complet (4 modèles + miroir)")
    ap.add_argument("--dummy", action="store_true", help="interface sans modèle (test)")
    ap.add_argument("--source", choices=("nml", "ghosts"), default="nml")
    ap.add_argument("--geometry", default="fullscreen", choices=("auto", "reference", "fullscreen"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hz", type=float, default=8, help="prédictions par seconde")
    a = ap.parse_args()
    if a.dummy:
        a.model = "dummy"
    App(a).run()
