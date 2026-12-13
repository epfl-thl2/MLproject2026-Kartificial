"""Kartificial - demo_try web interface (UX test: no Straight, earlier turns).

Run from the repository root (needs ml/d3):
    python demo_try/web_demo.py                     # then open http://localhost:8000
    python demo_try/web_demo.py --input race.mp4
    python demo_try/web_demo.py --dummy
Same pipeline as demo-live, with a different Announcer (see demo_try/README.md).
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import live_demo as L
from screen_rectify import TARGET, OUT_W, OUT_H

WEB = Path(__file__).resolve().parent / "web"
VIEW_W, VIEW_H = 960, 540                      # size of the streamed images
SCALE = np.diag([VIEW_W / OUT_W, VIEW_H / OUT_H, 1.0])


def order_corners(pts):
    """Put 4 clicked points in the order top-left, top-right, bottom-right, bottom-left,
    whatever the click order (a wrong order would mirror the image and swap left/right)."""
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    ordered = np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])
    return ordered if len({tuple(p) for p in ordered.tolist()}) == 4 else pts


class SessionLog:
    """Writes logs/session_<time>/predictions.csv and a small jpg of each frame the model saw,
    so a test can be reviewed afterwards (what it saw, what it predicted, what it said)."""

    def __init__(self, root):
        self.dir = Path(root) / time.strftime("session_%Y%m%d_%H%M%S")
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.file = open(self.dir / "predictions.csv", "w", buffering=1)
        self.file.write("t_s,frame,p_left,p_straight,p_right,top,state,cue\n")
        self.t0, self.n = time.time(), 0

    def add(self, flat, probs, top, state, cue):
        self.n += 1
        name = f"{self.n:05d}.jpg"
        cv2.imwrite(str(self.dir / "frames" / name), cv2.resize(flat, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        p = ",".join(f"{x:.3f}" for x in probs)
        self.file.write(f"{time.time() - self.t0:.2f},{name},{p},{top},{state},{cue or ''}\n")


class Demo:
    def __init__(self, args):
        self.args = args
        self.cam = self.H = self.brain = self.predictor = None
        self.error, self.skip_calibration = None, False
        self.announcer = L.Announcer(voice_name=args.voice_name)
        self.cameras = self._probe()
        threading.Thread(target=self._load_model, daemon=True).start()

    # ---------- setup
    def _probe(self):
        found = []
        for i in range(4):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append({"id": str(i), "name": f"Camera {i}" + (" (often the iPhone)" if i == 1 else "")})
            cap.release()
        if self.args.input:
            found.append({"id": "video", "name": f"Video: {Path(self.args.input).name} (plan B)"})
        return found

    def _load_model(self):
        try:
            self.predictor = L.Predictor(self.args.model, self.args.source, self.args.geometry, self.args.device)
            print(f"Model ready on {getattr(self.predictor, 'device', 'cpu')}", flush=True)
        except Exception as e:                 # shown on the home screen
            self.error = f"Model: {e}"

    # ---------- actions
    def start(self, camera, sound):
        self.stop()
        self.set_sound(sound)
        is_video = camera == "video"
        crop = getattr(self.args, "crop", None)
        self.cam = L.Camera(self.args.input if is_video else int(camera), is_video, crop=crop if is_video else None)
        if is_video and self.args.input_start:
            self.cam.cap.set(cv2.CAP_PROP_POS_MSEC, self.args.input_start * 1000)
        self.cam.flip = self.args.flip
        self.cam.start()
        self.H = None
        # Cropped letterbox videos are already a clean 1920x1080 game frame
        self.skip_calibration = is_video and (crop is not None or not self.args.rectify_video)
        return {"ok": True, "skip_calibration": self.skip_calibration}

    def calibrate(self, corners):
        frame = self.cam.frame[0]
        h, w = frame.shape[:2]
        pts = order_corners(np.float32([[x * w, y * h] for x, y in corners]))
        self.H = cv2.getPerspectiveTransform(pts, TARGET)
        return {"ok": True}

    def go(self):
        if self.predictor is None:
            raise RuntimeError("The model is still loading, try again in a few seconds")
        if self.brain is None:
            self.brain = L.Brain(self.cam, self.predictor, self.announcer, self.args.hz)
            self.brain.start()
        self.brain.cam, self.brain.H = self.cam, self.H
        self.brain.smooth = self.args.smooth if self.H is not None else 0.0   # only for filmed screens
        self.brain.history.clear()
        self.brain.log = SessionLog(self.args.log_dir) if self.args.log_dir else None
        if self.brain.log:
            print(f"Logging this session to {self.brain.log.dir}", flush=True)
        self.brain.result = None
        self.announcer.reset()
        if getattr(self.brain, "item_announcer", None):
            self.brain.item_announcer.detector.reload()
            self.brain.item_announcer.reset()
            self.brain.pending_item = None
            n = sum(len(v) for v in self.brain.item_announcer.detector.templates.values())
            print(f"Item templates loaded: {n} images, {list(self.brain.item_announcer.detector.templates)}", flush=True)
        if getattr(self.brain, "rank_announcer", None):
            self.brain.rank_announcer.detector.reload()
            self.brain.rank_announcer.reset()
            self.brain.pending_rank = None
            n = sum(len(v) for v in self.brain.rank_announcer.detector.templates.values())
            print(f"Rank templates loaded: {n} images, {list(self.brain.rank_announcer.detector.templates)}", flush=True)
        self.brain.active = True
        return {"ok": True}

    def pause(self):
        if self.brain:
            self.brain.active = False
        return {"ok": True}

    def stop(self):
        self.pause()
        if self.cam:
            self.cam.running = False
            self.cam = None
        return {"ok": True}

    def flip(self):
        if self.cam:
            self.cam.flip = not self.cam.flip
        return {"ok": True, "flip": bool(self.cam and self.cam.flip)}

    def set_sound(self, mode):
        self.announcer.muted = mode == "mute"
        self.announcer.voice = mode == "voice"
        return {"ok": True}

    # ---------- data for the page
    def state(self):
        s = {"ready": self.predictor is not None, "error": self.error or (self.brain and self.brain.error), "cameras": self.cameras,
             "running": bool(self.brain and self.brain.active), "hz": self.args.hz,
             "sound": "mute" if self.announcer.muted else ("voice" if self.announcer.voice else "beeps")}
        if self.brain and self.brain.result:
            probs, label, latency, _ = self.brain.result
            s.update(probs=[round(float(p), 4) for p in probs], label=label, latency=round(latency),
                     history=list(self.brain.history), state=self.announcer.state, event=self.announcer.last_event)
            ia = getattr(self.brain, "item_announcer", None)
            if ia is not None:
                s["item"] = ia.last_raw
                s["item_score"] = round(float(ia.last_score), 3)
                s["item_pending"] = self.brain.pending_item
            ra = getattr(self.brain, "rank_announcer", None)
            if ra is not None:
                s["rank"] = ra.last_raw
                s["rank_score"] = round(float(ra.last_score), 3)
                s["rank_pending"] = self.brain.pending_rank
        return s

    def view(self, kind):
        if not self.cam or self.cam.frame is None:
            return None
        frame = self.cam.frame[0]
        if kind == "flat" and self.H is not None:
            return cv2.warpPerspective(frame, SCALE @ self.H, (VIEW_W, VIEW_H))
        h, w = frame.shape[:2]
        s = VIEW_W / w
        return cv2.resize(frame, (VIEW_W, int(h * s)))


def handler(demo):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                return self.send_json(demo.state())
            if path in ("/stream/raw.mjpg", "/stream/flat.mjpg"):
                return self.stream(path.split("/")[2].split(".")[0])
            file = WEB / ("index.html" if path == "/" else path.lstrip("/"))
            if file.resolve().parent != WEB or not file.is_file():
                return self.send_error(404)
            body = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", {".html": "text/html; charset=utf-8", ".css": "text/css",
                                              ".js": "text/javascript"}.get(file.suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            actions = {
                "/api/start": lambda: demo.start(body.get("camera", "0"), body.get("sound", "beeps")),
                "/api/calibrate": lambda: demo.calibrate(body["corners"]),
                "/api/go": demo.go, "/api/pause": demo.pause, "/api/stop": demo.stop, "/api/flip": demo.flip,
                "/api/sound": lambda: demo.set_sound(body.get("mode", "beeps")),
            }
            if self.path not in actions:
                return self.send_error(404)
            try:
                self.send_json(actions[self.path]())
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)}, 400)

        def stream(self, kind):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    img = demo.view(kind)
                    if img is not None:
                        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 20)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="recorded video offered as a source (plan B)")
    ap.add_argument("--input-start", type=float, default=0, help="start the recorded video at this second")
    ap.add_argument("--crop", help="letterbox crop x0,y0,x1,y1 then resize to 1920x1080 (e.g. 0,184,3420,2106)")
    ap.add_argument("--rectify-video", action="store_true", help="the recorded video is camera footage: calibrate it")
    ap.add_argument("--model", choices=("fast", "mirror", "full", "dummy"), default="mirror")
    ap.add_argument("--dummy", action="store_true", help="interface only, no model")
    ap.add_argument("--source", choices=("nml", "ghosts"), default="nml")
    ap.add_argument("--geometry", default="fullscreen", choices=("auto", "reference", "fullscreen"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hz", type=float, default=8)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-dir", default=str(Path.home() / "kart-data" / "demo_logs"),
                    help="where to save each session (predictions + frames); empty = no log")
    ap.add_argument("--smooth", type=float, default=1.5, help="blur (pixels) applied to a filmed screen against moire, 0 = off")
    ap.add_argument("--flip", action="store_true", help="the camera image is mirrored: flip it back")
    ap.add_argument("--voice-name", default="Samantha", help="macOS voice (say -v '?' lists them)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.dummy:
        a.model = "dummy"
    if a.crop:
        from collect_items import parse_crop
        a.crop = parse_crop(a.crop)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(Demo(a)))
    url = f"http://localhost:{a.port}"
    print(f"Kartificial: open {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
