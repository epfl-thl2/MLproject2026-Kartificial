"""Generate every spoken cue once with ElevenLabs, so the demo plays files offline.

Usage (the key stays in your shell, never in the repo):
    export ELEVENLABS_API_KEY=...        # ElevenLabs > Settings > API keys
    python demo_try/make_voice_elevenlabs.py --voice-id <VOICE_ID> [--takes 3] [--only left,right]

Writes demo_try/voice_eleven/<key>_t<n>.mp3 (several takes per cue: listen, keep the best
as <key>.mp3). Uses only the standard library.
"""
import argparse, json, os, pathlib, sys, time, urllib.request, urllib.error

# Final list validated by the team (14/12). Keys = file names the demo will play.
# Turn cues: short and identical every time (no tags), so the player reacts instantly.
TURNS = {
    "voice_left": "Left!",
    "voice_right": "Right!",
    "voice_hold_left": "Hold left!",
    "voice_hold_right": "Hold right!",
    "voice_straight": "Straight!",
}
# Places: said every 20-30 s. Plain by default, 4 fun specials used now and then.
_ORD = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
RANKS = {f"rank_{i}": f"You're in {w} place." for i, w in enumerate(_ORD, 1)}
RANKS.update({
    "rank_1_special": "[excited] First place! You're the king!",
    "rank_2_special": "[excited] Second! Push, push, push!",
    "rank_12_special": "[excited] Last place! Fight back!",
    "rank_7_siuu": "[excited] You're seventh... [shouts] SIUUUU!",   # once per race
})
# Items: said when the item changes. Same ids as hud_item.PHRASES.
_SIMPLE = {
    "banana": "a banana", "triple_banana": "triple bananas",
    "green_shell": "a green shell", "triple_green_shell": "three green shells",
    "red_shell": "a red shell", "triple_red_shell": "three red shells",
    "mushroom": "a mushroom", "triple_mushroom": "triple mushrooms",
    "golden_mushroom": "a golden mushroom", "bobomb": "a Bob-omb", "blooper": "a Blooper",
    "lightning": "lightning", "fire_flower": "a fire flower", "boomerang": "a boomerang",
    "piranha_plant": "a piranha plant", "crazy_eight": "the crazy eight", "boo": "a Boo",
    "coin": "a coin",
}
ITEMS = {f"item_{k}": f"You got {v}." for k, v in _SIMPLE.items()}
ITEMS.update({
    "item_star": "[excited] Star! You're invincible!",
    "item_bullet": "[excited] Bullet Bill! Sit back and fly!",
    "item_blue_shell": "[excited] Blue shell! Take out the leader!",
    "item_super_horn": "[excited] Super horn! Blast that blue shell!",
})
CUES = {**TURNS, **RANKS, **ITEMS}

def tts(key, voice_id, text, model):
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
    body = json.dumps({"text": text, "model_id": model}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice-id", required=True)
    ap.add_argument("--model", default="eleven_v3")
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--only", default="", help="comma-separated keys or prefixes, e.g. voice_,rank_1")
    a = ap.parse_args()
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("Set ELEVENLABS_API_KEY in your shell first.")
    out = pathlib.Path(__file__).parent / "voice_eleven"
    out.mkdir(exist_ok=True)
    only = [s for s in a.only.split(",") if s]
    todo = {k: v for k, v in CUES.items() if not only or any(k.startswith(o) for o in only)}
    print(f"{len(todo)} cues x {a.takes} takes -> {out}  (~{sum(len(v) for v in todo.values()) * a.takes} characters)")
    for name, text in todo.items():
        for t in range(1, a.takes + 1):
            path = out / f"{name}_t{t}.mp3"
            if path.exists():
                continue
            try:
                path.write_bytes(tts(key, a.voice_id, text, a.model))
                print("ok ", path.name, "|", text)
            except urllib.error.HTTPError as e:
                sys.exit(f"ElevenLabs error {e.code}: {e.read()[:300]!r}")
            time.sleep(0.3)
    print("Done. Listen with:  afplay demo_try/voice_eleven/voice_left_t1.mp3")

if __name__ == "__main__":
    main()
