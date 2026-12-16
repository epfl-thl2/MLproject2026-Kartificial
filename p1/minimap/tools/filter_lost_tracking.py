"""Remove labels computed from a lost minimap track (v5 -> v5.1).

A label at frame t uses the smoothed icon positions from t-3 to t+10 frames. If, in that window,
one tracked position has a match score < 0.6 (icon not found) or jumps > 30 px from the previous
frame (impossible at kart speed, ~5 px/frame), the label is dropped.
Usage: python3 tools/filter_lost_tracking.py labels.csv pistes.csv OUT_DIR
"""
import collections, csv, glob, sys
from pathlib import Path
import numpy as np

MIN_SCORE, MAX_JUMP, BEFORE, AFTER = 0.6, 30, 3, 10


def flagged_frames():
    bad = set()
    for f in glob.glob('prepared/*/minimap_track.csv'):
        by = collections.defaultdict(list)
        for x in csv.DictReader(open(f)):
            by[x['segment']].append(x)
        for rows in by.values():
            sc = np.array([float(x['score']) for x in rows])
            xy = np.array([[float(x['x']), float(x['y'])] for x in rows])
            lost = (sc < MIN_SCORE) | np.r_[False, np.linalg.norm(np.diff(xy, axis=0), axis=1) > MAX_JUMP]
            for i, x in enumerate(rows):
                if lost[max(0, i - BEFORE):i + AFTER + 1].any():
                    bad.add(x['frame'])
    return bad


def main(labels_csv, pistes_csv, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(labels_csv)))
    head = list(rows[0].keys())
    bad = flagged_frames()
    keep = [r for r in rows if r['image'].split('/')[-1] not in bad]
    drop = [r for r in rows if r['image'].split('/')[-1] in bad]
    with open(out / 'labels.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, head); w.writeheader(); w.writerows(keep)
    with open(out / 'removed_lost_tracking.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, head); w.writeheader(); w.writerows(drop)
    old = list(csv.DictReader(open(pistes_csv)))
    agg = collections.OrderedDict((p['piste'], {'coupe': p['coupe'], 'videos': [], 'n': 0, 'gauche': 0, 'tout_droit': 0, 'droite': 0}) for p in old)
    for r in keep:
        d = agg[r['piste']]
        if r['video'] not in d['videos']: d['videos'].append(r['video'])
        d['n'] += 1; d[r['label']] += 1
    with open(out / 'pistes.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['piste', 'coupe', 'nb_videos', 'videos', 'nb_images', 'gauche', 'tout_droit', 'droite'])
        for p, d in agg.items():
            w.writerow([p, d['coupe'], len(d['videos']), ' + '.join(d['videos']), d['n'], d['gauche'], d['tout_droit'], d['droite']])
    print(f'{len(rows)} -> {len(keep)} labels ({len(drop)} removed), {len(agg)} tracks')


if __name__ == '__main__':
    main(*sys.argv[1:4])
