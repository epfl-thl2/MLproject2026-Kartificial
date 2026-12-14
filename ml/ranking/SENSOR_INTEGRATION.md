# Intégration de Ranking Sensor V3

**Configuration livrée** — échantillonnage à **8 Hz** (125 ms entre
observations), confirmation après **deux captures distinctes, valides,
consécutives et identiques**, reconnaissance **hybride V2** des rangs 1 à
12. Le seuil V2 reste à **0,50**, l'écart minimal à **0,06** et le départage
par couleur est inchangé. Le classement courant expire par défaut **600 ms**
après sa dernière capture valable. Le capteur publie un état silencieux.

## Installation et références

La configuration de référence a été testée avec Python 3.11, NumPy 2.4.6
et OpenCV 4.14.0.94. Dans un environnement dédié au capteur, depuis la
racine du dépôt ou de l'archive d'intégration.

```sh
python -m pip install -r ml/ranking/requirements-sensor.txt
```

Une application avec interface graphique peut utiliser la distribution
`opencv-python` à la place de la distribution `opencv-python-headless`.
Installer une seule distribution OpenCV dans le même environnement.
NumPy et OpenCV suffisent au capteur. Torch, DINOv2, les checkpoints D3 et
le système vocal appartiennent à d'autres composants.

- Garder `ml/ranking/samples/inventory.csv` dans son intégralité. Les
  **61 JPEG** nécessaires correspondent aux lignes `split=train`, avec
  les chemins relatifs d'origine `<rang>/<image>.jpg`. Par rang 1 à 12,
  la banque compte **8, 8, 6, 7, 5, 3, 2, 4, 4, 4, 5 et 5** références.
- Les lignes et images proviennent de `p3/mar` à `51e2b76`. La
  distribution d'intégration contient les références d'exécution. Les
  JPEG de validation et les doublons exclus sont utiles pour l'évaluation
  du dépôt complet.
- `RankSensor.load()` vérifie le SHA-256 de l'inventaire figé et celui
  de chaque JPEG d'entraînement avant de charger V2. Un fichier manquant
  ou altéré fait échouer le chargement. Passer `samples_dir=...` pour
  déployer cette même banque à un autre emplacement.

## Contrat de capture et de lecture

Alimenter le capteur avec la dernière image disponible toutes les
**125 ms**. Chaque observation garde son **timestamp de capture**, en
secondes dans la même horloge que le capteur. Une caméra plus lente ou
un worker occupé peut produire moins de nouvelles observations. Écarter
les doublons et éviter de rejouer une file de vieilles captures.

```python
from ml.ranking import RANK_SENSOR_HZ, RankSensor

sensor = RankSensor.load()
period_s = 1 / RANK_SENSOR_HZ

def on_sample(frame_bgr, captured_at):
    sensor.update(frame_bgr, captured_at)

def current_rank():
    return sensor.snapshot().current
```

- `update` reçoit un tableau NumPy `uint8` BGR de l'image du jeu plein
  écran 16:9 redressée. Utiliser `roi=True` si le HUD est déjà extrait.
  La ROI vaut **(1550, 840, 1915, 1075)** à 1920 × 1080 et se met
  à l'échelle de l'image. Effectuer cette extraction avant les crops
  routiers et les masques D3.
- `observe(Detection, captured_at)` accepte une prédiction V2 produite
  dans un worker séparé. `snapshot()` est une lecture indépendante qui
  ne bloque pas sur l'inférence. Le champ `current` contient
  `rank`, `confidence` et `timestamp`, ou `None` si aucun rang n'est
  actuellement valable. `valid` indique si `current` existe. Le score
  est celui de la dernière observation appuyant le rang.
- `last_confirmed` garde le dernier rang confirmé avec son score et son
  timestamp, y compris après invalidation. Seul `current` sert de rang
  actuel. Le consommateur peut lire cet état à son propre rythme et
  appliquer sa politique d'annonce.

L'API autonome utilise `time.monotonic` par défaut. Si le producteur
horodate les images avec `time.time`, charger le capteur avec
`clock=time.time`. `ml.ranking.feed.CameraRankFeed` fournit un worker à
8 Hz. Son producteur `latest_capture()` renvoie
`(frame_bgr, captured_at, epoch, transform)` ou `None` pendant une
interruption. Incrémenter `epoch` lorsqu'une capture redémarre.
`transform` est l'homographie source→jeu 1920 × 1080, ou `None` pour une
image déjà redressée.

```python
from ml.ranking.feed import CameraRankFeed

feed = CameraRankFeed(sensor, latest_capture)
feed.start()
# À l'arrêt de la capture
feed.stop()
feed.join()
```

Dans l'application P3, raccorder `latest_capture` à la dernière trame de
capture, en amont des traitements propres à D3. Le gestionnaire vocal peut
lire `sensor.snapshot().current` au moment où sa politique prévoit une
annonce. Une valeur `None` indique que le rang courant est indisponible.
La cadence de direction, les priorités et la répétition des annonces restent
des décisions du gestionnaire vocal. Pour changer de session, appeler
`sensor.reset()` avant de reprendre la capture.

## Quand le rang courant devient indisponible

| Situation | Effet |
|---|---|
| Démarrage ou première observation valide | `waiting` puis `pending`. Il faut une deuxième observation concordante. |
| Observation V2 `UNKNOWN` | `unknown`. Le rang courant est retiré et la confirmation en cours est annulée. |
| Nouveau rang différent du dernier confirmé | `transition`. L'ancien rang disparaît de `current` dès cette observation. |
| Pas de nouvelle capture assez fraîche | `stale` à la lecture, dès 600 ms. Le rang historique reste lisible. |
| Coupure connue, changement de cadrage, reprise avec discontinuité | Appeler `interrupt()` au moment de la coupure, ou passer `discontinuity=True` avec la première capture du nouveau segment. Une nouvelle série de deux observations est requise. |
| Nouvelle session de capture | `reset()` efface aussi l'historique et invalide les inférences en cours. |

À 8 Hz, le rejeu existant a donné **96,0 % de disponibilité**, **26/28
changements valides**, **0,167 / 0,275 s** de délai P50/P95 et **7,50 /
12,77 ms** de latence ROI + V2 + publication. Ces mesures restent celles
de la vidéo liée aux références P3. **La validation indépendante des 12
rangs et les performances sur téléphone restent à confirmer.**

Pour vérifier le module publié sur P2, depuis la racine du dépôt.

```sh
python -m unittest tests.test_ranking_sensor
```
