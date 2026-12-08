# Kartificial - Mario Kart AI Copilot

Dataset (images et labels) : https://drive.google.com/drive/folders/1tNVUVE-Yofwk_gwPlgE_Ovv5LK-IOcLc

**D3 DINOv2 release.** The historical D3 ensemble achieved 80.11% accuracy and
0.7903 macro-F1 on Kartificial's v3 P1 validation set. See the
[English D3 model and integration guide](ml/d3/README.md) for weights,
installation, inference and fine-tuning.

Prototype de **copilote vocal** pour aider des joueurs malvoyants à jouer à
*Mario Kart 8 Deluxe* : le système observe le jeu (à terme, une caméra iPhone
filme l'écran) et propose une instruction de direction. Projet EPFL ML4Science,
automne 2026.

```
Caméra / frame du jeu -> prétraitement -> modèle ML (P2) -> scores JSON
    -> Decision Engine (P3) -> filtrage / sélection des instructions -> voix
```

| Rôle | Responsabilité |
|---|---|
| **P1** | Collecte et annotation des images/vidéos, qualité et définition des labels |
| **P2 (ML)** | Datasets, baselines, modèles, entraînement, métriques, analyse d'erreurs, interface de prédiction, latence — **ce dépôt** (`ml/`) |
| **P3** | Capture caméra iPhone, intégration des prédictions, Decision Engine, filtrage temporel, voix |

## Ce que fait la partie ML

Classification de la direction en **3 classes** : `LEFT` (0), `STRAIGHT` (1),
`RIGHT` (2), à partir d'une image (ou d'une courte séquence). Pour la v3,
P1 déduit le label de la trajectoire à venir sur la minimap. Le modèle reçoit
l'image courante. Les frames sont extraites à **5 FPS**.

**Modèle de référence pour la démo** — ResNet18 spatial v3, graine 45.
Son checkpoint est disponible dans [`models/`](models/README.md), avec la
commande d'inférence et les résultats v3. Les expériences antérieures sur
le dataset v1 sont documentées dans [`docs/ML_EXPERIMENTS.md`](docs/ML_EXPERIMENTS.md).

## Structure du dépôt

```
ml/                  code ML (chaque fichier est documenté en en-tête)
  prepare_*.py         génération des CSV (sous-ensembles, dataset complet, cibles futures)
  dataset.py           dataset statique ; sequence_dataset.py : fenêtres temporelles
  train.py             entraînement statique (ResNet18 / EfficientNet-B0)
  temporal_model.py, train_temporal.py   modèle temporel (E6, E7)
  evaluate*.py, compare_temporal.py      évaluations (val uniquement)
  evaluate_future.py, baseline_persistence.py   prédiction anticipative
  predict.py, predict_sequence.py, benchmark.py  interface P3 et latence
  audit_labels.py      audit visuel des labels
tests/               74 tests automatisés (unittest)
docs/ML_EXPERIMENTS.md   registre des expériences et commandes
requirements.txt     dépendances (versions exactes)
data/, runs/         NON versionnés (images, CSV, checkpoints, résultats)
```

## Installation

Windows, Python 3.11, GPU NVIDIA recommandé (les résultats ont été obtenus sur
une RTX 4090 Laptop, CUDA 13.0).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch GPU (CUDA 13.0), puis le reste
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# Vérifier le GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Sans GPU : `pip install -r requirements.txt` seul fonctionne (entraînement très lent).

## Données

Le dataset (images + `labels.csv`) n'est **pas** dans le dépôt. Placez-le
n'importe où et passez son chemin en argument (`--root`) ; aucun chemin n'est
codé en dur. Les CSV de travail sont générés dans `data/subsets/` :

```powershell
$root = "<chemin vers kart_dataset>"      # dossier contenant labels.csv et images/

python -m ml.prepare_full --source "$root\labels.csv" --root "$root" --out data/subsets/full_v1_temporal.csv
```

Split **fixe par vidéo** (jamais frame par frame) : `mushroom`, `flower`, `star`
= train ; `special` = validation ; `egg` = test (réservé, non utilisé pour choisir
un modèle).

## Démarrage rapide

Toutes les commandes s'exécutent depuis la **racine** du dépôt (`python -m ml.<module>`).

```powershell
# 1. Entraîner la référence E0 (les valeurs par défaut de la CLI ne sont PAS celles d'E0 : les passer)
python -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --out runs/full_v1_baseline

# 2. Évaluer sur la validation
python -m ml.evaluate --csv data/subsets/full_v1.csv --root "$root" `
  --checkpoint runs/full_v1_baseline/best_model.pt

# 3. Prédire sur une image
python -m ml.predict --checkpoint runs/full_v1_baseline/best_model.pt `
  --image "$root\images\ghosts_special_cup\ghosts_special_cup_00368.jpg" --timestamp-s 1.0

# 4. Lancer les tests
python -m unittest discover -s tests -t . -v
```

Un entraînement produit dans `--out` : `config.json` (hyperparamètres),
`metrics.csv` (historique par époque) et `best_model.pt` (meilleur checkpoint
selon la macro-F1 de validation).

## Interface avec P3 (contrat JSON)

`ml.predict.MarioKartPredictor` renvoie **exactement 5 champs** (ne pas
l'enrichir sans accord avec P3) :

```json
{
  "timestamp_s": 12.40,
  "left": 0.08,
  "straight": 0.12,
  "right": 0.80,
  "checkpoint": "resnet18-v1"
}
```

- `timestamp_s` est fourni par l'appelant (le modèle n'a pas d'horloge).
- `left`/`straight`/`right` sont des sorties softmax, **pas des probabilités
  calibrées**.
- `checkpoint` est un identifiant de version à faire varier pour tracer les résultats.
- Le predictor charge la taille d'entrée et la normalisation **depuis le
  checkpoint** et gère les anciens checkpoints ResNet18 (sans clé `architecture`).

```python
from PIL import Image
from ml.predict import MarioKartPredictor

predictor = MarioKartPredictor("runs/full_v1_baseline/best_model.pt", checkpoint_id="resnet18-v1")
result = predictor.predict(Image.open("frame.jpg"), timestamp_s=12.4)
```

Une prédiction image par image n'est **pas** une annonce vocale : le rythme, la
stabilité et les seuils relèvent du Decision Engine (P3).

## Règles de travail

- **Ne jamais utiliser le split test pour choisir un modèle.** Les outils
  d'évaluation sont limités à `val`.
- Un répertoire `--out` **distinct** par expérience (un run existant n'est pas protégé).
- Aucune frame future en entrée d'un modèle ; labels et CSV existants jamais modifiés
  à la main (tout CSV dérivé est généré par un script).
- `data/` et `runs/` restent hors de Git (images, checkpoints, résultats lourds) ;
  les résultats à conserver sont consignés dans `docs/ML_EXPERIMENTS.md`.
