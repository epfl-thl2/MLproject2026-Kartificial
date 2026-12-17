# Évaluation finale sur le test historique v3

**17 décembre 2026 · EPFL CS-433 · 6 178 images sur six circuits réservés**

Le D3 complet obtient **78.62 %** d’accuracy et **0.7549** de macro-F1. Le FT3 seed 43 avec miroir, utilisé dans la démo live, atteint **77.84 %** et **0.7443**. Les sept configurations demandées étaient disponibles et ont été évaluées avec le protocole [figé à 2026-12-17T13:59:54.8996636+01:00](protocol_lock.json).

## Provenance et indépendance

- Le bilan P2 du 30 novembre 2026 contient déjà des résultats ResNet18 Hard sur le test v3, avec et sans masque. Le journal d’entraînement de ce checkpoint indique une sélection par le macro-F1 de validation, à l’époque 3. E01 décrit les métriques de test antérieures comme du contexte. Les documents examinés ne montrent pas une sélection par ces résultats, mais cette consultation antérieure empêche de certifier un test resté aveugle pour l’ensemble du projet. [Bilan P2](../../runs/p2_bilan_20261130/evaluation.json) · [E01](../../runs/e01_deep_error_analysis/REPORT.md)
- Les cinq configurations d’entraînement ResNet18 publiées indiquent la sélection par le macro-F1 de validation. Le code E03 utilise les images de validation pour comparer les ensembles ResNet18. Le code E04 sélectionne les époques sur le macro-F1 de validation. E05 décrit le choix du seed 43 et les comparaisons TTA sur ces mêmes 3 897 images. Aucune trace de sélection sur le test pour ces configurations n’a été trouvée dans les archives consultées. Ce constat est limité aux traces disponibles. [E03](../../runs/e03_ensemble_tta/REPORT.md) · [Entraînement E04](../../runs/e04_dinov2_spatial/training.py) · [E05](../../runs/e05_dinov2_multiseed_ensemble/REPORT.md)
- Le script a vérifié l’absence de recouvrement d’images et de circuits entre train (25 343 images, 29 circuits), validation (3 897, six) et test (6 178, six). Pour chaque ligne de validation et de test, la classe, l’angle, le circuit et les identifiants de capture correspondent au `labels.csv` du producteur v3. Les classes P1 restent LEFT, STRAIGHT et RIGHT. Les angles ne sont pas utilisés en inférence.
- Les sept modèles et règles étaient fixés avant consultation des scores de test. Aucun réentraînement ni ajustement ne fait partie de cette évaluation. Les valeurs de validation et de test du tableau proviennent du même évaluateur. La validation a été confrontée aux archives avant lecture des lignes du test.

Le rejeu reproduit exactement les six résultats de validation archivés. Le résultat Hard avec masque du bilan de novembre était de 65.49 % et 0.6207. Le rejeu actuel donne 65.49 % et 0.6207.

## Configurations et environnement

Exécution en FP32 sur NVIDIA GeForce RTX 4090 Laptop GPU, PyTorch 2.9.1+cu130, torchvision 0.24.1+cu130, NumPy 2.4.6 et Pillow 13.0.0. Les images P1 de 448 × 314 ont reçu les masques historiques Ghosts/NML, puis un redimensionnement bilinéaire et la normalisation prescrite. L’argmax utilise l’ordre LEFT, STRAIGHT, RIGHT. Les miroirs sont appliqués au tenseur prétraité, avec permutation LEFT/RIGHT. Les ensembles font la moyenne uniforme des probabilités. D3 utilise quatre seeds et les deux vues. L’ablation utilise les quatre vues originales. Le chemin de la démo calcule les deux vues du seed 43 avec le membre FT3 autonome. Les lots sont de taille 1 pour DINOv2 et 32 pour ResNet18.

Les fichiers attendus sont ceux du [commit publié](https://github.com/epfl-thl2/MLproject2026-Kartificial/tree/4542065c7db1cd9398c4bd69c6b67b6e3eb3d55d). Hard charge le seed 45 et Soft3 son checkpoint seed 45 dédié. L’ensemble ResNet18 charge les quatre checkpoints Hard 42–45. DINOv2 charge le backbone Meta et les deltas FT3 des seeds 42–45. Les empreintes sont consignées dans le [JSON de résultats](metrics.json).

## Comparaison validation / test

Δ correspond à test moins validation, en points de pourcentage pour l’accuracy et en unités de F1 pour le macro-F1. L’accuracy et le macro-F1 sont calculés sur toutes les images du split. Le macro-F1 donne le même poids aux trois classes.

| Modèle | Val. acc. | Val. macro-F1 | Test acc. | Test macro-F1 | Δ acc. (pp) | Δ macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Always STRAIGHT | 54.32 % | 0.2347 | 51.10 % | 0.2255 | -3.22 | -0.0092 |
| ResNet18 Hard | 68.33 % | 0.6637 | 65.49 % | 0.6207 | -2.84 | -0.0430 |
| ResNet18 Soft3 | 70.67 % | 0.6816 | 66.85 % | 0.6173 | -3.82 | -0.0643 |
| 4× ResNet18 + mirror TTA | 74.88 % | 0.7226 | 72.55 % | 0.6806 | -2.33 | -0.0420 |
| DINOv2 FT3 seed 43 + mirror TTA | 80.27 % | 0.7891 | 77.84 % | 0.7443 | -2.43 | -0.0448 |
| 4× DINOv2 FT3 sans miroir | 79.70 % | 0.7862 | 77.21 % | 0.7392 | -2.49 | -0.0470 |
| D3 complet · 4× FT3 + mirror TTA | 80.11 % | 0.7903 | 78.62 % | 0.7549 | -1.50 | -0.0354 |

[Tableau LaTeX](final_test_table.tex) · [Tableau CSV](validation_test.csv)

## Détail du test

### Précision, rappel et F1 par classe

Chaque cellule indique précision / rappel / F1. Une précision indéfinie faute de prédictions est comptée comme zéro.

| Modèle | LEFT | STRAIGHT | RIGHT |
| --- | --- | --- | --- |
| Always STRAIGHT | 0.0000 / 0.0000 / 0.0000 | 0.5110 / 1.0000 / 0.6764 | 0.0000 / 0.0000 / 0.0000 |
| ResNet18 Hard | 0.4668 / 0.5714 / 0.5139 | 0.7301 / 0.7276 / 0.7289 | 0.6607 / 0.5831 / 0.6194 |
| ResNet18 Soft3 | 0.5227 / 0.4949 / 0.5084 | 0.6855 / 0.8340 / 0.7525 | 0.7309 / 0.4959 / 0.5909 |
| 4× ResNet18 + mirror TTA | 0.6472 / 0.4967 / 0.5621 | 0.7291 / 0.8578 / 0.7882 | 0.7564 / 0.6369 / 0.6915 |
| DINOv2 FT3 seed 43 + mirror TTA | 0.6873 / 0.5910 / 0.6355 | 0.7914 / 0.8619 / 0.8252 | 0.7999 / 0.7462 / 0.7721 |
| 4× DINOv2 FT3 sans miroir | 0.6210 / 0.6303 / 0.6256 | 0.8142 / 0.8340 / 0.8240 | 0.7873 / 0.7497 / 0.7681 |
| D3 complet · 4× FT3 + mirror TTA | 0.6871 / 0.6172 / 0.6503 | 0.8076 / 0.8524 / 0.8294 | 0.7988 / 0.7718 / 0.7851 |

### Matrices de confusion

Lignes = vérité P1. Dans chaque triplet, les colonnes suivent l’ordre prédit LEFT, STRAIGHT, RIGHT.

| Modèle | LEFT réel | STRAIGHT réel | RIGHT réel |
| --- | --- | --- | --- |
| Always STRAIGHT | [0, 1071, 0] | [0, 3157, 0] | [0, 1950, 0] |
| ResNet18 Hard | [612, 275, 184] | [460, 2297, 400] | [239, 574, 1137] |
| ResNet18 Soft3 | [530, 435, 106] | [274, 2633, 250] | [210, 773, 967] |
| 4× ResNet18 + mirror TTA | [532, 415, 124] | [173, 2708, 276] | [117, 591, 1242] |
| DINOv2 FT3 seed 43 + mirror TTA | [633, 313, 125] | [197, 2721, 239] | [91, 404, 1455] |
| 4× DINOv2 FT3 sans miroir | [675, 257, 139] | [268, 2633, 256] | [144, 344, 1462] |
| D3 complet · 4× FT3 + mirror TTA | [661, 285, 125] | [212, 2691, 254] | [89, 356, 1505] |

### Erreurs de direction

Un faux virage est une prédiction de virage sur STRAIGHT. Un virage manqué est un virage prédit STRAIGHT. Une inversion est un échange LEFT/RIGHT. L’unité est l’image.

| Modèle | Correctes | Faux virages | Virages manqués | Inversions |
| --- | --- | --- | --- | --- |
| Always STRAIGHT | 3157 | 0 | 3021 | 0 |
| ResNet18 Hard | 4046 | 860 | 849 | 423 |
| ResNet18 Soft3 | 4130 | 524 | 1208 | 316 |
| 4× ResNet18 + mirror TTA | 4482 | 449 | 1006 | 241 |
| DINOv2 FT3 seed 43 + mirror TTA | 4809 | 436 | 717 | 216 |
| 4× DINOv2 FT3 sans miroir | 4770 | 524 | 601 | 283 |
| D3 complet · 4× FT3 + mirror TTA | 4857 | 466 | 641 | 214 |

### Six circuits réservés

Chaque cellule donne accuracy / macro-F1. Le [JSON agrégé](metrics.json) donne aussi les scores par classe, les matrices et les trois compteurs d’erreurs pour chaque paire modèle–circuit sur les deux splits.

| Circuit | Images | Always STRAIGHT | ResNet Hard | ResNet Soft3 | ResNet TTA | FT3 43 TTA | DINO sans miroir | D3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dragon Driftway | 1390 | 51.94 % / 0.2279 | 64.75 % / 0.5881 | 69.06 % / 0.6143 | 69.64 % / 0.6295 | 77.41 % / 0.7267 | 75.54 % / 0.7045 | 77.84 % / 0.7335 |
| Excitebike Arena | 701 | 76.89 % / 0.2898 | 81.60 % / 0.5207 | 77.03 % / 0.4838 | 84.02 % / 0.5436 | 90.16 % / 0.5888 | 90.73 % / 0.5933 | 91.16 % / 0.5974 |
| GCN Sherbet Land | 639 | 51.17 % / 0.2257 | 71.05 % / 0.6929 | 63.54 % / 0.5809 | 74.49 % / 0.7155 | 73.24 % / 0.6587 | 75.43 % / 0.7094 | 73.24 % / 0.6687 |
| GCN Yoshi Circuit | 1456 | 31.59 % / 0.1601 | 59.96 % / 0.5954 | 59.13 % / 0.5913 | 68.41 % / 0.6715 | 73.83 % / 0.7297 | 73.70 % / 0.7271 | 75.41 % / 0.7412 |
| Hyrule Circuit | 633 | 49.92 % / 0.2220 | 71.56 % / 0.6870 | 71.41 % / 0.6956 | 75.36 % / 0.7149 | 79.62 % / 0.7712 | 78.99 % / 0.7790 | 79.46 % / 0.7730 |
| Mute City | 1359 | 58.35 % / 0.2457 | 58.43 % / 0.5325 | 67.03 % / 0.5518 | 71.82 % / 0.6255 | 77.56 % / 0.7013 | 75.72 % / 0.6754 | 78.51 % / 0.7135 |

## Scientific paragraph

On the six circuit-held-out tracks (6,178 frames), the full D3 ensemble achieved 78.62% accuracy and 0.7549 macro-F1, compared with 80.11% and 0.7903 on the six historical validation tracks (3,897 frames). The live configuration, FT3 seed 43 with mirror TTA, achieved 77.84% accuracy and 0.7443 macro-F1 on the test split. For the four-member DINOv2 ensemble, mirroring changed test accuracy by +1.41 percentage points and macro-F1 by +0.0157. D3's per-circuit macro-F1 ranged from 0.5974 on Excitebike Arena to 0.7730 on Hyrule Circuit. D3 produced 466 false turns, 641 missed turns and 214 left/right inversions. The six circuits and the correlation between successive frames limit the precision and scope of this estimate. The P1 labels measure future player motion inferred from the minimap, so the evaluation measures agreement with that proxy at frame level. The historical test had previously been scored for ResNet18 Hard in a mask comparison. Checkpoints and evaluation rules for this run were fixed before the test results were inspected.

## Reproduction

Exécuter depuis la racine du dépôt historique avec le venv CUDA et la copie de données originale v3. Le worktree de release doit pointer vers le commit indiqué ci-dessus. Utiliser un nouveau chemin de sortie à chaque reproduction.

```powershell
$release = "$env:USERPROFILE/.codex/worktrees/final-submission/MLproject2026-Kartificial"
$dataset = "$env:USERPROFILE/Desktop/Kartificial/kart_dataset_v3_final/kart_dataset_v3"
$run = "output/final_independent_test_20261217"
$py = ".venv/Scripts/python.exe"
& $py -B "$run/evaluate_final.py" --release $release --dataset-root $dataset `
  --test-manifest data/subsets/kart_v3/test.csv --assets runs/e04_dinov2_spatial/assets `
  --output "$run/metrics-reproduction.json"
```

Les dépendances et les sources d’actifs figurent dans le [README publié](https://github.com/epfl-thl2/MLproject2026-Kartificial/blob/4542065c7db1cd9398c4bd69c6b67b6e3eb3d55d/README.md). Le script confronte les matrices et métriques à scikit-learn, vérifie que les matrices par circuit s’additionnent en la matrice globale et contrôle que les trois catégories d’erreurs totalisent toutes les décisions incorrectes. Seuls les agrégats sont exportés. CodeGraph a réindexé le périmètre D3 à la demande. La base partagée n’a pas pu être persistée dans le sandbox.
