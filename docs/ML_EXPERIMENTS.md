# Kartificial — Registre des expériences ML (P2)

Comparatif de **tous les modèles essayés depuis le début**, protocole,
commandes exactes pour reproduire chaque entraînement et chaque évaluation.

- **Responsable :** P2 (Machine Learning) — EPFL ML4Science, automne 2026.
- **État :** phase expérimentale terminée (E0 à E9, F1/F2). **Aucun modèle final
  n'est encore sélectionné** et **le split test n'a jamais été évalué.**
- **Modèle de référence provisoire (direction immédiate) :** **E0**, ResNet18
  statique (`runs/full_v1_baseline/best_model.pt`).

> **Comment lire les chiffres.** Tout est mesuré sur le split de **validation**
> (une seule vidéo, `ghosts_special_cup`, quatre circuits), avec **une seule
> exécution par configuration (seed 42)**. Les frames voisines sont très
> corrélées : des écarts de quelques millièmes de macro-F1 ne sont pas
> significatifs. Les chiffres sont exacts ; leur interprétation est prudente.

## Sommaire

1. [Protocole expérimental](#1-protocole-expérimental)
2. [Données](#2-données)
3. [Comparatif global — direction immédiate](#3-comparatif-global--direction-immédiate)
4. [Détail de chaque expérience](#4-détail-de-chaque-expérience)
5. [Comparaison appariée E0 / E6 / E7](#5-comparaison-appariée-e0--e6--e7)
6. [Prédiction anticipative (F1, F2)](#6-prédiction-anticipative-f1-f2)
7. [Constats transversaux et limites](#7-constats-transversaux-et-limites)
8. [Commandes — reproduire les entraînements](#8-commandes--reproduire-les-entraînements)
9. [Commandes — évaluer et analyser](#9-commandes--évaluer-et-analyser)
10. [Où sont les résultats](#10-où-sont-les-résultats)
11. [Statut et suite](#11-statut-et-suite)

---

## 1. Protocole expérimental

| Élément | Choix |
|---|---|
| **Tâche** | Classification à 3 classes : `LEFT` (0), `STRAIGHT` (1), `RIGHT` (2) |
| **Définition du label** | Direction que le joueur doit prendre **à l'instant de l'image** (confirmé), pas une seconde plus tard |
| **Cadence** | **5 FPS**, images consécutives (confirmé) : 1 frame = 0,2 s |
| **Split** | **Fixe par vidéo**, jamais frame par frame (évite la fuite de scènes quasi identiques) |
| **Train** | `ghosts_mushroom_cup`, `ghosts_flower_cup`, `ghosts_star_cup` |
| **Validation** | `ghosts_special_cup` (sert à comparer et sélectionner les modèles) |
| **Test** | `ghosts_egg_cup` — **jamais utilisé** pour sélectionner ou comparer un modèle |
| **Métrique principale** | **Macro-F1** (moyenne non pondérée des F1 des 3 classes) ; accuracy en complément |
| **Sélection du checkpoint** | Meilleure macro-F1 de validation : `val_f1 > best + min_delta` (`min_delta` = 0,001) |
| **Arrêt anticipé** | `patience` = 3 époques sans amélioration (maximum 12 époques) |
| **Réglages communs** | ImageNet, AdamW (LR 1e-4, weight decay 1e-4), `CrossEntropyLoss`, batch 32, 224×224, seed 42 |
| **Matériel** | Windows 11, NVIDIA RTX 4090 Laptop GPU (16 Go), Python 3.11.9, torch 2.9.1+cu130, torchvision 0.24.1 |

Garde-fous codés : refus d'une vidéo présente dans deux splits ; évaluation
(`ml.evaluate*`, `ml.compare_temporal`) fixée à `val` et outils anticipatifs et
d'audit (`prepare_future`, `evaluate_future`, `baseline_persistence`,
`audit_labels`) limités à `train`/`val` ; aucune frame future fournie en entrée
d'un modèle.

**Limites assumées :** un seul run par configuration (pas de variance entre
graines), une seule vidéo de validation, déterminisme GPU non garanti bit à
bit, labels non audités quantitativement (voir [§7](#7-constats-transversaux-et-limites)).

## 2. Données

Source : `labels.csv` (5 compilations de ghost runs). Les labels `ambigu` sont
exclus. Mapping : `gauche → LEFT`, `tout_droit → STRAIGHT`, `droite → RIGHT`.

### 2.1 Dataset complet statique (`data/subsets/full_v1.csv`, 14 875 images)

| Split | LEFT | STRAIGHT | RIGHT | Total |
|---|---:|---:|---:|---:|
| Train | 1 761 | 4 935 | 1 847 | **8 543** |
| Validation | 752 | 1 720 | 817 | **3 289** |
| Test (non utilisé) | 453 | 1 660 | 930 | 3 043 |

STRAIGHT = 57,8 % du train. **B0** (toujours STRAIGHT) atteint donc ~52 %
d'accuracy mais seulement ~0,23 de macro-F1 sur la validation : l'accuracy
seule est trompeuse, d'où le choix de la macro-F1.

### 2.2 Fichiers dérivés (tous générés, jamais modifiés à la main)

| Fichier | Contenu | Cibles (train / val) |
|---|---|---|
| `full_v1.csv` | Dataset complet (sans colonne `piste`) | 8 543 / 3 289 |
| `full_v1_temporal.csv` | Mêmes lignes + `piste` (circuit) | 8 543 / 3 289 |
| fenêtres temporelles, stride 1 (E6) | 3 frames consécutives, cible = dernière | 8 519 / 3 281 |
| fenêtres temporelles, stride 2 (E7) | 3 frames espacées de 2, cible = dernière | 8 495 / 3 273 |
| `full_v1_future_h2.csv` (F1) | image *i*, cible = label de *i*+2 (0,4 s) | 8 519 / 3 281 |
| `full_v1_future_h5.csv` (F2) | image *i*, cible = label de *i*+5 (1 s) | 8 483 / 3 269 |

Les fenêtres perdent les premières frames de chaque circuit (2 par circuit en
stride 1, 4 en stride 2) ; les CSV anticipatifs perdent les `h` dernières
frames de chaque circuit. Aucun trou n'existe dans les données (vérifié) : une
séquence ne traverse jamais un circuit, une vidéo ou un split.

### 2.3 Sous-ensembles préliminaires

`local_v1.csv` (1 000 train / 300 val / 300 test) et `local_5k.csv` (5 000 train,
mêmes val/test) ont servi à valider le pipeline. Leur validation (300 images)
est différente : **leurs chiffres ne sont pas comparables** au dataset complet.

## 3. Comparatif global — direction immédiate

Validation complète (**3 289 images**), sauf indication. Chiffres « réévalués »
avec `ml.evaluate` à partir du checkpoint retenu. `Rappel L/S/R` = rappel de
LEFT / STRAIGHT / RIGHT.

| ID | Modèle / variante | Époque retenue / exécutées | Paramètres | Acc. val | **Macro-F1 val** | Rappel L / S / R | Acc. train |
|---|---|---:|---:|---:|---:|---|---:|
| B0 | Classe majoritaire (STRAIGHT) | — | 0 | 0,5230 | 0,229 | 0 / 1 / 0 | — |
| **E0** | **ResNet18 statique, ImageNet, tout entraîné** | 4 / 7 | 11 178 051 | **0,6406** | **0,5969** | 0,516 / 0,766 / 0,492 | 0,983 |
| E1 | E0 + augmentation (ColorJitter + flou) | 4 / 7 | 11 178 051 | 0,6288 | 0,5502 | 0,336 / 0,853 / 0,425 | 0,981 |
| E2 | E0 + class weights | 6 / 9 | 11 178 051 | 0,6126 | 0,5765 | 0,565 / 0,704 / 0,464 | 0,989 |
| E3 | Gel 2 époques puis dégel (LR / 10) | 7 / 10 | 11 178 051 | 0,6212 | 0,5743 | 0,483 / 0,743 / 0,492 | 0,967 |
| E5 | E0 en 168×299 (ratio paysage) | 3 / 6 | 11 178 051 | 0,6096 | 0,5664 | 0,557 / 0,719 / 0,428 | 0,972 |
| E6 † | ResNet18 temporel, 3 frames, stride 1 | 1 / 4 | 11 570 755 | 0,6340 | 0,5982 | 0,446 / 0,728 / 0,610 | 0,821 |
| E7 † | ResNet18 temporel, 3 frames, stride 2 | 2 / 5 | 11 570 755 | 0,5820 | 0,5301 | 0,427 / 0,725 / 0,426 | 0,926 |
| E8 | ResNet18, `layer4` + `fc` seulement | 3 / 6 | 8 395 267 entr. | 0,6172 | 0,5556 | 0,322 / 0,773 / 0,561 | 0,985 |
| E9 | EfficientNet-B0, ImageNet, tout entraîné | 5 / 8 | 4 011 391 | 0,6136 | 0,5400 | 0,432 / 0,817 / 0,351 | 0,971 |

† E6 et E7 sont évalués sur **leurs propres cibles** (3 281 et 3 273 fenêtres, pas
3 289) : la comparaison équitable est au [§5](#5-comparaison-appariée-e0--e6--e7).

**Notes sur les valeurs.**
- E3 : `ml.evaluate` donne 0,621161 / 0,574276 alors que le log d'entraînement
  affichait 0,621465 / 0,574680 (une prédiction de différence). E9 : 0,613560 /
  0,539977 réévalué contre 0,613256 / 0,539763 au log (une prédiction aussi).
  Cause non confirmée (hypothèse : `ml.evaluate` utilise un batch de 16 contre 32
  à l'entraînement, ce qui change légèrement les calculs GPU). **La valeur
  réévaluée fait foi.**
- Pour E0, E1, E2, E5 et E8, les valeurs réévaluées et celles du log coïncident.
- Précision et F1 par classe : [§4](#4-détail-de-chaque-expérience).

### 3.1 Sous-ensemble préliminaire (validation de 300 images)

| Modèle | Entraînement | Acc. val | Macro-F1 val | Époque |
|---|---:|---:|---:|---:|
| B0 majoritaire | — | 0,52 | ~0,228 | — |
| B1 régression logistique (gris 64×36) | 1 000 | 0,3867 | ~0,31 | — |
| ResNet18 | 1 000 | 0,5833 | 0,5037 | 2 |
| ResNet18 | 5 000 | 0,6367 | 0,5638 | 2 |

Source : mesures des premières phases (macro-F1 des deux ResNet18 recoupée avec
leurs checkpoints). B1 n'a **pas** été recalculé sur le dataset complet.

### 3.2 Trajectoire de la macro-F1 de validation par époque

En gras : l'époque retenue. Le pic arrive tôt puis la validation se dégrade alors
que le train approche 98–99 % : **surapprentissage dans toutes les variantes**.

| ID | Macro-F1 de validation, époque 1 → n |
|---|---|
| E0 | 0,556 · 0,506 · 0,543 · **0,597** · 0,559 · 0,516 · 0,525 |
| E1 | 0,514 · 0,493 · 0,524 · **0,550** · 0,521 · 0,549 · 0,545 |
| E2 | 0,540 · 0,534 · 0,562 · 0,554 · 0,551 · **0,577** · 0,510 · 0,554 · 0,565 |
| E3 | 0,270 · 0,288 · 0,459 · 0,512 · 0,519 · 0,522 · **0,575** · 0,564 · 0,544 · 0,550 |
| E5 | 0,518 · 0,539 · **0,566** · 0,541 · 0,464 · 0,508 |
| E6 | **0,598** · 0,564 · 0,526 · 0,479 |
| E7 | 0,463 · **0,530** · 0,523 · 0,467 · 0,477 |
| E8 | 0,554 · 0,508 · **0,556** · 0,548 · 0,494 · 0,547 |
| E9 | 0,513 · 0,536 · 0,532 · 0,520 · **0,540** · 0,538 · 0,538 · 0,532 |

## 4. Détail de chaque expérience

Chaque fiche : hypothèse, changement, résultat, lecture prudente. Précision (P),
rappel (R) et F1 par classe sont calculés **à partir des matrices de confusion**
(lignes = vrai label, colonnes = prédiction, ordre `[LEFT, STRAIGHT, RIGHT]`) ;
ils reproduisent exactement l'accuracy et la macro-F1 de la section 3.

### B0 et B1 — baselines

- **B0** prédit toujours la classe majoritaire du train. Sert de plancher.
- **B1** : pixels gris 64×36 aplatis → `StandardScaler` → régression logistique
  (classes équilibrées). Sans convolution ni transfert d'apprentissage.
- Lecture : tout CNN doit nettement les dépasser ; c'est le cas.

### E0 — ResNet18 statique (référence)

- **Hypothèse :** un ResNet18 préentraîné ImageNet, affiné en entier, apprend la
  direction à partir de l'image seule.
- **Réglages :** 12 époques max, batch 32, LR 1e-4, patience 3, 224×224, sans
  augmentation ni pondération. Une seule frame en entrée.
- **Résultat :** acc 0,6406, macro-F1 **0,5969** (époque 4). Train 98,3 % /
  val 64,1 % (écart ~34 points). 550 / 1 569 virages classés STRAIGHT (35,1 %).

| | Précision | Rappel | F1 | Support |
|---|---:|---:|---:|---:|
| LEFT | 0,535 | 0,516 | 0,525 | 752 |
| STRAIGHT | 0,705 | 0,766 | 0,734 | 1 720 |
| RIGHT | 0,577 | 0,492 | 0,531 | 817 |

```text
[[ 388  273   91]
 [ 199 1317  204]
 [ 138  277  402]]
```

- **Lecture :** meilleur modèle statique, retenu comme référence **provisoire**
  par simplicité et performance, sans preuve de supériorité statistique.

### E1 — augmentation de données

- **Changement :** `--augmentation` (train uniquement : `ColorJitter` 0,15/0,15/0,10
  + flou gaussien léger avec p = 0,15). **Pas de flip horizontal** (il faudrait
  échanger LEFT/RIGHT et il inverserait le HUD).
- **Résultat :** acc 0,6288, macro-F1 0,5502. Rappel LEFT effondré (0,336) ;
  757 / 1 569 virages classés STRAIGHT (48,2 %).

```text
[[ 253  366  133]
 [  97 1468  155]
 [  79  391  347]]
```

- **Lecture :** cette augmentation précise n'aide pas ; cela ne rejette pas toute
  augmentation (une seule configuration testée).

### E2 — pondération des classes

- **Changement :** `--class-weights` ; `w_c = N / (K · N_c)` calculé sur le train
  (LEFT 1,617 ; STRAIGHT 0,577 ; RIGHT 1,542).
- **Résultat :** acc 0,6126, macro-F1 0,5765. Rappel LEFT monte (0,565) mais
  les lignes droites prédites en virage augmentent.

```text
[[ 425  229   98]
 [ 323 1211  186]
 [ 152  286  379]]
```

- **Lecture :** déplace le biais de prédiction sans améliorer la macro-F1. Les
  scores softmax d'un modèle pondéré ne sont pas des probabilités calibrées.

### E3 — fine-tuning progressif

- **Changement :** `--freeze-epochs 2` : backbone gelé 2 époques (tête seule, BN
  en mode eval), puis dégel complet avec LR divisé par 10 (1e-5).
- **Résultat :** acc 0,6212, macro-F1 0,5743. Époques gelées : F1 0,270 et 0,288.
  Val loss la plus basse de tous les checkpoints retenus (0,996), mais pas de gain
  de macro-F1.

```text
[[ 363  251  138]
 [ 227 1278  215]
 [ 173  242  402]]
```

- **Lecture :** deux changements combinés (gel + LR) : l'effet de chacun n'est pas
  isolé. Cela ne prouve pas qu'un backbone gelé ne pourrait pas apprendre avec
  une autre tête ou davantage d'époques (E4, backbone entièrement gelé, n'a pas
  été exécuté).

### E5 — résolution paysage

- **Changement :** `--input-size 168 299` (même nombre de pixels qu'en 224×224,
  ratio du jeu préservé). Évaluation lue depuis le checkpoint.
- **Résultat :** acc 0,6096, macro-F1 0,5664.

```text
[[ 419  251   82]
 [ 273 1236  211]
 [ 214  253  350]]
```

- **Lecture :** pas d'amélioration ; l'expérience change aussi la taille des
  cartes de caractéristiques, pas seulement le ratio.

### E6 — temporel, 3 frames consécutives

- **Hypothèse :** le contexte récent (mouvement apparent) aide à prédire la
  direction.
- **Architecture :** `TemporalResNet18` : **un seul ResNet18 partagé** traite
  chaque frame ; les 3 vecteurs de 512 sont **concaténés dans l'ordre** (1 536),
  puis MLP `Linear(1536,256) → ReLU → Dropout(0,3) → Linear(256,3)`. 11 570 755
  paramètres (+3,5 %) mais ~3× plus de calcul. Fenêtre causale
  `[t-2, t-1, t] → label(t)` : 0,4 s de contexte.
- **Résultat :** acc 0,6340, macro-F1 0,5982 sur 3 281 cibles (époque 1), puis
  dégradation rapide (0,564, 0,526, 0,479) malgré le dropout.
- **Lecture :** gain de macro-F1 **+0,0017** vs E0 sur les mêmes cibles : négligeable.
  E6 améliore le rappel RIGHT (0,610) mais baisse LEFT : changement de biais de
  prédiction plutôt que meilleure compréhension du mouvement. E0 et E6 diffèrent
  aussi par la tête MLP et la régularisation (ablation T=1 non faite).

### E7 — temporel, stride 2

- **Changement :** `--frame-stride 2` : fenêtre `[t-4, t-2, t]` (0,8 s de contexte),
  mêmes T et architecture. Chaque frame intermédiaire doit exister.
- **Résultat :** acc 0,5820, macro-F1 **0,5301** (époque 2) sur 3 273 cibles :
  **le moins bon des modèles temporels** (−0,066 vs E0).
- **Lecture :** un contexte plus long ne sert pas ici. Avec une seule exécution et
  un pic d'époque instable (0,463 / 0,530 / 0,523 / 0,467 / 0,477), on ne conclut
  pas que stride 2 est intrinsèquement mauvais.

### E8 — fine-tuning partiel

- **Changement :** `--trainable-layers last-block` : `conv1`, `bn1`, `layer1–3`
  gelés (BN gelées en `eval`), seuls `layer4` + `fc` entraînés (8 395 267 sur
  11 178 051 paramètres). Les BN de `layer4` restent en mode train.
- **Résultat :** acc 0,6172, macro-F1 **0,5556** (époque 3). Rappel LEFT 0,322.

| | Précision | Rappel | F1 |
|---|---:|---:|---:|
| LEFT | 0,567 | 0,322 | 0,411 |
| STRAIGHT | 0,677 | 0,773 | 0,722 |
| RIGHT | 0,511 | 0,561 | 0,535 |

```text
[[ 242  347  163]
 [ 115 1330  275]
 [  70  289  458]]
```

- **Lecture :** ne dépasse pas E0 et ne résout pas le surapprentissage (train
  98,5 %). Un bug a été corrigé pour cette expérience : l'ancienne logique mettait
  **toutes** les BatchNorm en `eval` dès qu'un paramètre était gelé ; elle est
  maintenant décidée **par module**.

### E9 — EfficientNet-B0

- **Changement :** `--architecture efficientnet_b0`, poids ImageNet, fine-tuning
  complet, **même prétraitement qu'E0** (redimensionnement direct 224×224,
  normalisation ImageNet), mêmes hyperparamètres.
- **Différences intrinsèques à l'architecture** (torchvision 0.24.1) :
  4 011 391 paramètres (≈ 2,8× moins que ResNet18) ; classifieur
  `Dropout(0,2) → Linear(1280, 3)` (ResNet18 n'a pas de dropout) ; **stochastic
  depth** jusqu'à p = 0,1875 dans les 16 blocs MBConv, actif seulement en
  entraînement ; blocs MBConv avec squeeze-excitation, activation SiLU, 49
  BatchNorm2d. E9 est donc **plus régularisé qu'E0 par construction**. La recette
  officielle (resize 256 bicubique + crop 224) n'est volontairement pas utilisée.
- **Résultat :** acc 0,6136, macro-F1 **0,5400** (époque 5).

| | Précision | Rappel | F1 |
|---|---:|---:|---:|
| LEFT | 0,484 | 0,432 | 0,457 |
| STRAIGHT | 0,677 | 0,817 | 0,741 |
| RIGHT | 0,530 | 0,351 | 0,422 |

```text
[[ 325  304  123]
 [ 182 1406  132]
 [ 164  366  287]]
```

- **Lecture :** −0,057 de macro-F1 vs E0, plus de biais vers STRAIGHT (rappel 0,817).
  Le dropout et la stochastic depth n'empêchent pas le surapprentissage (train
  98,4 % à l'époque 8, val loss 1,04 → 1,78). Dernière architecture testée.

### Erreurs communes aux modèles

Les mêmes frames de `ghosts_special_cup` sont mal classées par plusieurs
architectures (E0, E8, E9) : labels RIGHT prédits STRAIGHT pour 375–380 et labels
LEFT prédits STRAIGHT pour 399–404. Quand des modèles différents échouent sur les
mêmes images, une ambiguïté ou une particularité des labels est plausible (à
vérifier avec l'outil d'audit, [§9](#9-commandes--évaluer-et-analyser)).

## 5. Comparaison appariée E0 / E6 / E7

Mêmes **3 273 cibles** de validation pour les trois modèles (intersection des
cibles ; identifiant stable `(vidéo, piste, image)` ; labels vérifiés identiques).
E0 ne reçoit que l'image cible ; E6 reçoit les 3 frames (stride 1) ; E7 les 3 frames
(stride 2). Le stride de E7 est vérifié : tous les écarts valent exactement 2,
aucune fenêtre ne traverse un circuit, aucune frame intermédiaire ne manque.

| Modèle | Accuracy | Macro-F1 | Époque | Paramètres |
|---|---:|---:|---:|---:|
| E0 | 0,6392 | 0,5964 | 4 | 11 178 051 |
| E6 | 0,6331 | 0,5978 | 1 | 11 570 755 |
| E7 | 0,5820 | 0,5301 | 2 | 11 570 755 |

| Modèle | Classe | Précision | Rappel | F1 | Prédictions |
|---|---|---:|---:|---:|---:|
| E0 | LEFT | 0,536 | 0,516 | 0,526 | 724 |
| | STRAIGHT | 0,703 | 0,764 | 0,732 | 1 852 |
| | RIGHT | 0,577 | 0,492 | 0,531 | 697 |
| E6 | LEFT | 0,643 | 0,446 | 0,526 | 521 |
| | STRAIGHT | 0,700 | 0,727 | 0,713 | 1 771 |
| | RIGHT | 0,508 | 0,610 | 0,554 | 981 |
| E7 | LEFT | 0,431 | 0,427 | 0,429 | 745 |
| | STRAIGHT | 0,667 | 0,725 | 0,695 | 1 852 |
| | RIGHT | 0,515 | 0,426 | 0,466 | 676 |

```text
E0                         E6                         E7
[[ 388  273   91]          [[ 335  276  141]          [[ 321  300  131]
 [ 198 1302  204]           [ 123 1239  342]           [ 271 1236  197]
 [ 138  277  402]]          [  63  256  498]]          [ 153  316  348]]
```

**Par piste (accuracy / macro-F1 des classes présentes) :**

| Piste | n | E0 | E6 | E7 |
|---|---:|---:|---:|---:|
| `special_cup_c0` | 785 | 0,655 / 0,559 | 0,631 / 0,451 | 0,567 / 0,467 |
| `special_cup_c1` | 778 | 0,677 / 0,668 | 0,715 / 0,713 | 0,630 / 0,622 |
| `special_cup_c2` | 849 | 0,648 / 0,552 | 0,667 / 0,612 | 0,625 / 0,546 |
| `special_cup_c3` | 861 | 0,582 / 0,550 | 0,528 / 0,523 | 0,510 / 0,409 |

**Lecture.** E0 ≈ E6 (écart de 0,0014 en macro-F1, non significatif) ; E7 est nettement
en dessous. Les écarts **par circuit** dépassent l'écart moyen entre E0 et E6 : E6
gagne sur `c1` et `c2`, perd sur `c0` et `c3`. E6 prédit RIGHT 981 fois (817
réels) et LEFT 521 fois (752 réels) : son rappel RIGHT supérieur reflète en partie
un biais.

## 6. Prédiction anticipative (F1, F2)

**Question :** peut-on prédire la direction *future* à partir de l'image actuelle ?
**Construction :** `ml.prepare_future` — entrée = image *i*, cible = label de la
frame *i + h*. Vérifié : frames *i…i+h* toutes présentes, même
(split, vidéo, piste), image future jamais en entrée.

### 6.1 Stabilité des labels (taux de changement *i* → *i + h*)

| Horizon | Split | Conservés | Labels qui changent | STRAIGHT→virage | Matrice actuel→futur (LEFT/STRAIGHT/RIGHT) |
|---|---|---:|---:|---|---|
| h=2 (0,4 s) | train | 8 519 | 16,12 % | 13,9 % | `[1423,333,3] [332,4230,351] [6,348,1493]` |
| | val | 3 281 | 20,33 % | 19,0 % | `[592,154,6] [149,1387,176] [11,171,635]` |
| h=5 (1 s) | train | 8 483 | 33,82 % | 27,4 % | `[996,649,112] [678,3543,658] [87,685,1075]` |
| | val | 3 269 | 40,90 % | 34,6 % | `[399,296,55] [248,1113,341] [105,292,420]` |

Le passage direct LEFT↔RIGHT est très rare (3 à 11 cas à h=2) : les changements
passent presque toujours par STRAIGHT. La validation change **plus** que le train.

### 6.2 Modèles et baselines (validation, mêmes cibles pour chaque horizon)

« E0 » est le modèle de direction immédiate **utilisé tel quel** sur la cible future
(baseline de persistance **réaliste**). « Oracle » prédit le futur par le **vrai**
label actuel (référence hors de portée d'un modèle). F1 et F2 sont entraînés
**sur la cible future** (config E0, CSV anticipatif).

| Horizon | Prédicteur | Accuracy | Macro-F1 | Stables | Transitions | Acc. vs label actuel |
|---|---|---:|---:|---:|---:|---:|
| **h=2** — 3 281 cibles (2 614 stables, 667 transitions) | E0 (image actuelle) | 0,6056 | **0,5577** | 0,671 | 0,348 | 0,640 |
| | **F1** (époque 1/4) | 0,5721 | 0,5007 | 0,616 | 0,402 | 0,580 |
| | Oracle | 0,7967 | 0,7915 | 1,000 | 0,000 | 1,000 |
| | B0 | 0,5218 | 0,2286 | 0,531 | 0,487 | 0,522 |
| **h=5** — 3 269 cibles (1 932 stables, 1 337 transitions) | E0 (image actuelle) | 0,5310 | **0,4722** | 0,708 | 0,276 | 0,639 |
| | **F2** (époque 7/10) | 0,4946 | 0,4160 | 0,569 | 0,387 | 0,497 |
| | Oracle | 0,5910 | 0,5666 | 1,000 | 0,000 | 1,000 |
| | B0 | 0,5203 | 0,2282 | 0,576 | 0,440 | 0,521 |

**Matrices de confusion** (lignes = label futur, colonnes = prédiction) :

```text
h=2   E0                       F1                       Oracle
      [[355  285  112]         [[443  288   21]         [[592  149   11]
       [227 1266  219]          [371 1255   86]          [154 1387  171]
       [143  308  366]]         [242  396  179]]         [  6  176  635]]

h=5   E0                       F2                       Oracle
      [[290  311  151]         [[277  393   82]         [[399  248  105]
       [259 1171  271]          [325 1179  197]          [296 1113  292]
       [173  368  275]]         [161  494  161]]         [ 55  341  420]]
```

Les deux modèles anticipatifs sont fortement biaisés **contre RIGHT** : F1 le prédit
286 fois (rappel 0,219 pour 817 réels), F2 440 fois (rappel 0,197).

### 6.3 Transitions (accuracy ; part des prédictions restées sur le label actuel)

| Transition | h | n | E0 | F (modèle anticipatif) | Oracle |
|---|---:|---:|---|---|---|
| STRAIGHT → LEFT | 2 | 149 | 0,201 ; 0,604 | F1 : 0,389 ; 0,584 | 0 ; 1,0 |
| STRAIGHT → RIGHT | 2 | 176 | 0,250 ; 0,619 | F1 : 0,136 ; 0,642 | 0 ; 1,0 |
| STRAIGHT → LEFT | 5 | 248 | 0,185 ; 0,629 | F2 : 0,282 ; 0,597 | 0 ; 1,0 |
| STRAIGHT → RIGHT | 5 | 341 | 0,188 ; 0,648 | F2 : 0,155 ; 0,686 | 0 ; 1,0 |

Les quatre autres types (LEFT→STRAIGHT, RIGHT→STRAIGHT, LEFT→RIGHT, RIGHT→LEFT)
sont dans `transitions.csv` (F1 et F2 y font mieux qu'E0 sur RIGHT→STRAIGHT).
Précaution : B0 « gagne » LEFT→STRAIGHT / RIGHT→STRAIGHT en prédisant toujours
STRAIGHT, et l'oracle fait 0 % sur les transitions par construction.

### 6.4 Par piste (accuracy / macro-F1 des classes présentes)

| Piste | n | E0 | F1 | Oracle | B0 |
|---|---:|---:|---:|---:|---:|
| h=2, `c0` | 787 | 0,611 / 0,499 | 0,592 / 0,407 | 0,762 / 0,733 | 0,586 / 0,246 |
| h=2, `c1` | 780 | 0,646 / 0,637 | 0,590 / 0,585 | 0,810 / 0,813 | 0,459 / 0,210 |
| h=2, `c2` | 851 | 0,630 / 0,526 | 0,565 / 0,471 | 0,813 / 0,799 | 0,562 / 0,240 |
| h=2, `c3` | 863 | 0,540 / 0,504 | 0,545 / 0,431 | 0,800 / 0,799 | 0,481 / 0,216 |

| Piste | n | E0 | F2 | Oracle | B0 |
|---|---:|---:|---:|---:|---:|
| h=5, `c0` | 784 | 0,554 / 0,412 | 0,526 / 0,338 | 0,540 / 0,457 | 0,584 / 0,246 |
| h=5, `c1` | 777 | 0,523 / 0,511 | 0,490 / 0,440 | 0,564 / 0,562 | 0,457 / 0,209 |
| h=5, `c2` | 848 | 0,577 / 0,462 | 0,502 / 0,403 | 0,650 / 0,606 | 0,560 / 0,239 |
| h=5, `c3` | 860 | 0,473 / 0,434 | 0,463 / 0,379 | 0,605 / 0,591 | 0,480 / 0,216 |

### 6.5 Lecture

- **Dégradation d'E0 avec l'horizon :** accuracy 0,640 (actuel) → 0,606 (0,4 s) →
  0,531 (1 s).
- **À 1 s, même un oracle qui connaît parfaitement le label actuel n'obtient que
  0,567 de macro-F1** (inférieur à E0 sur la tâche actuelle). La tâche anticipative
  est intrinsèquement bien plus dure ; elle dépend de la prévisibilité des
  virages, pas seulement de l'architecture.
- **F1 et F2 ne battent pas E0**, qui sert ici de baseline réaliste.
- **Pas de conclusion causale** : deux entraînements, une seule vidéo de validation.

## 7. Constats transversaux et limites

1. **Surapprentissage systématique.** Toutes les variantes atteignent 97–99 % en
   train et 58–64 % en validation, avec un pic de validation entre l'époque 1 et 7.
   Régularisations testées sans effet net : augmentation (E1), pondération (E2),
   gel progressif (E3), partiel (E8), dropout/stochastic depth (E9).
2. **Plafond ~0,60 de macro-F1** quelle que soit l'architecture (ResNet18,
   temporel, EfficientNet-B0) : le goulot ressemble à la **diversité des données**
   (12 circuits en train et 4 en validation, établis par le décompte des frames
   perdues en bord de circuit) et à la **qualité/définition des labels**, pas à
   l'architecture. Hypothèses non démontrées.
3. **Faible variance mesurée** : un seul run, une seule vidéo de validation,
   frames corrélées ; écarts < 0,01 de macro-F1 non interprétables.
4. **Labels non audités quantitativement.** Un exemple visualisé
   (`special_cup_c2`, frame 3069) montre le label passer à LEFT alors que la
   caméra n'a pas encore tourné, et E0 prédit STRAIGHT avec une confiance de 1,00.
   Cas **anecdotique** : à confirmer sur un échantillon via `ml.audit_labels`.
5. **Domaine caméra non validé** : dataset de frames de gameplay recadrées sur la
   zone de conduite (mini-map non visible), pas de test sur captures iPhone.
6. **Latence mesurée une seule fois**, sur l'ancien checkpoint 5k : moyenne
   5,08 ms, médiane 5,60 ms, P95 6,47 ms (RTX 4090 Laptop, chargement 0,185 s).
   Elle exclut capture, réseau, Decision Engine et voix, et n'a pas été refaite
   sur le modèle retenu ni sur le matériel de P3.
7. **Prétraitement E0 conservé partout** pour comparer à armes égales (donc
   EfficientNet-B0 n'a pas sa recette officielle de prétraitement).

## 8. Commandes — reproduire les entraînements

Toutes depuis la **racine du dépôt**, PowerShell, venv activé ou
`.\.venv\Scripts\python.exe`. Définir d'abord le dossier du dataset (celui qui
contient `labels.csv` et `images/`) :

```powershell
$root = "<chemin vers kart_dataset>"
```

> **Attention :** les valeurs par défaut de `ml.train` (`--epochs 5`,
> `--batch-size 16`, `--patience 2`) **ne sont pas celles d'E0** (12 / 32 / 3).
> Toujours passer explicitement `--epochs 12 --batch-size 32 --lr 0.0001
> --patience 3`. Utiliser un `--out` **différent** par expérience : un run
> existant n'est pas protégé contre l'écrasement.

### 8.1 Préparer les données

> **Précaution :** `ml.prepare_full` **écrase sa sortie sans avertissement** et ne
> prend pas de garde sur un CSV déjà utilisé par une expérience. Les CSV
> existants (`full_v1.csv`, `full_v1_temporal.csv`) ne doivent pas être
> régénérés à la légère : `full_v1.csv` a été produit avant l'ajout de la colonne
> `piste`. `ml.prepare_future`, lui, refuse d'écraser un fichier existant.

```powershell
# CSV complet statique (split par vidéo, labels « ambigu » exclus)
.\.venv\Scripts\python.exe -m ml.prepare_full `
  --source "$root\labels.csv" --root "$root" --out data/subsets/full_v1.csv

# Même contenu + colonne `piste` (requis par les datasets temporels/anticipatifs)
.\.venv\Scripts\python.exe -m ml.prepare_full `
  --source "$root\labels.csv" --root "$root" --out data/subsets/full_v1_temporal.csv

# CSV anticipatifs (train/val uniquement ; refuse d'écraser un fichier existant)
.\.venv\Scripts\python.exe -m ml.prepare_future --horizon-frames 2
.\.venv\Scripts\python.exe -m ml.prepare_future --horizon-frames 5

# Vérifier les effectifs par split et par vidéo
Import-Csv data/subsets/full_v1.csv | Group-Object split, video_id | Select-Object Name, Count
```

### 8.2 Baselines

```powershell
.\.venv\Scripts\python.exe -m ml.baseline    --csv data/subsets/full_v1.csv                  # B0
.\.venv\Scripts\python.exe -m ml.baseline_b1 --csv data/subsets/local_v1.csv --root "$root"  # B1
```

### 8.3 Modèles statiques (E0 à E5, E8, E9)

```powershell
# E0 — référence
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --out runs/full_v1_baseline

# E1 — augmentation
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --augmentation --out runs/full_v1_aug

# E2 — class weights
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --class-weights --out runs/full_v1_weighted

# E3 — fine-tuning progressif (gel 2 époques)
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --freeze-epochs 2 --out runs/full_v1_progressive

# E5 — résolution paysage 168x299
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --input-size 168 299 --out runs/full_v1_landscape

# E8 — fine-tuning partiel (layer4 + fc ; attendu : 8 395 267 paramètres entraînables)
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --input-size 224 224 `
  --trainable-layers last-block --out runs/full_v1_partial

# E9 — EfficientNet-B0 (poids ImageNet ~20 Mo téléchargés au 1er lancement)
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1.csv --root "$root" `
  --architecture efficientnet_b0 --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 `
  --min-delta 0.001 --input-size 224 224 --out runs/full_v1_efficientnet_b0
```

`--freeze-epochs` et `--trainable-layers` sont réservés à ResNet18 (refusés avec
un message explicite pour EfficientNet-B0) et **incompatibles entre eux**.

### 8.4 Modèles temporels (E6, E7)

```powershell
# E6 — 3 frames consécutives (stride 1)
.\.venv\Scripts\python.exe -m ml.train_temporal --csv data/subsets/full_v1_temporal.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --sequence-length 3 --out runs/full_v1_temporal

# E7 — 3 frames espacées de 2 (stride 2)
.\.venv\Scripts\python.exe -m ml.train_temporal --csv data/subsets/full_v1_temporal.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --sequence-length 3 --frame-stride 2 `
  --out runs/full_v1_temporal_stride2
```

### 8.5 Modèles anticipatifs (F1, F2) — configuration E0 sur la cible future

```powershell
# F1 — cible à 0,4 s (h=2)
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1_future_h2.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --input-size 224 224 `
  --horizon-frames 2 --out runs/full_v1_f1_h2

# F2 — cible à 1 s (h=5)
.\.venv\Scripts\python.exe -m ml.train --csv data/subsets/full_v1_future_h5.csv --root "$root" `
  --epochs 12 --batch-size 32 --lr 0.0001 --patience 3 --input-size 224 224 `
  --horizon-frames 5 --out runs/full_v1_f2_h5
```

`config.json` et le checkpoint enregistrent `task` (`immediate` / `anticipative`),
`horizon_frames`, `horizon_seconds` et `fps` : un modèle immédiat ne peut pas être
confondu avec un modèle anticipatif. L'horizon est **déduit du CSV** ;
`--horizon-frames` n'est qu'un garde-fou (erreur s'il ne correspond pas).

## 9. Commandes — évaluer et analyser

Chaque évaluation travaille sur la **validation** ; aucun de ces outils n'accepte
le split test.

```powershell
# Évaluer un checkpoint statique (accuracy, macro-F1, rapport par classe, matrice, erreurs)
.\.venv\Scripts\python.exe -m ml.evaluate --csv data/subsets/full_v1.csv --root "$root" `
  --checkpoint runs/full_v1_baseline/best_model.pt

# Comparaison appariée E0 / E6 / E7 sur les mêmes cibles (+ vérification du stride)
.\.venv\Scripts\python.exe -m ml.compare_temporal --csv data/subsets/full_v1_temporal.csv --root "$root" `
  --baseline runs/full_v1_baseline/best_model.pt `
  --temporal E6=runs/full_v1_temporal/best_model.pt `
  --temporal E7=runs/full_v1_temporal_stride2/best_model.pt `
  --out-csv runs/compare_E0_E6_E7_val.csv

# Évaluation anticipative : E0 (persistance réaliste) + F1 + oracle + B0, mêmes cibles
.\.venv\Scripts\python.exe -m ml.evaluate_future --csv data/subsets/full_v1_future_h2.csv --root "$root" `
  --model E0=runs/full_v1_baseline/best_model.pt --model F1=runs/full_v1_f1_h2/best_model.pt `
  --split val --out-dir runs/future_eval_h2_val_E0_F1

.\.venv\Scripts\python.exe -m ml.evaluate_future --csv data/subsets/full_v1_future_h5.csv --root "$root" `
  --model E0=runs/full_v1_baseline/best_model.pt --model F2=runs/full_v1_f2_h5/best_model.pt `
  --split val --out-dir runs/future_eval_h5_val_E0_F2

# Persistance oracle et B0 seuls (sans modèle)
.\.venv\Scripts\python.exe -m ml.baseline_persistence --csv data/subsets/full_v1_future_h5.csv --split val
```

`ml.evaluate_future` écrit dans `--out-dir` : `metrics.json` (tout), `summary.csv`,
`per_class.csv`, `confusion_matrices.csv`, `transitions.csv`, `per_piste.csv`,
`predictions.csv` (une ligne par cible avec les scores).

```powershell
# Audit visuel des labels (planches PNG + manifeste CSV à remplir ; train/val seulement)
.\.venv\Scripts\python.exe -m ml.audit_labels --root "$root" --mode random --per-class 20
.\.venv\Scripts\python.exe -m ml.audit_labels --root "$root" --mode errors --per-class 20 `
  --checkpoint runs/full_v1_baseline/best_model.pt
.\.venv\Scripts\python.exe -m ml.audit_labels --root "$root" --mode range `
  --range ghosts_special_cup 375 380

# Prédire sur une image (JSON à 5 champs pour P3) et sur une séquence
.\.venv\Scripts\python.exe -m ml.predict --checkpoint runs/full_v1_baseline/best_model.pt `
  --image "$root\images\ghosts_special_cup\ghosts_special_cup_00368.jpg" --timestamp-s 1.0
.\.venv\Scripts\python.exe -m ml.predict_sequence --checkpoint runs/full_v1_baseline/best_model.pt `
  --frames-dir "$root\images\ghosts_special_cup" --fps 5 --limit 150 --out runs/sequence/special_cup.jsonl

# Latence du predictor statique (à refaire sur le checkpoint et le matériel déployés)
.\.venv\Scripts\python.exe -m ml.benchmark --checkpoint runs/full_v1_baseline/best_model.pt `
  --image "$root\images\ghosts_special_cup\ghosts_special_cup_00368.jpg" --runs 100

# Tests automatisés (74 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

## 10. Où sont les résultats

Les dossiers `data/` et `runs/` sont **ignorés par Git** (images, checkpoints et
sorties lourdes) : **les chiffres de ce document sont la trace versionnée** des
résultats. Chaque run de `runs/` contient :

| Fichier | Contenu |
|---|---|
| `config.json` | Hyperparamètres, effectifs, architecture, horizon, version de torch |
| `metrics.csv` | Historique par époque (loss/accuracy/macro-F1 train et val) |
| `best_model.pt` | Poids + métadonnées (architecture, époque, `input_size`, `mean`, `std`, `label_to_id`, …) |

| Dossier `runs/` | Expérience |
|---|---|
| `local_v1`, `local_5k` | ResNet18 préliminaires (1k / 5k images) |
| `full_v1_baseline` | **E0** |
| `full_v1_aug`, `full_v1_weighted`, `full_v1_progressive`, `full_v1_landscape` | E1, E2, E3, E5 |
| `full_v1_temporal`, `full_v1_temporal_stride2` | E6, E7 |
| `full_v1_partial` | E8 (+ `evaluate_val.txt`) |
| `full_v1_efficientnet_b0` | E9 |
| `full_v1_f1_h2`, `full_v1_f2_h5` | F1, F2 |
| `future_eval_h2_val*`, `future_eval_h5_val*` | Évaluations anticipatives |
| `compare_E0_E6_E7_val.csv` | Prédictions appariées E0/E6/E7 |
| `audit_val_*` | Planches d'audit des labels |

Le checkpoint E7 a été entraîné avant que `frame_stride` soit enregistré dans le
`.pt` ; les outils le lisent alors dans `config.json` du même dossier.

## 11. Statut et suite

| Élément | État |
|---|---|
| Expériences E0–E9, F1, F2 | Terminées, évaluées en validation |
| Modèle immédiat de référence | **E0** (provisoire) |
| Modèle final | **Non sélectionné** (à choisir sur la validation) |
| Split test | **Non évalué** — à ne consulter qu'une fois, après sélection |
| Audit des labels | Outil prêt, **audit humain non réalisé** |
| Predictor temporel / latence temporelle | Non développé / non mesuré |
| Validation caméra iPhone, Decision Engine, voix | Travail de P3, non validé ici |

**Prochaines étapes envisagées (non décidées) :** sélection du modèle final sur la
validation ; audit stratifié des labels (30–50 exemples par classe) ; plusieurs
graines pour les finalistes ; mesure de latence du modèle retenu ; évaluation
unique sur le test une fois le choix figé.
