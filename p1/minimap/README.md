# Dataset Mario Kart 8 Deluxe — direction à venir (v3)

Préparé par P1 (données et labels), version du 25 novembre 2026.
**Remplace la v2** : mêmes images et mêmes labels pour les 5 premières vidéos, plus une 6e vidéo.

## En bref

| | |
|---|---|
| Images labellisées | 35 418 (448×314, route recadrée, sans interface) |
| Pistes différentes | **41** |
| Vidéos | 6 (5 de ghostsofsociety + 1 de No More Lines) |
| Classes | `gauche` 20 %, `tout_droit` 55 %, `droite` 25 % |

## Fichiers

| Fichier | Contenu |
|---|---|
| `images/<vidéo>/` | Les images, rangées par vidéo |
| `labels.csv` | Une ligne par image (voir colonnes ci-dessous), triée par piste |
| `pistes.csv` | Les 41 pistes : coupe, vidéos d'origine, nombre d'images par classe |
| `annotations_manuelles.csv` | 289 annotations faites à la main (référence d'évaluation) |
| `tools/` | Scripts qui ont produit le dataset |

### Colonnes de `labels.csv`

| Colonne | Sens |
|---|---|
| `piste` | **Nom réel de la piste** (ex. `Toad Harbor`) — à utiliser pour le split |
| `coupe` | Coupe du jeu (Mushroom, Flower…) |
| `video` | Vidéo d'origine |
| `course` | Identifiant de la course (`<vidéo>_c<n>`) |
| `image` | Chemin relatif de l'image |
| `angle` | Angle de virage mesuré sur la minimap, en degrés (positif = droite) |
| `label` | `gauche`, `tout_droit` ou `droite` |

## ⚠️ Règle importante : split par `piste`

**11 pistes apparaissent dans deux vidéos** (jouées par deux joueurs différents), par exemple Toad Harbor, Electrodrome, Mute City ; Cloudtop Cruise apparaît même 3 fois. Dans `pistes.csv`, ce sont les lignes avec `nb_videos = 2`.

Il faut donc faire le split train / validation / test **par la colonne `piste`**, jamais par `video` ni par image. Une même piste doit être entièrement dans un seul des trois ensembles, sinon le score de test sera gonflé.

La remise utilise les partitions historiques dans [reproduction/v3](../../reproduction/v3/README.md). Les outils portables chargent uniquement les données de train et de validation de ces partitions.

## Autres règles

- Le label décrit le virage **dans la seconde qui suit** : le modèle ne doit recevoir que l'image *t* (ou des images passées), jamais les suivantes.
- Classes déséquilibrées : regarder le F1 par classe et le macro-F1, pas seulement l'accuracy.
- Retournement horizontal possible en augmentation, **à condition d'inverser le label** (gauche ↔ droite).

## Comment les labels sont faits

1. On suit l'icône du joueur sur la minimap à chaque image (5 images/s).
2. Pour l'image *t*, on compare la direction de la trajectoire entre *t* et *t*+0,6 s avec celle entre *t*+0,6 s et *t*+1,6 s.
3. Angle > +15° : `droite` ; < −15° : `gauche` ; sinon `tout_droit`.

Exclus : menus, compte à rebours, arrivée, et les courses où le joueur avait masqué la minimap (15 courses de la vidéo No More Lines).

## Sources

| Vidéo | Joueur / personnage | Lien |
|---|---|---|
| ghosts_mushroom_cup | Mario | https://www.youtube.com/watch?v=UqpmV689_ec |
| ghosts_flower_cup | Luigi | https://www.youtube.com/watch?v=9w2pe207bF4 |
| ghosts_star_cup | Peach | https://www.youtube.com/watch?v=IepHcd-RjCI |
| ghosts_special_cup | Larry | https://www.youtube.com/watch?v=3EVAYEu64do |
| ghosts_egg_cup | Link | https://www.youtube.com/watch?v=1YE9vT3GeqQ |
| nml_48_tracks | Mii | https://www.youtube.com/watch?v=wnM8GxHEsSo |

## Évaluation

Mesurer aussi le score du modèle sur `annotations_manuelles.csv` : c'est une référence faite à la main, indépendante de la minimap.

## Extension v5 et nettoyage v5.1 (expérience séparée)

Le modèle remis est entraîné sur v3 ; cette extension n'entre pas dans les résultats reproduits.

- **v5** : 62 877 images, 87 circuits (47 du jeu de base + 40 du Booster Course Pass), en ajoutant aux sources ci-dessus [YTSunny](https://www.youtube.com/watch?v=krN6lZMa9hQ) (6 circuits) et les 6 vidéos DLC de UTAGaming ([1](https://www.youtube.com/watch?v=mUVgGTsKc3U), [2](https://www.youtube.com/watch?v=NaW1q1fy4fE), [3](https://www.youtube.com/watch?v=1Z4z0byIBDc), [4](https://www.youtube.com/watch?v=_sHjutNVZ18), [5](https://www.youtube.com/watch?v=AVqyDZM7_j4), [6](https://www.youtube.com/watch?v=fldMejUoKSc)). Icônes des pilotes de ces vidéos : `tools/icons/` (`--icon`). Si la minimap est ailleurs : `MINIMAP_BOX="x0,y0,x1,y1"`.
- **v5.1** : `tools/filter_lost_tracking.py` retire les labels dont la fenêtre (t−3 … t+10) contient une position perdue (score < 0,6 ou saut > 30 px). 577 images retirées (0,9 %), surtout sur des circuits DLC (Waluigi Pinball, Koopa Cape, DK Snowboard) ; reste 62 300 images.

```sh
python3 tools/filter_lost_tracking.py labels.csv pistes.csv OUT_DIR
```

