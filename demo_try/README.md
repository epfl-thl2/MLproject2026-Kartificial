# demo_try — copilote pour joueur aveugle + Smart Steering

Version de test **séparée** de `demo-live`. Même caméra / 4 coins / D3 ; **contrat audio différent**.

## Contrat joueur (à dire avant chaque test)

> Smart Steering est **ON**. Ne braque **pas** à fond : un maintien léger suffit.

| Tu entends | Tu fais |
|---|---|
| **« Left »** ou **« Right »** (une fois) | Commence à tourner **doucement** de ce côté |
| **Petits tics** toutes les 0,5 s dans cette oreille | **Garde** ce maintien léger, tu es encore dans le virage |
| **Un clic doux au centre** (pas le mot Straight) | **Relâche** / recentre ; Smart Steering finit le travail |
| Silence ensuite | Ligne droite, ne touche à rien |

## Pourquoi comme ça

- Le **mot** arrive un peu **avant** / en entrée de virage → le temps de braquer progressivement.
- Les **tics** remplacent le spam « Left… Left… » et le silence ambigu pendant le virage.
- **Pas de « Straight » parlé** après un mur ou une sortie de courbe (frustrant et inutile).
- Le **clic de relâche** répond à « comment gérer le retour en ligne droite » sans une nouvelle consigne verbale.
- Avec **Smart Steering**, le joueur n’a pas besoin d’être précis : direction générale + lâcher à temps.

## Réglages techniques

- Seuil d’entrée virage : **47 %** (un peu plus tôt que demo-live à 55 %)
- Tics : toutes les **0,5 s**, oreille gauche/droite
- Premier tic : **0,45 s** après le mot (pour ne pas couper « Left »)
- Fin de virage : fichier `release.wav` (clic centré court)

## Lancer

```bash
cd ~/Desktop/MLproject2026-Kartificial
source .venv/bin/activate
python demo_try/web_demo.py
```

Caméra → 4 coins → Start. Mode **voice** (mot + tics) ou **beeps** (bip d’entrée + tics).

Sur la Switch : Time Trial, Mario Kart Stadium, Mario + kart standard, **Smart Steering ON**.

## Round 2 — item HUD (à faire maintenant)

1. **Collecter** des crops du cercle haut-gauche :
   ```bash
   python demo_try/collect_items.py --video ~/Desktop/video.mov --crop 0,184,3420,2106
   ```
   Vérifie `demo_try/item_crops/_preview_box.jpg` (rectangle vert = zone item).

2. **Trier** les images dans `demo_try/item_templates/<nom>/`  
   ex. `banana/`, `mushroom/`, `golden_mushroom/`, `fire_flower/`, `red_shell/`, `triple_red_shell/`, `blue_shell/`, `star/`, `blooper/`, `bullet/`, `lightning/`, `empty/`.

3. **Tester** :
   ```bash
   python demo_try/test_item_detector.py --video ~/Desktop/video.mov --crop 0,184,3420,2106 --show
   ```
   Tu dois voir `SAY Banana` seulement quand l’item **change**.

4. **Branché dans le live** (`Brain` dans `live_demo.py`) :
   - même frame redressée → D3 (virages) + templates item ;
   - l’item ne parle **que s’il change** et **seulement hors virage** (sinon il attend) ;
   - priorité audio : direction, puis icône, puis place.

Le [rapport de détection des objets](rapport_detection_objets.md) décrit les filtres de présence du disque, de couleur et de stabilité après la roulette, ainsi que les résultats des rejeux.

## Classement (place en bas à droite)

Même pipeline que les items, HUD `1st` / `2nd` / … :

```bash
# vidéo Mac letterbox (3420×2214) :
python demo_try/collect_ranks.py --video "ta_video.mov" --crop 0,182,3420,2106
python demo_try/test_rank_detector.py --video "ta_video.mov" --crop 0,182,3420,2106

# capture déjà 16:9 (WhatsApp / Continuity / web demo) : pas de --crop
python demo_try/collect_ranks.py --video "ta_video.mp4"
python demo_try/test_rank_detector.py --video "ta_video.mp4"
# trier demo_try/rank_crops/ → demo_try/rank_templates/1/  2/  3/ …
```

En live, la place est lue par le Ranking Sensor V3 et dite **toutes les 20 à 30 secondes** (`You're in first place.`, …), après la direction et l’icône. Les clips ElevenLabs sont dans `demo_try/voice_eleven/<id>.mp3` ; s’ils manquent, la démo retombe sur `say`.
