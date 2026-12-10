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
