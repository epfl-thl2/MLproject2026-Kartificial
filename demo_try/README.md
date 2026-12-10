# demo_try — version UX (à tester à part)

Copie de `demo-live` avec **uniquement** l’annonceur modifié.  
L’ancienne démo (`demo/` sur la branche `demo-live`) n’est pas touchée.

## Ce qui change par rapport à demo-live

| | demo-live | **demo_try** |
|---|---|---|
| « Straight » | dit en fin de virage | **jamais** (silence = tout droit) |
| Seuil d’entrée virage | 55 % | **47 %** (annonce un peu plus tôt) |
| Condition d’entrée | classe dominante | proba virage ≥ 47 % **et** ≥ tout droit |
| Rappels (« Right… » toutes les 3 s) | oui | **non** |
| Left / Right / again | oui | oui (inchangé) |
| Caméra, redressement 4 coins, modèle D3 | oui | oui (identique) |

## Lancer (depuis la racine du dépôt)

Il faut avoir `ml/d3` (fusion P2 ou branche `demo-live` / `p3/mar`) et le venv déjà installé.

```bash
cd ~/Desktop/MLproject2026-Kartificial
source .venv/bin/activate          # ou .venv/bin/python …

# Interface web (recommandé)
python demo_try/web_demo.py

# Ou fenêtre OpenCV
python demo_try/live_demo.py --camera 1
```

Puis : choisir la caméra → calibrer les 4 coins → Start.  
Cues : **voice** ou **beeps** (stéréo Left/Right). Tu ne dois plus entendre « Straight ».

Comparer avec l’ancienne (si tu as la branche `demo-live` en local) :

```bash
python demo/web_demo.py            # ancienne, si le dossier demo/ est présent
python demo_try/web_demo.py        # celle-ci
```

## Remettre le comportement demo-live sans changer de dossier

Dans `demo_try/live_demo.py`, classe `Announcer` :

```python
ENTER = 0.55
SAY_STRAIGHT = True
REMINDERS = True
STRONG = 0.75
```

et remettre la condition `top == side` dans `_target` si tu veux l’ancien critère exact.
