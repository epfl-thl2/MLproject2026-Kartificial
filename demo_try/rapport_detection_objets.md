# Rapport — fiabilisation des annonces d’objets

## Ce qui a changé

1. **Présence du disque du HUD (`hud_item.py`).** Le détecteur cherche d’abord un contour circulaire dans la zone de l’objet principal. Il vérifie qu’une partie du bord est plus claire que le fond sombre situé juste à l’intérieur. La géométrie attendue exclut notamment le petit emplacement secondaire. Sans disque plausible, le comparateur de templates n’est pas appelé pour cette zone. Si le disque est visible mais que son centre est presque uniforme, il est aussi traité comme vide. Les deux cadrages existants (capture Mac et Continuity) sont conservés.
2. **Couleur des bananes et des champignons (`hud_item.py`).** Le détecteur échantillonne l’intérieur du cercle, pour éviter que le décor du circuit ne vote. En HSV, un rouge saturé nettement dominant écarte les bananes simples, doubles et triples ; un jaune saturé nettement dominant écarte les champignons rouges simples, doubles et triples. Le veto exige qu’une couleur couvre au moins 8 % de la zone échantillonnée et dépasse l’autre d’un facteur supérieur à deux. Il ne s’applique pas au champignon doré ni aux autres catégories. Si la couleur est peu informative, le score de ressemblance en niveaux de gris et son écart avec le deuxième candidat restent décisifs.
3. **Fin de roulette (`hud_item.py`).** Deux reconnaissances éparses ne suffisent plus. Il faut au moins trois images distinctes consécutives du même objet, sur au moins 240 ms (360 ms pour la pièce), et un motif visuel stable au centre du disque. Un autre label, une image incertaine ou un changement visuel trop important remet la confirmation à zéro ; un intervalle sans image de plus de 550 ms casse également la confirmation. Une image répétée ne compte pas deux fois. Il faut 1,8 s de disparition continue pour autoriser une nouvelle annonce de la même famille : sur le clip, le champignon doré clignote pendant son utilisation. Passer de trois bananes à deux puis à une reste silencieux.
4. **Annonce différée (`live_demo.py`).** Une annonce qui a attendu la fin d’un virage ne part que si l’objet correspondant est encore confirmé à l’écran. Un bref trou de détection suspend cette annonce ; un emplacement durablement vide ou un autre objet confirmé l’annule. Virages, objets puis classement conservent leur ordre de priorité.

Le modèle de direction, le Ranking Sensor V3, la cadence du classement, les clips ElevenLabs et les fichiers de templates n’ont pas été modifiés. Le script de rejeu (`test_item_detector.py`) utilise les horodatages vidéo, évite de comparer les templates deux fois par image et peut afficher `no_disk`, `empty_disk` ou `uncertain` avec `--show`.

## Vérification

- **34 tests ciblés réussis**, incluant la séparation rouge/jaune pour deux templates volontairement identiques en niveaux de gris, le rejet d’un motif sans cercle et d’un cercle vide, les interruptions de roulette, les doublons d’image, la consommation d’un lot, le clignotement d’un objet et l’annonce d’une vraie pièce. La suite globale n’a pas pu charger sept modules ML : `torchvision` et `scikit-learn` manquent dans l’environnement de la démo.
- **Vidéo WhatsApp** : le rejeu hors ligne à 10 analyses/s a annoncé l’éclair, le champignon doré, un champignon rouge et Bullet Bill. Rien pour la pièce ou les triples bananes. Le Boo du début et la carapace bleue n’ont pas été confirmés.
- **Même vidéo, deux passages consécutifs à environ 3,5 analyses/s**, sans réinitialiser le détecteur au rebouclage : aucune pièce ni triple banane, un seul champignon doré par passage. Le champignon rouge est annoncé au second passage mais raté au premier. Le second passage commence avec un décalage d’échantillonnage, ce qui montre l’effet du choix des images à cadence faible.
- **Enregistrement Mac** : le champignon est toujours annoncé avec le cadrage existant, après 0,4 s au rejeu à 10 analyses/s.

## Limites et prochain essai

La stabilité est un indice de fin de roulette, pas un signal fourni par le jeu. Un objet utilisé très vite peut passer entre les analyses ; à l’inverse, un motif qui reste trompeusement stable peut encore être accepté. Un disque coupé par le cadrage ou trop peu contrasté peut aussi être rejeté. Les rejeux vérifient ces exemples, pas un taux de précision général ni le comportement en direct depuis l’iPhone. Pour mesurer le gain, il faudrait des courses annotées indépendantes des images utilisées comme templates, avec les périodes « vide », « roulette » et « objet réellement reçu ».

Pour retester, relancer la démo existante après avoir arrêté l’ancien processus. Pour isoler le détecteur, sans jouer le son :

```bash
.venv/bin/python demo_try/test_item_detector.py --video "/chemin/vers/course.mp4" --every 0.1 --show
```

Le rejeu à 10 analyses/s ne change pas la cadence cible de la démo, toujours liée à la boucle du modèle de direction.
