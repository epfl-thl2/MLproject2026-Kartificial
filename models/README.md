# Modèle de référence Kartificial

[`spatial-v3-seed45.pt`](spatial-v3-seed45.pt) est le checkpoint ResNet18 spatial
utilisé pour le replay iPhone de Mario Kart Stadium. Il a été sélectionné à
l'époque 3 sur la validation v3. Il contient les poids, l'ordre des classes,
la taille d'entrée, la normalisation et le masque historique du kart.

| Évaluation v3 | Images | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Validation | 3 897 | 68,33 % | 0,6637 |
| Test par piste | 6 178 | 65,49 % | 0,6207 |

Pour prédire sur une image RGB déjà recadrée sur la route au format de P1,
exécuter depuis la racine du dépôt :

```bash
python -m ml.predict --checkpoint models/spatial-v3-seed45.pt --checkpoint-id spatial-v3-seed45 --image chemin/vers/image.jpg --timestamp-s 12.4 --video ghosts
```

Le script applique le masque, redimensionne à 224×224 et renvoie les trois
scores avec le timestamp et l'identifiant du checkpoint. Utiliser
`--video nml_48_tracks` pour les images de cette source.

SHA-256 : `642369744f4ccb0e90f78e6e7b3642730ffe6243fbe40cc18370e031ff300171`
