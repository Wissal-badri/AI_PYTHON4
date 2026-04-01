# AI_PYTHON4

Ce projet contient deux applications principales basées sur la reconnaissance faciale en Python utilisant les bibliothèques `OpenCV` et `face_recognition`.

## 1. Détection des présences sur photo (`presence_photo.py`)
Ce script analyse une photo de groupe (`photo_classe.jpg`) pour identifier les visages des personnes figurant dans le dossier `known_faces/`.
- **Fonctionnement :** Il compare chaque visage détecté sur la photo de classe avec les visages connus.
- **Résultat :** Il trace un cadre vert autour des visages reconnus avec leur nom, enregistre une nouvelle image (`resultat_classe.jpg`) et note les présences dans un fichier CSV (`presences.csv`) incluant l'heure exacte.

## 2. Floutage en temps réel avec la Webcam (`webcam_blur.py`)
Ce script active la webcam pour faire de la reconnaissance faciale en temps réel.
- **Fonctionnement :** Il charge votre photo de référence personnelle (`mon_visage.jpg`) et analyse le flux vidéo en l'utilisant comme point de comparaison.
- **Résultat :** Si votre visage est détecté, il l'entoure d'un rectangle vert avec la description "Moi". Tout autre visage non reconnu est détecté et intentionnellement flouté (effet de brouillage) pour des raisons de confidentialité. Appuyez sur la touche `q` pour quitter l'affichage webcam.

## Installation et Utilisation
1. Les dépendances sont listées dans `requirements.txt`. Il est conseillé d'utiliser Anaconda (surtout sous Windows) :
   ```bash
   conda install -c conda-forge face_recognition opencv numpy
   ```
2. Ajoutez les photos requises (`mon_visage.jpg`, `photo_classe.jpg`, et les images dans `known_faces/`) dans le dossier de travail.
3. Exécutez l'un des deux scripts :
   ```bash
   python presence_photo.py
   # ou
   python webcam_blur.py
   ```
