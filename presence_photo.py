import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime

# Chemin vers le dossier contenant les photos des étudiants connus
KNOWN_FACES_DIR = "known_faces"
# Photo de la classe à analyser
CLASS_PHOTO_PATH = "photo_classe.jpg"

def load_known_faces():
    known_encodings = []
    known_names = []
    
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        print(f"Veuillez ajouter les photos (ex: Jean.jpg) dans le dossier '{KNOWN_FACES_DIR}' et relancer.")
        return [], []

    print("Chargement des visages connus...")
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(KNOWN_FACES_DIR, filename)
            image = face_recognition.load_image_file(image_path)
            
            # Obtenir l'encodage (on suppose qu'il n'y a qu'un visage par photo)
            encodings = face_recognition.face_encodings(image)
            if len(encodings) > 0:
                encoding = encodings[0]
                known_encodings.append(encoding)
                # Le nom de la personne est le nom du fichier sans l'extension
                name = os.path.splitext(filename)[0]
                known_names.append(name)
            else:
                print(f"Aucun visage trouvé dans {filename}")
                
    return known_encodings, known_names

def mark_attendance(name):
    # Enregistrer la présence dans un fichier CSV
    file_exists = os.path.isfile('presences.csv')
    with open('presences.csv', 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Nom', 'Heure'])
        now = datetime.now()
        dt_string = now.strftime('%Y-%m-%d %H:%M:%S')
        writer.writerow([name, dt_string])

def main():
    known_encodings, known_names = load_known_faces()
    if not known_encodings:
        print("Aucun visage connu chargé. Ajoutez les photos et relancez.")
        return

    if not os.path.exists(CLASS_PHOTO_PATH):
        print(f"Erreur : La photo '{CLASS_PHOTO_PATH}' est introuvable.")
        print("Veuillez ajouter une photo de groupe nommée 'photo_classe.jpg' dans ce dossier.")
        return

    print("Traitement de la photo de classe...")
    class_image = face_recognition.load_image_file(CLASS_PHOTO_PATH)
    # Convertir en BGR pour OpenCV (si on veut dessiner et sauvegarder)
    class_image_bgr = cv2.cvtColor(class_image, cv2.COLOR_RGB2BGR)
    
    # Détection des visages dans l'image de groupe
    face_locations = face_recognition.face_locations(class_image)
    face_encodings = face_recognition.face_encodings(class_image, face_locations)
        
    print(f"{len(face_locations)} visages détectés dans la photo.")

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        
        name = "Inconnu"
        
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]
                mark_attendance(name)
                print(f"Présence notée pour : {name}")

        # Dessiner le rectangle et le nom sur l'image
        top, right, bottom, left = face_location
        cv2.rectangle(class_image_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(class_image_bgr, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    output_file = "resultat_classe.jpg"
    cv2.imwrite(output_file, class_image_bgr)
    print(f"Image résultante avec les identifications enregistrée sous : {output_file}")
    print("Vérifiez le fichier 'presences.csv' pour le rapport de présences.")

if __name__ == "__main__":
    main()
