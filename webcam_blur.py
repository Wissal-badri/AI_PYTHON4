import cv2
import face_recognition
import os

# Nom du fichier contenant TA photo (doit être dans le même dossier)
MY_FACE_PATH = "mon_visage.jpg"

def main():
    if not os.path.exists(MY_FACE_PATH):
        print(f"Erreur: Impossible de trouver '{MY_FACE_PATH}'.")
        print("Veuillez placer une photo claire de vous nommée 'mon_visage.jpg' dans ce dossier.")
        return

    print("Chargement de votre visage...")
    my_image = face_recognition.load_image_file(MY_FACE_PATH)
    my_encodings = face_recognition.face_encodings(my_image)
    
    if len(my_encodings) == 0:
        print("Erreur: Aucun visage détecté dans 'mon_visage.jpg'. Veuillez essayer avec une autre photo.")
        return
        
    my_encoding = my_encodings[0]

    # Initialisation de la webcam (0 est l'ID de la webcam par défaut)
    print("Démarrage de la webcam (appuyez sur 'q' pour quitter)...")
    video_capture = cv2.VideoCapture(0)

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Erreur de lecture de la webcam.")
            break

        # Redimensionner l'image pour accélérer le traitement (optionnel mais recommandé)
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        # Convertir l'image BGR (OpenCV) en RGB (face_recognition)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Détecter tous les visages dans l'image actuelle
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            # Mettre à l'échelle (remultiplier par 2 car on avait divisé par 2)
            top, right, bottom, left = [coord * 2 for coord in face_location]
            
            # Vérifier si ce visage correspond au tien
            matches = face_recognition.compare_faces([my_encoding], face_encoding, tolerance=0.5)
            
            if matches[0]:
                # C'est toi ! On dessine un contour vert et on écrit "Moi"
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, "Moi", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                # Inconnu -> On brouille (floutage)
                # On s'assure que les coordonnées sont bien dans les limites de l'image
                top = max(0, top)
                bottom = min(frame.shape[0], bottom)
                left = max(0, left)
                right = min(frame.shape[1], right)
                
                # On extrait la région du visage (ROI - Region Of Interest)
                face_roi = frame[top:bottom, left:right]
                if face_roi.size != 0:
                    # Appliquer un flou gaussien très puissant (les valeurs doivent être impaires)
                    blurred_roi = cv2.GaussianBlur(face_roi, (99, 99), 30)
                    # Remettre la région floutée dans l'image d'origine
                    frame[top:bottom, left:right] = blurred_roi

        cv2.imshow('Webcam - Brouillage des autres visages', frame)

        # Quitter avec la touche 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Libérer les ressources
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
