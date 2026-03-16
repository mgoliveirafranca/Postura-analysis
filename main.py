import cv2
import mediapipe as mp
import numpy as np
import json
import time
import matplotlib.pyplot as plt

# Configurações iniciais
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

log_postura = []
ultimo_registro = time.time()

def calcular_angulo(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radianos = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angulo = np.abs(radianos * 180.0 / np.pi)
    return 360 - angulo if angulo > 180.0 else angulo

cap = cv2.VideoCapture(0)

print("Pressione 'q' para sair e gerar o gráfico.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    try:
        landmarks = results.pose_landmarks.landmark
        
        # Pega as coordenadas (usando o lado esquerdo como referência)
        orelha = [landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].x, landmarks[mp_pose.PoseLandmark.LEFT_EAR.value].y]
        ombro = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        quadril = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        angulo = calcular_angulo(orelha, ombro, quadril)
        
        # Lógica de Log (Salva a cada 1 segundo)
        if time.time() - ultimo_registro > 1.0:
            log_postura.append({"timestamp": time.ctime(), "angulo": round(angulo, 2)})
            ultimo_registro = time.time()

        # Alerta visual
        cor = (0, 255, 0) if angulo > 150 else (0, 0, 255)
        cv2.putText(image, f"Angulo: {int(angulo)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, cor, 2)
        
    except:
        pass

    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    cv2.imshow('Monitor de Postura Pro', image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Salvar JSON e Gerar Gráfico
cap.release()
cv2.destroyAllWindows()

with open('log_postura.json', 'w') as f:
    json.dump(log_postura, f, indent=4)

if log_postura:
    angulos = [d['angulo'] for d in log_postura]
    plt.plot(angulos, color='blue', linestyle='-')
    plt.axhline(y=150, color='r', linestyle='--', label='Limite Postura Ruim')
    plt.title('Evolução da Postura ao Longo do Tempo')
    plt.ylabel('Ângulo (Orelha-Ombro-Quadril)')
    plt.xlabel('Tempo (Segundos)')
    plt.legend()
    plt.show()