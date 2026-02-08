import cv2
from ultralytics import YOLO

# Carrega o modelo treinado em notebook.py
model = YOLO('best.pt') 

# Inicia a captura da Webcam 
cap = cv2.VideoCapture(0)

print("Pressione 'q' para sair.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Executa a inferência
    results = model(frame, stream=True, conf=0.5, imgsz=640)

    for r in results:
        # Desenha as caixas e nomes das classes no vídeo
        annotated_frame = r.plot()
        
        # Contagem baseada nas classes 0 a 5
        for box in r.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]
            print(f"Detectado: {label}")

    # Exibe o resultado na janela
    cv2.imshow("Detector de Dedos", annotated_frame)

    # Sai do loop se apertar a tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()