import os
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO

load_dotenv()
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not ROBOFLOW_API_KEY:
    raise ValueError("Erro: ROBOFLOW_API_KEY não encontrada. Verifique seu arquivo .env")

# Download do dataset no Roboflow
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("task-8-5melv").project("fingers-aolvo")
version = project.version(1)
dataset = version.download("yolov8")


model = YOLO('yolov8n.pt')

# Tune para encontrar os melhores hiperparâmetros
model.tune(
    data=f"{dataset.location}/data.yaml",
    epochs=30,      
    iterations=10,  
    optimizer='AdamW',
    imgsz=640
)

# Treinamento com os hiperparâmetros dados do Tune
model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    name='yolo_dedos',
    save=True
)