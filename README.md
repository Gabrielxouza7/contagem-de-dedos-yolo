# Detector de dedos com YOLO

Este projeto apresenta um sistema de visão computacional de alta performance treinado para detectar e classificar contagem de 0 a 5 com dedos em tempo real. O modelo foi desenvolvido como parte de estudos, com foco em otimização para dispositivos de borda.

## Performance e Resultados Técnicos
O modelo foi treinado por 100 épocas utilizando a arquitetura YOLOv8 Nano, escolhida estrategicamente pelo equilíbrio entre precisão e eficiência computacional para execução em tempo real.

* **Precisão (mAP50):** 0.965.
* **Velocidade de Inferência Local:** Aproximadamente 2.7ms por frame (em ambiente GPU).
* **Otimização de Hiperparâmetros:** Foi utilizado o recurso de tuning do YOLOv8 para realizar iterações automáticas, resultando em uma configuração otimizada de AdamW com lr0: 0.00148.
* **Peso do Modelo:** O arquivo final `best.pt` possui 6.2MB, ideal para deploy em hardware limitado.

### Validação e Análise de Métricas
A robustez do modelo é garantida por uma análise profunda dos logs de treinamento:

* **Matriz de Confusão:** Apresenta uma diagonal dominante, demonstrando altíssima assertividade na distinção entre classes visualmente semelhantes.
* **Convergência de Loss:** As curvas de box_loss, cls_loss e dfl_loss mostram um declínio constante e suave, comprovando que não houve overfitting.
* **Métricas de Precisão/Recall:** Estabilização acima de 0.95, garantindo que o modelo é confiável tanto para evitar falsos positivos quanto para não perder detecções.


## Stack Tecnológica
* **Linguagem:** Python 3.10
* **IA/ML:** YOLOv8 (Ultralytics)
* **Visão Computacional:** OpenCV
* **Gestão de Dependências:** `python-dotenv`

## Configuração e Execução Local

### Arquitetura de Execução
Este projeto roda local no Linux. Foi utilizada uma instalação customizada do PyTorch, versão CPU, para garantir compatibilidade com ambientes de armazenamento limitado (~4.0GB livres).

### Instalação

1.  **Clone o repositório:**
    ```bash
    git clone [https://github.com/Gabrielxouza7/contagem-de-dedos-yolo.git](https://github.com/Gabrielxouza7/contagem-de-dedos-yolo.git)
    cd contagem-de-dedos-yolo
    ```

2.  **Instalação das dependências (Otimizada para CPU):**
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    ```

3.  **Execução:**
    ```bash
    python modelo.py
    ```

## Pipeline de Treinamento (Opcional)

O arquivo treinamento.py está incluído apenas para fins de documentação e reprodutibilidade do experimento.
Não é necessário executar o treinamento para usar o modelo, pois é exigido uma GPU e as dependências completas de visão computacional como Pandas, Matplotlib, Seaborn.