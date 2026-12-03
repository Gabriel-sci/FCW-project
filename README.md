# Forward Collision Warning (FCW) with YOLOv5 on Raspberry Pi 4

Low-cost embedded system that warns drivers of a possible frontal collision, designed to be installed in older vehicles. Undergraduate research project at Mackenzie Presbyterian University, advised by Prof. Antônio Newton Licciardi Junior.

![Project image](https://github.com/Gabriel-sci/FCW-project/assets/125495002/1df43293-93ed-4fab-976c-068b6c16234d)

## Research publication

The research behind this project is documented in the following publication:

**Sistema Auxiliar de Direção para Diminuição de Acidentes de Trânsito por Meio de Alerta Anticolisão**

[Read the article on ResearchGate](https://www.researchgate.net/publication/376647335_SISTEMA_AUXILIAR_DE_DIRECAO_PARA_DIMINUICAO_DE_ACIDENTES_DE_TRANSITO_POR_MEIO_DE_ALERTA_ANTICOLISAO)

## Problem
Driver inattention is a major cause of traffic accidents, and cars with factory-installed driver assistance systems (ADAS) are out of reach for much of the Brazilian population.

## How it works
1. The Pi Camera captures the road ahead.
2. A YOLOv5n model detects vehicles.
3. The system estimates their relative speed (km/h).
4. An alert is raised when there is a risk of collision.

## Tech stack
Python, YOLOv5n, OpenCV, ONNX, Raspberry Pi 4, Pi Camera

## Model
- Trained for 150 epochs with a batch size of 4
- Exported to ONNX (`model.onnx`) for faster CPU inference
- Dataset: [FCW dataset on Roboflow](https://universe.roboflow.com/ic-8viu9/fcw_dataset)

## Getting started
```bash
git clone https://github.com/Gabriel-sci/FCW-project.git
cd FCW-project
pip install -r https://raw.githubusercontent.com/ultralytics/yolov5/master/requirements.txt
python application.py
```

## Results and limitations
- Object detection performed well on the trained classes.
- Relative speed estimation worked in CPU tests.
- On the Raspberry Pi 4 the frame rate was about 2.5 FPS, still too low for efficient real-time use.

## Next steps
- Increase the frame rate on embedded hardware (lighter model or hardware accelerator).
