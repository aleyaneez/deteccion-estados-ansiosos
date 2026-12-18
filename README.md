# Detección de estados ansiosos en aulas mediante análisis de posturas

Proyecto de Título — Alejandro Yáñez.

Un modelo YOLO11-pose, ajustado (fine-tuning) con un esqueleto propio de 16 keypoints, detecta y sigue (ByteTrack) a cada estudiante. Se marca *contacto mano-cabeza* cuando una mano entra en un radio de `0.5 × largo del torso` alrededor de la cabeza. Un contacto continuo de más de 2 s cuenta como evento de estado ansioso.

```
entrega/
├── inferencia/            ← reproducible (con un video propio)
│   ├── main.py            pipeline: video → keypoints.csv → reporte
│   ├── inference_logic.py lógica de contacto mano-cabeza
│   ├── analyze.py         eventos > 2 s por estudiante
│   ├── test.py            misma lógica, con visualización en pantalla (esqueleto + IDs)
│   ├── bytetrack.yaml     configuración del tracker
│   ├── keypoints-id.txt   índice → nombre de cada keypoint
│   ├── requirements.txt
│   ├── bests/best_final.pt  modelo final (Fase 4)
│   ├── reporte.png        ejemplo de salida de analyze.py
│   ├── errores.png        visualización de test.py (esqueleto + IDs)
│   └── torso2.png         radio de contacto (0.5 × torso) sobre cada cabeza
└── entrenamiento/         ← no reproducible (dataset privado)
    ├── PT-AlejandroYáñez.ipynb  notebook de entrenamiento (Colab, Fases 1–4)
    └── resultados/        curvas, matrices de confusión y results.csv por fase
```

## Inferencia

```bash
cd inferencia
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py
```

`main.py` lee el video desde `INPUT_VIDEO` (línea 9). Cambia esa ruta por tu video. Genera `keypoints.csv` y luego ejecuta `analyze.py`, que imprime la tabla de eventos por estudiante.

Parámetros principales: confianza `0.393` (`main.py`), sensibilidad `0.50` (`inference_logic.py`), umbral `2.0 s` (`analyze.py`).

`test.py` hace lo mismo pero muestra el video anotado (tecla `q` para salir) y escribe `keypoints_test.csv`.

## Entrenamiento

El notebook se ejecutó en Google Colab (GPU) con datasets etiquetados en Roboflow (`WORKSPACE/PROYECTO`, versiones 3 a 8). **Los datasets y el video no se incluyen.** Por eso el notebook se entrega con sus salidas, como registro, y no se puede volver a ejecutar. La API key, el workspace y el proyecto de Roboflow se reemplazaron por `TU_API_KEY_ROBOFLOW`, `WORKSPACE` y `PROYECTO`.

Las fases siguen el capítulo 4.5 del informe (ICIPT_2025_2_INF_17). El informe numera los datasets como versiones 1 a 3. Sus exportaciones en Roboflow corresponden a las versiones v3, v5, v7 y v8.

Validación del mejor modelo de cada fase (salidas del notebook):

| Fase | Modelo base | imgsz | Dataset (informe / Roboflow) | Imgs val | Box mAP50-95 | Pose mAP50 | Pose mAP50-95 |
|---|---|---|---|---|---|---|---|
| 1 | yolo11n-pose | 640 | versión 1, 51 img / v3 | 15 | 0.709 | 0.755 | 0.299 |
| 1 | yolo11s-pose | 640 | versión 1, 51 img / v3 | 15 | 0.726 | 0.770 | 0.340 |
| 1 | yolo11m-pose | 640 | versión 1, 51 img / v3 | 15 | 0.732 | 0.820 | 0.371 |
| 1 | yolo11l-pose | 640 | versión 1, 51 img / v3 | 15 | 0.737 | 0.814 | 0.420 |
| 2 | yolo11s-pose | 960 | versión 2, 51 img + aumentación / v5 | 15 | 0.730 | 0.841 | 0.478 |
| 3 (hito 61 img) | yolo11s-pose | 960 | 61 img + aumentación / v7 | 18 | 0.758 | 0.875 | 0.523 |
| 3 | yolo11s-pose | 960 | versión 3, 70 img + aumentación / v8 | 21 | 0.751 | 0.872 | 0.521 |
| **4 (final)** | **yolo11l-pose** | **960** | **versión 3, 70 img + aumentación / v8** | **21** | **0.755** | **0.878** | **0.579** |

Fases 2 a 4: 200 épocas, augmentations `mosaic=1, mixup=0.15, erasing=0.4, degrees=10, scale=0.6, translate=0.1, fliplr=0.5`. La Fase 4 se entrenó en una GPU A100 (Colab Pro). La inferencia se hizo en una RTX 3060 local.
