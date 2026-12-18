from ultralytics import YOLO
import cv2 as cv
import pandas as pd
import time
import subprocess
import sys
import inference_logic as logic

INPUT_VIDEO = "tests/mdd 01-08 2025-08-01 14-20-05.mp4"
OUTPUT_CSV = "keypoints.csv"
MODEL_PATH = "bests/best_final.pt"
CONFIDENCE = 0.393

model = YOLO(MODEL_PATH)
cap = cv.VideoCapture(INPUT_VIDEO)

fps = cap.get(cv.CAP_PROP_FPS)
total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

data_buffer = []
frame_count = 0
start_time = time.time()
csv_saved = False

print(f"Video: {INPUT_VIDEO}")
print(f"Frames Totales: {total_frames} | FPS: {fps:.2f}")

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        timestamp = frame_count / fps

        # Inferencia YOLO
        results = model.track(
            frame,
            conf=CONFIDENCE,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        # Extracción y Lógica
        if results[0].boxes.id is not None:
            # Mover a CPU una sola vez para velocidad
            track_ids = results[0].boxes.id.int().cpu().tolist()
            classes = results[0].boxes.cls.int().cpu().tolist()
            # xy y conf vienen como tensores, se pasan a numpy
            keypoints_xy = results[0].keypoints.xy.cpu().numpy()
            keypoints_conf = results[0].keypoints.conf.cpu().numpy()

            for i, track_id in enumerate(track_ids):
                # Datos base
                person_data = {
                    "frame": frame_count,
                    "timestamp": round(timestamp, 3),
                    "person_id": track_id,
                    "class_id": classes[i],
                }

                kps = keypoints_xy[i]
                confs = keypoints_conf[i]

                # Guardar coordenadas crudas
                for kp_idx in range(16):
                    person_data[f"k{kp_idx}_x"] = round(kps[kp_idx][0], 2)
                    person_data[f"k{kp_idx}_y"] = round(kps[kp_idx][1], 2)
                    person_data[f"k{kp_idx}_conf"] = round(confs[kp_idx], 2)

                # Lógica de Negocio
                analysis_result = logic.detect_head_touch(
                    kps, confs, min_confidence=CONFIDENCE
                )

                person_data.update(analysis_result)
                data_buffer.append(person_data)

        # Feedback visual en consola
        if frame_count % 100 == 0:
            elapsed = time.time() - start_time
            fps_proc = frame_count / elapsed
            print(f"Procesando: {frame_count}/{total_frames} ({fps_proc:.1f} FPS)...")

except KeyboardInterrupt:
    print("\n[!] Interrupción manual detectada.")

finally:
    total_time = time.time() - start_time
    print(f"\n[OK] Extracción finalizada en {total_time:.2f} segundos.")
    cap.release()

    # Guardado de Datos
    if data_buffer:
        print(f"Guardando {len(data_buffer)} registros...")
        df = pd.DataFrame(data_buffer)

        # Ordenar columnas
        cols_priority = ["frame", "timestamp", "person_id", "touching_head"]
        cols_others = [c for c in df.columns if c not in cols_priority]
        df = df[cols_priority + cols_others]

        df.to_csv(OUTPUT_CSV, index=False)
        print(f"Archivo generado: {OUTPUT_CSV}")
        csv_saved = True
    else:
        print("[WARN] No se detectaron datos.")

    # Ejecución de Análisis
    if csv_saved:
        cmd = [sys.executable, "analyze.py", "--source", OUTPUT_CSV, "--fps", str(fps)]
        subprocess.run(cmd)
