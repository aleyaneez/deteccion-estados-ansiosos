from ultralytics import YOLO
import cv2 as cv
import pandas as pd
import numpy as np

input_path = "tests/mdd 01-08 2025-08-01 14-20-05.mp4"
output_csv = "keypoints_test.csv"

cap = cv.VideoCapture(input_path)
fps = cap.get(cv.CAP_PROP_FPS)
model = YOLO("bests/best_final.pt")

CONFIDENCE = 0.393

SKELETON_CONNECTIONS = [
    (0, 1),  # Head -> Neck
    (1, 8),  # Neck -> Center Torso
    (8, 9),  # Center Torso -> Base Torso
    (1, 2),  # Neck -> Left Shoulder
    (2, 3),  # Left Shoulder -> Left Elbow
    (3, 4),  # Left Elbow -> Left Hand
    (1, 5),  # Neck -> Right Shoulder
    (5, 6),  # Right Shoulder -> Right Elbow
    (6, 7),  # Right Elbow -> Right Hand
    (9, 10),  # Base Torso -> Left Hip
    (10, 11),  # Left Hip -> Left Knee
    (11, 12),  # Left Knee -> Left Foot
    (9, 13),  # Base Torso -> Right Hip
    (13, 14),  # Right Hip -> Right Knee
    (14, 15),  # Right Knee -> Right Foot
]


def get_color(idx):
    if idx == 0:
        return (255, 255, 255)  # Cabeza: Blanco
    elif idx == 1:
        return (0, 255, 0)  # Cuello: Verde
    elif idx in [8, 9]:
        return (255, 0, 255)  # Torso Central: Purpura
    elif idx in [2, 3, 4]:
        return (255, 0, 0)  # Brazo Izq: Azul
    elif idx in [5, 6, 7]:
        return (0, 0, 255)  # Brazo Der: Rojo
    elif idx in [10, 11, 12]:
        return (0, 128, 255)  # Pierna Izq: Naranja
    elif idx in [13, 14, 15]:
        return (0, 255, 247)  # Pierna Der: Amarillo
    return (0, 0, 0)


def calculate_distance(kp1, kp2):
    return np.sqrt((kp1[0] - kp2[0]) ** 2 + (kp1[1] - kp2[1]) ** 2)


def head_touch(kps, confs, sensitivity=0.50):
    """
    Analiza si las manos están cerca de la cabeza basándose en la longitud del torso.
    Si las manos entran en un radio de la longitud del torso * sensitivity, se considera que están tocando la cabeza.
    """
    IDX_HEAD, IDX_NECK, IDX_BASE = 0, 1, 9
    IDX_LHAND, IDX_RHAND = 4, 7

    # Calcular Longitud del Torso (Referencia)
    torso_len = -1
    if confs[IDX_NECK] > CONFIDENCE and confs[IDX_BASE] > CONFIDENCE:
        torso_len = calculate_distance(kps[IDX_NECK], kps[IDX_BASE])

    # Valores por defecto
    result = {
        "torso_len": round(torso_len, 2),
        "dist_lh_head": -1,
        "lh_touching_head": False,
        "dist_rh_head": -1,
        "rh_touching_head": False,
        "touching_head": False,
        "threshold_radius": 0,
    }

    if torso_len <= 0:
        return result

    # Definir Umbral Dinámico
    threshold = torso_len * sensitivity
    result["threshold_radius"] = int(threshold)

    # Analizar Mano Izquierda
    if confs[IDX_LHAND] > CONFIDENCE and confs[IDX_HEAD] > CONFIDENCE:
        dist = calculate_distance(kps[IDX_LHAND], kps[IDX_HEAD])
        result["dist_lh_head"] = round(dist, 2)
        result["lh_touching_head"] = dist < threshold

    # Analizar Mano Derecha
    if confs[IDX_RHAND] > CONFIDENCE and confs[IDX_HEAD] > CONFIDENCE:
        dist = calculate_distance(kps[IDX_RHAND], kps[IDX_HEAD])
        result["dist_rh_head"] = round(dist, 2)
        result["rh_touching_head"] = dist < threshold

    # Estado Global
    result["touching_head"] = result["lh_touching_head"] or result["rh_touching_head"]

    return result


data_buffer = []

frame_count = 0
print("Procesando...")

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        timestamp = frame_count / fps

        # Tracking con persistencia
        results = model.track(
            frame,
            conf=CONFIDENCE,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        if results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.int().cpu().tolist()
            classes = results[0].boxes.cls.int().cpu().tolist()
            keypoints_xy = results[0].keypoints.xy.cpu().numpy()
            keypoints_conf = results[0].keypoints.conf.cpu().numpy()

            for i, track_id in enumerate(track_ids):
                person_data = {
                    "frame": frame_count,
                    "timestamp": round(timestamp, 3),
                    "person_id": track_id,
                    "class_id": classes[i],
                }

                kps = keypoints_xy[i]
                confs = keypoints_conf[i]

                for kp_idx in range(16):
                    person_data[f"k{kp_idx}_x"] = round(kps[kp_idx][0], 2)
                    person_data[f"k{kp_idx}_y"] = round(kps[kp_idx][1], 2)
                    person_data[f"k{kp_idx}_conf"] = round(confs[kp_idx], 2)

                head_touch_result = head_touch(kps, confs)
                person_data.update(head_touch_result)

                data_buffer.append(person_data)

                # Etiqueta
                head_x = int(kps[0][0])
                head_y = int(kps[0][1])
                label_text = f"ID: {track_id}"
                cv.putText(
                    frame,
                    label_text,
                    (head_x, head_y - 20),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                # Esqueleto
                for p1_idx, p2_idx in SKELETON_CONNECTIONS:
                    if confs[p1_idx] > CONFIDENCE and confs[p2_idx] > CONFIDENCE:
                        pt1 = (int(kps[p1_idx][0]), int(kps[p1_idx][1]))
                        pt2 = (int(kps[p2_idx][0]), int(kps[p2_idx][1]))

                        # Se usa el color del punto destino para la línea
                        line_color = get_color(p2_idx)

                        cv.line(frame, pt1, pt2, line_color, 2)
                # Keypoints
                for i, (x, y) in enumerate(kps):
                    if confs[i] > CONFIDENCE:
                        color = get_color(i)
                        cv.circle(frame, (int(x), int(y)), 5, color, -1)
                        # Mostrar índice del keypoint
                        cv.putText(
                            frame,
                            str(i),
                            (int(x) + 5, int(y) - 5),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1,
                        )

                radius = head_touch_result["threshold_radius"]
                if radius > 0 and confs[0] > CONFIDENCE:
                    circle_color = (
                        (0, 0, 255)  # Rojo si tocó la cabeza
                        if head_touch_result["touching_head"]
                        else (0, 255, 0)  # Verde si no tocó la cabeza
                    )
                    # cv.circle(frame, (head_x, head_y), radius, circle_color, 2)

        cv.imshow("YOLO Pose", frame)
        if cv.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("Interrupción detectada. Guardando datos")

finally:
    if data_buffer:
        print(f"Guardando {len(data_buffer)} registros en CSV")
        df = pd.DataFrame(data_buffer)

        fixed_cols = [
            "frame",
            "timestamp",
            "person_id",
            "class_id",
            "touching_head",
        ]
        other_cols = [c for c in df.columns if c not in fixed_cols]
        df = df[fixed_cols + other_cols]

        df.to_csv(output_csv, index=False)
        print(f"Guardado exitoso en {output_csv}")
    else:
        print("No se detectaron datos para guardar.")

    cap.release()
    cv.destroyAllWindows()
