import numpy as np


def calculate_distance(kp1, kp2):
    """Calcula la distancia euclidiana entre dos puntos (x, y)."""
    return np.sqrt((kp1[0] - kp2[0]) ** 2 + (kp1[1] - kp2[1]) ** 2)


def detect_head_touch(kps, confs, min_confidence=0.393, sensitivity=0.50):
    """
    Lógica pura para determinar si hay contacto mano-cabeza.
    Retorna un diccionario con métricas y el booleano final.
    """
    IDX_HEAD, IDX_NECK, IDX_BASE = 0, 1, 9
    IDX_LHAND, IDX_RHAND = 4, 7

    torso_len = -1
    if confs[IDX_NECK] > min_confidence and confs[IDX_BASE] > min_confidence:
        torso_len = calculate_distance(kps[IDX_NECK], kps[IDX_BASE])

    # Estructura base del resultado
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

    # Cálculo del umbral dinámico
    threshold = torso_len * sensitivity
    result["threshold_radius"] = int(threshold)

    # Análisis Mano Izquierda
    if confs[IDX_LHAND] > min_confidence and confs[IDX_HEAD] > min_confidence:
        dist = calculate_distance(kps[IDX_LHAND], kps[IDX_HEAD])
        result["dist_lh_head"] = round(dist, 2)
        result["lh_touching_head"] = dist < threshold

    # Análisis Mano Derecha
    if confs[IDX_RHAND] > min_confidence and confs[IDX_HEAD] > min_confidence:
        dist = calculate_distance(kps[IDX_RHAND], kps[IDX_HEAD])
        result["dist_rh_head"] = round(dist, 2)
        result["rh_touching_head"] = dist < threshold

    # Conclusión final
    result["touching_head"] = result["lh_touching_head"] or result["rh_touching_head"]

    return result
