import pandas as pd
import argparse
import sys
import os


def run_analysis(csv_path, fps_video):
    if not os.path.exists(csv_path):
        print(f"Error: No se encontró el archivo {csv_path}")
        return

    # Umbral de tiempo en segundos convertido a frames
    MIN_SECONDS = 2.0
    MIN_FRAMES = int(fps_video * MIN_SECONDS)

    print(f"\n--- Reporte de Estado Ansioso ---")
    print(f"Fuente: {csv_path}")
    print(f"FPS Video: {fps_video:.2f}")
    print(f"Umbral: > {MIN_SECONDS}s ({MIN_FRAMES} frames) de contacto continuo.")

    df = pd.read_csv(csv_path)
    df = df.sort_values(by=["person_id", "frame"])

    unique_people = df["person_id"].unique()

    print("-" * 70)
    print(f"{'ID Estudiante':<15} | {'Eventos (>2s)':<15} | {'Duración Total (s)':<20}")
    print("-" * 70)

    any_detection = False

    for pid in unique_people:
        person_df = df[df["person_id"] == pid].copy()

        # Detectar cambios de False->True en bloques
        person_df["block"] = (
            person_df["touching_head"] != person_df["touching_head"].shift()
        ).cumsum()

        # Filtrar solo bloques True
        touch_events = person_df[person_df["touching_head"] == True]

        if touch_events.empty:
            continue

        # Contar frames por bloque
        event_counts = touch_events.groupby("block")["frame"].count()

        # Filtro de Tiempo
        anxious_events = event_counts[event_counts >= MIN_FRAMES]

        num_events = len(anxious_events)

        if num_events > 0:
            total_duration = anxious_events.sum() / fps_video
            print(f"{pid:<15} | {num_events:<15} | {total_duration:.2f}")
            any_detection = True

    if not any_detection:
        print("Resultados: No se detectaron patrones de ansiedad sostenida.")
    print("-" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analizar CSV de Keypoints")
    parser.add_argument("--source", type=str, required=True, help="Ruta del CSV")
    parser.add_argument(
        "--fps", type=float, required=True, help="FPS del video original"
    )

    args = parser.parse_args()

    run_analysis(args.source, args.fps)
