import matplotlib
matplotlib.use("Agg")  # ⚡ обязательно до импорта pyplot

from awpy import Demo
from awpy.plot import plot, PLOT_SETTINGS
import polars as pl
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import numpy as np
import os

# === 1. Загружаем демо ===
dem_path = "demos/2386669/m1x-vs-mana-m1-dust2.dem"
dem = Demo(dem_path, verbose=True)
dem.parse(player_props=["health", "armor", "pitch", "yaw"])

# === 2. Подготовка для видео ===
os.makedirs("output_frames", exist_ok=True)
ticks_unique = dem.ticks["tick"].unique().sort()
frame_skip = 20  # каждый 20-й тик

# === 3. Настройки видео ===
output_video = "demo_replay.mp4"
fps = 30
frame_size = (1024, 1024)
video_writer = cv2.VideoWriter(
    output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size
)

# === 4. Определяем, какая колонка брони есть ===
armor_col = "armor_value" if "armor_value" in dem.ticks.columns else "armor"

# === 5. Основной цикл визуализации ===
for i, tick in enumerate(tqdm(ticks_unique[::frame_skip], desc="Processing demo ticks")):
    frame_df = dem.ticks.filter(pl.col("tick") == tick).select(
        ["X", "Y", "Z", "health", armor_col, "pitch", "yaw", "side", "name"]
    )

    points = []
    point_settings = []

    for row in frame_df.iter_rows(named=True):
        points.append((row["X"], row["Y"], row["Z"]))
        settings = PLOT_SETTINGS[row["side"]].copy()
        settings.update(
            {
                "hp": row["health"],
                "armor": row[armor_col],
                "direction": (row["pitch"], row["yaw"]),
                "label": row["name"],
            }
        )
        point_settings.append(settings)

    # === 6. Построение кадра ===
    fig, ax = plot(map_name="de_dust2", points=points, point_settings=point_settings)
    fig.canvas.draw()

    img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    img = img[..., :3]  # убираем альфа-канал
    img = cv2.resize(img, frame_size)

    video_writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    plt.close(fig)

# === 7. Сохраняем видео ===
video_writer.release()
print(f"✅ Видео сохранено: {output_video}")
