import awpy
import polars as pl
import numpy as np
import os
import glob

# === ПУТИ ===
BASE_DIR = r"Z:\Ai"
DEMOS_DIR = os.path.join(BASE_DIR, "demos")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

demo_folders = [f for f in glob.glob(os.path.join(DEMOS_DIR, "*")) if os.path.isdir(f)]
print(f"🔍 Найдено {len(demo_folders)} демо для обработки")

for folder in demo_folders:
    demo_id = os.path.basename(folder)
    demo_path = os.path.join(folder)
    dem_files = sorted([f for f in os.listdir(demo_path) if f.endswith(".dem")])
    if not dem_files:
        print(f"⚠️ Нет .dem файлов в {folder}, пропуск")
        continue
    demo_file = os.path.join(demo_path, dem_files[0])

    try:
        # Загружаем демо с расширенными пропсами для robustness
        dem = awpy.Demo(demo_file, verbose=True)
        dem.parse(player_props=["X", "Y", "Z", "pitch", "yaw", "side", "health", "name"])
    except Exception as e:
        print(f"❌ Ошибка парсинга {demo_file}: {e}")
        continue

    # Извлекаем данные
    ticks = dem.ticks
    fires = dem.events["weapon_fire"]
    hits = dem.events["player_hurt"]

    dataset = []
    none_health_count = 0  # Для логирования None

    print("⏳ Обработка тиков...")

    for tick in ticks["tick"].unique():
        frame = ticks.filter(pl.col("tick") == tick)
        players_list = list(frame.iter_rows(named=True))  # Список dict'ов

        for player in players_list:
            if player["health"] is None or player["health"] <= 0:
                if player["health"] is None:
                    none_health_count += 1
                continue

            # Фикс: Добавляем проверку None для здоровья врагов
            enemies = [e for e in players_list if e["side"] != player["side"] and e["health"] is not None and e["health"] > 0]
            if not enemies:
                continue

            # Находим ближайшего врага
            distances = [np.linalg.norm([
                e["X"] - player["X"],
                e["Y"] - player["Y"],
                e["Z"] - player["Z"]
            ]) for e in enemies]
            nearest_idx = np.argmin(distances)
            nearest_enemy = enemies[nearest_idx]
            dist = distances[nearest_idx]

            # Разница в направлении прицела
            dx = nearest_enemy["X"] - player["X"]
            dy = nearest_enemy["Y"] - player["Y"]
            enemy_yaw = np.degrees(np.arctan2(dy, dx))
            angle_diff = abs(enemy_yaw - player["yaw"]) % 360
            if angle_diff > 180:
                angle_diff = 360 - angle_diff

            # Проверяем, стрелял ли игрок в этот тик
            fired = int(
                fires.filter(
                    (pl.col("user_name") == player["name"]) &
                    (pl.col("tick") == tick)
                ).height > 0
            )

            # Проверяем, попал ли игрок в этот тик
            hit = int(
                hits.filter(
                    (pl.col("attacker_name") == player["name"]) &
                    (pl.col("tick") == tick)
                ).height > 0
            )

            # Добавляем запись
            dataset.append({
                "tick": tick,
                "player": player["name"],
                "X": player["X"],
                "Y": player["Y"],
                "Z": player["Z"],
                "yaw": player["yaw"],
                "pitch": player["pitch"],
                "enemy_X": nearest_enemy["X"],
                "enemy_Y": nearest_enemy["Y"],
                "enemy_Z": nearest_enemy["Z"],
                "dist": dist,
                "angle_diff": angle_diff,
                "fired": fired,
                "hit": hit
            })

    if not dataset:
        print(f"⚠️ Нет данных для {demo_id}, пропуск сохранения")
        continue

    df = pl.DataFrame(dataset)
    output_path = os.path.join(OUTPUT_DIR, f"{demo_id}_dataset.csv")
    df.write_csv(output_path)
    print(f"✅ Сохранено: {output_path} ({len(df)} строк)")
    print(f"📊 None в health: {none_health_count} случаев")

print("🏁 Обработка завершена!")