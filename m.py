import os
import numpy as np
import h5py  # Для HDF5 датасета (как в BC проектах)
from demoparser2 import DemoParser  # Или from awpy import Demo (альтернатива)

def parse_demo_to_dataset(demo_path, output_dir='dataset'):
    """
    Парсит .dem, извлекает states и actions, сохраняет в HDF5.
    - State: [tick, player_X, Y, Z, velocity_X,Y,Z, health, team, is_alive, weapon]
    - Action: [shoot (1/0), move_delta_X,Y,Z, kill (1/0)] — infer из events и deltas.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    parser = DemoParser(demo_path)
    
    # Извлечь ticks (states)
    tick_fields = ["X", "Y", "Z", "velocity_X", "velocity_Y", "velocity_Z", 
                   "health", "team_num", "is_alive", "active_weapon", "ping"]
    ticks = parser.parse_ticks(tick_fields)
    ticks_np = np.array(ticks)  # Конверт в numpy для ML
    
    # Извлечь events (actions)
    fires = parser.parse_event("weapon_fire", player=["X", "Y", "Z", "steamid"])
    kills = parser.parse_event("player_death", player=["attacker_steamid", "victim_steamid"])
    grenades = parser.parse_event("hegrenade_detonate", other=["thrower_X", "thrower_Y"])
    
    # Infer actions: Для каждого tick — check if event occurred (shoot=1 if fire at tick)
    actions = np.zeros((len(ticks_np), 6))  # [shoot, kill, grenade, delta_vel_X, Y, Z]
    for i in range(1, len(ticks_np)):
        # Delta movement как action (behavioral cloning infer)
        actions[i-1, 3:6] = ticks_np[i, 3:6] - ticks_np[i-1, 3:6]  # Delta velocity
    
    # Match events to ticks (пример: shoot if fire event near tick)
    for fire in fires:
        closest_tick_idx = np.argmin(np.abs(ticks_np[:, 0] - fire['tick']))  # Match by tick
        actions[closest_tick_idx, 0] = 1  # Shoot action
    
    for kill in kills:
        closest_tick_idx = np.argmin(np.abs(ticks_np[:, 0] - kill['tick']))
        actions[closest_tick_idx, 1] = 1  # Kill action
    
    # Сохранить в HDF5 (для BC: states как X, actions как y)
    output_path = os.path.join(output_dir, os.path.basename(demo_path) + '.h5')
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('states', data=ticks_np)  # Shape: (num_ticks, num_fields)
        f.create_dataset('actions', data=actions)  # Shape: (num_ticks, num_actions)
    
    print(f"Датасет сохранён: {output_path}, ticks: {len(ticks_np)}, actions matched.")

# Автоматизация для папки демо
def automate_dataset_from_demos(demo_dir, output_dir='dataset'):
    for file in os.listdir(demo_dir):
        if file.endswith('.dem'):
            parse_demo_to_dataset(os.path.join(demo_dir, file), output_dir)

# Пример запуска
automate_dataset_from_demos('Z:\Ai\demos')