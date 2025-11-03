import dxcam
import torch
import pydirectinput
import time
import numpy as np
import random
from ultralytics import YOLO

class BCNet(torch.nn.Module):
    def __init__(self, input_size=6):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_size, 256)
        self.fc2 = torch.nn.Linear(256, 128)
        self.mouse_head = torch.nn.Linear(128, 2)
        self.action_head = torch.nn.Linear(128, 4)
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        mouse_delta = self.mouse_head(x)
        action_probs = self.sigmoid(self.action_head(x))
        return torch.cat([mouse_delta, action_probs], dim=1)

# Загрузка
model_path = r"Z:\Ai\cs2_model.pth"
model = BCNet()
model.load_state_dict(torch.load(model_path))
model.eval()

yolo = YOLO('yolov8n.pt')  # Fine-tune на CS2
camera = dxcam.create()
pydirectinput.PAUSE = 0.01

while True:
    frame = camera.grab((0, 0, 1920, 1080))
    if frame is None:
        continue
    
    # State: Из YOLO + fake HUD (замените на реальные parsers)
    results = yolo(frame, conf=0.4)
    state = np.zeros(6, dtype=np.float32)  # Default
    if len(results[0].boxes) > 0:
        box = results[0].boxes[0].xyxy[0].cpu().numpy()
        enemy_center = ((box[0] + box[2]) / 2 / 1920, (box[1] + box[3]) / 2 / 1080)
        dist = np.linalg.norm(np.array(enemy_center) - np.array([0.5, 0.5]))
        angle = np.degrees(np.arctan2(enemy_center[1] - 0.5, enemy_center[0] - 0.5))
        state[:4] = [enemy_center[0], enemy_center[1], dist, abs(angle)]
        # Добавьте health/ammo из OCR или HUD parser (e.g., easyocr)
    
    input_tensor = torch.tensor([state])
    actions = model(input_tensor)[0].detach().numpy()
    
    # Применить actions
    dx, dy = actions[:2] * 10  # Scale deltas
    pydirectinput.move(int(dx + random.uniform(-2,2)), int(dy + random.uniform(-2,2)))  # Управление мышкой
    
    if actions[2] > 0.5:  # Shoot
        pydirectinput.click()
    
    keys = ['w' if actions[3] > 0.5 else None, 'a' if actions[4] > 0.5 else None, 'd' if actions[5] > 0.5 else None]
    for key in keys:
        if key:
            pydirectinput.keyDown(key)
            time.sleep(random.uniform(0.1, 0.3))
            pydirectinput.keyUp(key)
    
    print(f"Actions: Mouse({dx:.1f},{dy:.1f}), Shoot:{actions[2]:.2f}, Fwd:{actions[3]:.2f}, Left:{actions[4]:.2f}, Right:{actions[5]:.2f}")
    time.sleep(random.uniform(0.03, 0.07))  # Анти-детект