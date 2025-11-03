import polars as pl
import numpy as np
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# === ПУТИ ===
BASE_DIR = r"C:\Users\User\Desktop\Ai"
OUTPUT_DIR = os.path.join(BASE_DIR, "output_data")
MODEL_PATH = os.path.join(BASE_DIR, "cs2_model.pth")

# Шаг 1: Загрузка и объединение всех CSV
csv_files = glob.glob(os.path.join(OUTPUT_DIR, "*.csv"))
if not csv_files:
    raise ValueError("Нет CSV-файлов в output_data!")

print(f"🔍 Найдено {len(csv_files)} CSV для обработки")

dfs = []
for file in csv_files:
    df = pl.read_csv(file)
    dfs.append(df)

combined_df = pl.concat(dfs)
print(f"📊 Объединённый датасет: {combined_df.shape} строк")

# Шаг 2: Предобработка
# Удаляем невалидные строки (None в ключевых колонках)
combined_df = combined_df.drop_nulls(subset=["dist", "angle_diff", "fired"])

# Выбираем признаки и цель
features = ["dist", "angle_diff"]  # Добавьте больше: "X", "Y", "Z" и т.д. для полноты
X = combined_df.select(features).to_numpy()
y = combined_df["fired"].to_numpy()

# Нормализация
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Аугментация: Добавляем шум к train (опционально, 10% шума)
noise = np.random.normal(0, 0.1, X_train.shape)
X_train_aug = X_train + noise * X_train  # Масштабированный шум

# PyTorch Dataset
class CS2Dataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # Для BCE

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = CS2Dataset(X_train_aug, y_train)
test_dataset = CS2Dataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Шаг 3: Модель (MLP для классификации)
class AimNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)  # Бинарный выход
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

input_size = X.shape[1]  # Кол-во признаков
model = AimNet(input_size)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCELoss()

# Обучение
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

epochs = 50
for epoch in range(epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss / len(train_loader):.4f}")

# Оценка
model.eval()
y_pred = []
y_true = []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        preds = (outputs > 0.5).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y_batch.numpy())

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")

# Сохранение модели
torch.save(model.state_dict(), MODEL_PATH)
print(f"✅ Модель сохранена: {MODEL_PATH}")