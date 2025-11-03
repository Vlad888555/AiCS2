# demo_download_default_downloads.py
from seleniumbase import Driver
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

import os, time, glob, shutil, subprocess
from pathlib import Path
from urllib.parse import urljoin

# ========== НАСТРОЙКИ ==========
# Сколько секунд ждать появления и завершения загрузки
DOWNLOAD_START_TIMEOUT = 90    # ждать, что начнётся .crdownload или появится .zip
DOWNLOAD_FINISH_TIMEOUT = 560  # ждать полного завершения (.crdownload исчезнет и появится .zip)
# Паузы между действиями
SHORT_SLEEP = 1
AFTER_CLICK_SLEEP = 2
BETWEEN_MATCHES_SLEEP = 6

# Папки
DEFAULT_DOWNLOADS_DIR = os.path.join(os.getcwd(), "downloaded_files")   # системная папка Downloads
PROJECT_DEMOS_DIR = os.path.join(os.getcwd(), "demos")   # куда положим распакованные демки
os.makedirs(PROJECT_DEMOS_DIR, exist_ok=True)

# ========== ИНИЦИАЛИЗАЦИЯ ДРАЙВЕРА ==========
driver = Driver(uc=True, headless=False)  # минимальные аргументы — не используем unsupported kwargs

# ========== УТИЛИТЫ для скачивания ==========
SEVEN_ZIP_PATH = r"C:\Program Files\7-Zip\7z.exe"  # укажи путь к 7z.exe
DOWNLOAD_WAIT = 560

driver = Driver(uc=True, headless=False)


def wait_for_rar(downloads_dir, timeout=180):
    """Ждём rar-файл без .crdownload"""
    for _ in range(timeout):
        cr = glob.glob(os.path.join(downloads_dir, "*.crdownload"))
        rars = glob.glob(os.path.join(downloads_dir, "*.rar"))
        if rars and not cr:
            return rars[0]
        time.sleep(1)
    return None


def extract_rar_with_7z(rar_path, extract_dir):
    """Распаковка .rar через 7-Zip"""
    os.makedirs(extract_dir, exist_ok=True)
    cmd = [SEVEN_ZIP_PATH, "x", "-y", f"-o{extract_dir}", rar_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode == 0:
        print(f"✅ Распаковано {rar_path} в {extract_dir}")
        # оставляем только Dust2 .dem
        for f in os.listdir(extract_dir):
            fp = os.path.join(extract_dir, f)
            if f.endswith(".dem") and "dust2" in f.lower():
                continue
            os.remove(fp)
    else:
        print(f"❌ Ошибка при распаковке {rar_path}:\n{proc.stderr.decode(errors='ignore')}")


def download_dust2_demos(num_pages=600):
    base_url = "https://www.hltv.org/results?map=de_dust2"

    for _ in range(num_pages):
        url = f"{base_url}&offset={100}"
        driver.uc_open_with_reconnect(url, reconnect_time=6)
        driver.uc_gui_click_captcha()
        time.sleep(5)

        soup = BeautifulSoup(driver.page_source, "html.parser")
        matches = soup.find_all("div", class_="result-con")

        for result in matches:
            a = result.find("a")
            if not a: continue
            match_link = a["href"]
            match_url = urljoin("https://www.hltv.org", match_link)
            match_id = match_link.strip("/").split("/")[-2]

            driver.uc_open_with_reconnect(match_url, reconnect_time=6)
            driver.uc_gui_click_captcha()
            time.sleep(5)

            try:
                elem = WebDriverWait(driver, 10).until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, "a.stream-box[data-demo-link-button]"))
                )
                driver.execute_script("arguments[0].click();", elem)
                print(f"⬇️ Загрузка начата для {match_url}")
            except Exception:
                print(f"⚠️ Нет демо на {match_url}")
                continue

            rar_path = wait_for_rar(DEFAULT_DOWNLOADS_DIR, timeout=DOWNLOAD_WAIT)
            if not rar_path:
                print(f"❌ Не дождался .rar для {match_url}")
                continue

            dest_rar = os.path.join(PROJECT_DEMOS_DIR, f"{match_id}.rar")
            shutil.move(rar_path, dest_rar)
            extract_rar_with_7z(dest_rar, os.path.join(PROJECT_DEMOS_DIR, match_id))

            try: os.remove(dest_rar)
            except: pass

            time.sleep(10)


# Запуск
download_dust2_demos(num_pages=600)
driver.quit()