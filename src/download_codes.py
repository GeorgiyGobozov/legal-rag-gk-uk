"""
Оптимизированный скрипт загрузки и подготовки полных текстов кодексов РФ:
- ГК РФ (Гражданский кодекс РФ): PDF из официальной выгрузки (633 стр.)
- УК РФ (Уголовный кодекс РФ): многопоточная загрузка всех 534 статей и объединение в uk_rf.txt
"""

import os
import re
import json
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW_DIR = Path("data/raw")


def download_gk_rf():
    """Загружает официальный текст Гражданского кодекса РФ (все 4 части) в формате PDF."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gk_pdf_path = RAW_DIR / "gk_rf.pdf"
    
    if gk_pdf_path.exists() and gk_pdf_path.stat().st_size > 1_000_000:
        print(f"[ГК РФ] Файл {gk_pdf_path} уже загружен ({gk_pdf_path.stat().st_size / 1024 / 1024:.1f} МБ).", flush=True)
        return
        
    url = "https://raw.githubusercontent.com/BorisTerminator/rag-mcp-agent/main/garant_grajdansky_kodeks_rf.pdf"
    print(f"[ГК РФ] Загрузка полного текста ГК РФ в {gk_pdf_path}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as response, open(gk_pdf_path, "wb") as out_file:
        out_file.write(response.read())
    print(f"[ГК РФ] Успешно загружен {gk_pdf_path} ({gk_pdf_path.stat().st_size / 1024 / 1024:.1f} МБ).", flush=True)


def fetch_single_article(item, base_raw_url):
    """Загружает и очищает одну статью УК РФ."""
    encoded_name = urllib.parse.quote(item["name"])
    art_url = base_raw_url + encoded_name
    req = urllib.request.Request(art_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            content = r.read().decode("utf-8")
        
        chap_match = re.search(r'глава:\s*"([^"]+)"', content)
        chapter_str = chap_match.group(1) if chap_match else ""
        
        cleaned = re.sub(r"^---[\s\S]*?---\s*", "", content)
        cleaned = re.sub(r"\[\[(.*?)\]\]", r"\1", cleaned)
        cleaned = re.sub(r">.*?\n", "", cleaned)
        cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
        
        text_block = ""
        if chapter_str:
            text_block += f"\n{chapter_str}\n\n"
        text_block += cleaned.strip() + "\n\n"
        return item["name"], text_block
    except Exception as e:
        print(f"Ошибка загрузки {item['name']}: {e}", flush=True)
        return item["name"], ""


def download_uk_rf():
    """Многопоточная загрузка всех статей УК РФ."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    uk_txt_path = RAW_DIR / "uk_rf.txt"
    
    if uk_txt_path.exists() and uk_txt_path.stat().st_size > 500_000:
        print(f"[УК РФ] Файл {uk_txt_path} уже загружен ({uk_txt_path.stat().st_size / 1024:.1f} КБ).", flush=True)
        return

    print("[УК РФ] Запрос каталога статей УК РФ...", flush=True)
    path = urllib.parse.quote("03-Resources/УК-РФ/Статьи")
    req = urllib.request.Request(
        f"https://api.github.com/repos/jacklivebot-web/uk-rf-knowledge-graph/contents/{path}",
        headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    def get_art_num(name):
        m = re.search(r"ст\.(\d+(?:\.\d+)?)", name)
        if m:
            parts = m.group(1).split(".")
            return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        return (9999, 0)

    sorted_items = sorted(items, key=lambda x: get_art_num(x["name"]))
    print(f"[УК РФ] Найдено {len(sorted_items)} статей. Запуск параллельной загрузки (20 потоков)...", flush=True)
    
    base_raw_url = "https://raw.githubusercontent.com/jacklivebot-web/uk-rf-knowledge-graph/master/03-Resources/%D0%A3%D0%9A-%D0%A0%D0%A4/%D0%A1%D1%82%D0%B0%D1%82%D1%8C%D0%B8/"
    results = {}
    
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(fetch_single_article, item, base_raw_url): item for item in sorted_items}
        done_count = 0
        for f in as_completed(futures):
            name, text = f.result()
            results[name] = text
            done_count += 1
            if done_count % 100 == 0 or done_count == len(sorted_items):
                print(f"  Загружено {done_count}/{len(sorted_items)} статей...", flush=True)
                
    # Собираем все статьи в строгом порядке нумерации
    with open(uk_txt_path, "w", encoding="utf-8") as out_f:
        for item in sorted_items:
            art_text = results.get(item["name"], "")
            if art_text:
                out_f.write(art_text)
                
    print(f"[УК РФ] Готово! Сохранено в {uk_txt_path} ({uk_txt_path.stat().st_size / 1024:.1f} КБ).", flush=True)


def cleanup_samples():
    """Удаляет временные короткие файлы-образцы, если основные файлы скачаны."""
    for sample in [RAW_DIR / "gk_rf_sample.txt", RAW_DIR / "uk_rf_sample.txt"]:
        if sample.exists():
            sample.unlink()
            print(f"Удален временный файл-заглушка: {sample.name}", flush=True)


def main():
    download_gk_rf()
    download_uk_rf()
    cleanup_samples()


if __name__ == "__main__":
    main()
