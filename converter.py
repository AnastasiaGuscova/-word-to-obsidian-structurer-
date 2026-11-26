import os
import json
import re
import time
import docx
import ollama
import hashlib
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

def read_docx(file_path):
    try:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    except Exception as e:
        print(f"Ошибка при чтении Word: {e}")
        return None
def structure_with_llm(text, model_name):
    cache = load_cache()
    text_hash = get_text_hash(text)

    # Проверяем кэш
    if text_hash in cache:
        print(f"[{time.strftime('%H:%M:%S')}] Кэш найден, пропускаем модель.")
        return cache[text_hash]

    prompt = f"""
    Разбей следующий текст на отдельные темы (заметки). Для каждой темы укажи:
    - Заголовок (короткий и понятный).
    - Содержимое (только факты по этой теме).
    - Связи: список заголовков других тем, с которыми эта связана.

    Вот текст:
    {text}
    """

    print(f"[{time.strftime('%H:%M:%S')}] Отправка в модель {model_name}...")
    try:
        response = ollama.chat(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt}],
            format='json',
            options={
                'temperature': 0.1,
                'num_predict': 1024,
            }
        )
        content = response['message']['content']
        result = json.loads(content)

        # Сохраняем в кэш
        cache[text_hash] = result
        save_cache(cache)

        return result
    except Exception as e:
        print(f"Ошибка при обращении к Ollama: {e}")
        return None
def create_obsidian_notes(data, output_dir="ObsidianVault"):
    """Создает или дополняет Markdown-файлы для Obsidian."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for note in data["notes"]:
        safe_title = re.sub(r'[\\/*?:"<>|]', "", note["title"])
        file_path = os.path.join(output_dir, f"{safe_title}.md")

        # Формируем новые связи
        links = "\n".join([f"- [[{related}]]" for related in note["related"]])
        new_content = f"\n\n{note['content']}\n\n## Связанные темы\n{links}"

        # Проверяем, существует ли файл
        if os.path.exists(file_path):
            # Если файл есть, открываем его в режиме добавления ('a')
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(f"\n\n---\n*Обновление от {time.strftime('%Y-%m-%d %H:%M:%S')}*\n")
                f.write(new_content)
            print(f"  -> Дополнена заметка: {safe_title}.md")
        else:
            # Если файла нет, создаем новый (режим 'w')
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"# {note['title']}\n{new_content}")
            print(f"  -> Создана новая заметка: {safe_title}.md")

class WordFileHandler(FileSystemEventHandler):
    def __init__(self, model_name, file_to_watch):
        self.model_name = model_name
        self.file_to_watch = os.path.abspath(file_to_watch)
        self.last_modified = 0

    def on_modified(self, event):
        # Проверяем, что изменился именно наш файл и это не папка
        if event.src_path == self.file_to_watch and not event.is_directory:
            # Защита от двойного срабатывания (Word иногда сохраняет файл дважды)
            current_time = time.time()
            if current_time - self.last_modified < 2:
                return
            self.last_modified = current_time

            print(f"\n[{time.strftime('%H:%M:%S')}] Обнаружено изменение в {self.file_to_watch}!")
            print("Запуск обработки...")

            text = read_docx(self.file_to_watch)
            if text:
                structured_data = structure_with_llm(text, self.model_name)
                if structured_data:
                    create_obsidian_notes(structured_data)
                    print("Готово! Проверьте Obsidian.\n")
                else:
                    print("Не удалось структурировать данные.\n")

CACHE_FILE = "cache.json"
def load_cache():
    """Загружает кэш, если файл не существует — возвращает пустой словарь."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
def save_cache(cache):
    """Сохраняет кэш на диск."""
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
def get_text_hash(text):
    """Вычисляет MD5-отпечаток текста для использования в качестве ключа кэша."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()



if __name__ == "__main__":
    WORD_FILE = r"C:\Users\asyag\Desktop\my_projects()\путьк офферу.docx"
    MODEL = "qwen3.5:4b"

    if not os.path.exists(WORD_FILE):
        print(f"Файл {WORD_FILE} не найден! Создайте его и запустите скрипт снова.")
    else:
        print(f"Следим за файлом: {os.path.abspath(WORD_FILE)}")
        print("Нажмите Ctrl+C, чтобы остановить.")
        print("Первичная обработка файла...")
        text = read_docx(WORD_FILE)
        if text:
            data = structure_with_llm(text, MODEL)
            if data:
                create_obsidian_notes(data)

        event_handler = WordFileHandler(MODEL, WORD_FILE)
        observer = Observer()
        observer.schedule(event_handler, path=os.path.dirname(os.path.abspath(WORD_FILE)), recursive=False)
        observer.start()

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()
            print("\nНаблюдатель остановлен.")
        observer.join()