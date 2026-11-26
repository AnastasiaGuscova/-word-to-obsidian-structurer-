import os
import json
import re
import time
import hashlib
import docx
import ollama
from threading import Timer, Lock
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


CACHE_FILE = "cache_v2.json"
STATE_FILE = "progress_v2.json"

OUTPUT_DIR = "ObsidianVault_v2"
KNOWLEDGE_FILE = os.path.join(OUTPUT_DIR, "knowledge.json")

MODEL = "qwen3.5:4b"

BATCH_SIZE = 8
NUM_PREDICT = 2048


def read_docx_paragraphs(file_path):
    """Читает непустые абзацы Word."""

    try:
        doc = docx.Document(file_path)

        return [
            paragraph.text.strip()
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        ]

    except Exception as e:
        print(f"Ошибка чтения Word: {e}")
        return None

def get_text_hash(text):
    """Создает SHA-256 хеш текста."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_cache():

    if os.path.exists(CACHE_FILE):

        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                raise ValueError("Кэш должен быть словарём.")

            return data

        except (json.JSONDecodeError, OSError, ValueError) as e:

            print(f"Ошибка чтения кэша: {e}")
            print("Будет создан новый кэш.")

    return {}

def save_cache(cache):

    temp_file = CACHE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:

        json.dump(
            cache,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temp_file, CACHE_FILE)

def load_state():

    if not os.path.exists(STATE_FILE):
        return None

    try:

        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

        if not isinstance(state, dict):
            raise ValueError("Состояние должно быть словарём.")

        required_fields = {
            "source_file",
            "processed_count",
            "paragraph_hashes"
        }

        if not required_fields.issubset(state):
            raise ValueError("В файле прогресса отсутствуют обязательные поля.")

        hashes = state["paragraph_hashes"]
        count = state["processed_count"]

        if not isinstance(hashes, list):
            raise ValueError("paragraph_hashes должен быть списком.")

        if not all(isinstance(item, str) for item in hashes):
            raise ValueError("Хеши абзацев должны быть строками.")

        if not isinstance(count, int) or count != len(hashes):
            raise ValueError("Количество обработанных абзацев не совпадает с хешами.")

        if not isinstance(state["source_file"], str):
            raise ValueError("Некорректный путь исходного файла.")

        return state

    except (json.JSONDecodeError, OSError, ValueError) as e:

        raise RuntimeError(
            f"Не удалось прочитать файл прогресса {STATE_FILE}: {e}"
        )

def save_state(paragraph_hashes, file_path):

    state = {
        "source_file": os.path.normcase(
            os.path.abspath(file_path)
        ),
        "processed_count": len(paragraph_hashes),
        "paragraph_hashes": paragraph_hashes
    }

    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:

        json.dump(
            state,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temp_file, STATE_FILE)


def get_new_paragraphs(paragraphs, file_path):

    current_hashes = [
        get_text_hash(paragraph)
        for paragraph in paragraphs
    ]

    state = load_state()

    # Первый запуск: файла состояния ещё нет
    if state is None:

        print("Первичная обработка документа.")

        return paragraphs, current_hashes, 0

    # Проверяем, что состояние относится к этому документу
    normalized_path = os.path.normcase(
        os.path.abspath(file_path)
    )

    if state.get("source_file") != normalized_path:

        print("Ошибка: файл состояния относится к другому документу.")
        print("Обработка остановлена.")

        return None, None, None

    old_hashes = state["paragraph_hashes"]
    processed_count = state["processed_count"]

    # Проверяем количество абзацев
    if len(current_hashes) < processed_count:

        print("Обнаружено удаление ранее обработанных абзацев.")
        print("Инкрементальная обработка остановлена.")

        return None, None, None

    # Дополнительная проверка целостности состояния
    if processed_count != len(old_hashes):

        print("Ошибка: повреждено состояние обработки.")

        return None, None, None

    # Проверяем, что ранее обработанная часть документа не изменилась
    if current_hashes[:processed_count] != old_hashes:

        print("\nИзменились ранее обработанные абзацы!")
        print("Инкрементальная обработка остановлена.")
        print("Необходимо выполнить полную переобработку.")

        return None, None, None

    # Выделяем только новые абзацы
    new_paragraphs = paragraphs[processed_count:]

    return new_paragraphs, current_hashes, processed_count

def validate_result(data):

    if not isinstance(data, dict):
        return False

    notes = data.get("notes")

    if not isinstance(notes, list) or not notes:
        return False
    for note in notes:

        if not isinstance(note, dict):
            return False

        title = note.get("title")
        summary = note.get("summary")
        sections = note.get("sections")
        related = note.get("related")

        if not isinstance(title, str) or not title.strip():
            return False

        if not isinstance(summary, str):
            return False

        if not isinstance(sections, list):
            return False

        if not isinstance(related, list):
            return False

        if not all(isinstance(item, str) for item in related):
            return False

        has_content = bool(summary.strip())

        for section in sections:

            if not isinstance(section, dict):
                return False

            heading = section.get("heading")
            content = section.get("content")

            if not isinstance(heading, str) or not heading.strip():
                return False

            if not isinstance(content, str) or not content.strip():
                return False

            has_content = True

        if not has_content:
            return False

    return True


def structure_with_llm(text, model_name):

    cache = load_cache()

    # Формируем уникальный ключ для новой структуры данных
    cache_key = (
        "notes_v2:"
        + model_name
        + ":"
        + get_text_hash(text)
    )

    # Проверяем кэш
    if cache_key in cache:

        cached_result = cache[cache_key]

        if validate_result(cached_result):

            print("Результат найден в кэше.")

            return cached_result, False

        else:

            print("В кэше обнаружен некорректный результат.")
            print("Повторно отправляем текст модели.")

            cache.pop(cache_key, None)

    # Формируем запрос к модели
    prompt = f"""
Ты — система преобразования документов в качественные
структурированные заметки для Obsidian.

Проанализируй только предоставленный текст.

Твоя задача — выделить самостоятельные смысловые темы
и представить каждую тему как основу полноценной заметки.

Для каждой темы верни:

1. title — короткое и точное название темы.
2. summary — краткое определение или основная мысль темы.
3. sections — список содержательных разделов.
4. related — названия других тем, которые действительно
   связаны с текущей темой и упоминаются в тексте.

Правила обработки:

- Сохраняй все важные факты, определения и примеры.
- Не добавляй информацию, которой нет в исходном тексте.
- Не придумывай связи между несвязанными темами.
- Не создавай заметки из одного случайного термина,
  если для него недостаточно информации.
- Объединяй информацию об одной теме внутри одной заметки.
- Не повторяй одинаковые факты.
- summary должно быть кратким и не повторять полностью sections.
- Каждый раздел должен иметь понятный заголовок.
- Если в тексте есть примеры, сохраняй их.
- Если информации для отдельного раздела нет,
  не создавай искусственный раздел.
- related должен содержать только действительно связанные
  темы, а не случайные упоминания.

Верни только корректный JSON следующей структуры:

{{
    "notes": [
        {{
            "title": "Название темы",
            "summary": "Краткое описание темы",
            "sections": [
                {{
                    "heading": "Название раздела",
                    "content": "Содержание раздела"
                }}
            ],
            "related": [
                "Название связанной темы"
            ]
        }}
    ]
}}

Текст для анализа:

{text}
"""

    print(
        f"[{time.strftime('%H:%M:%S')}] "
        f"Отправка в {model_name}..."
    )

    start_time = time.time()

    # Отправляем запрос модели
    try:

        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            format="json",
            think=False,
            options={
                "temperature": 0.1,
                "num_predict": NUM_PREDICT
            }
        )

    except Exception as e:

        print(f"Ошибка при обращении к Ollama: {e}")

        # Ошибка соединения или работы модели.
        # Деление текста на части обычно не поможет.
        return None, False

    # Получаем ответ модели
    message = response["message"]
    content = message["content"]

    elapsed = time.time() - start_time

    done_reason = response.get("done_reason")
    eval_count = response.get("eval_count")

    thinking = message.get("thinking", "")

    print("\n========== СТАТИСТИКА ==========")
    print("Причина завершения:", done_reason)
    print("Сгенерировано токенов:", eval_count)
    print("Время:", round(elapsed, 2), "сек.")
    print("Длина thinking:", len(thinking or ""))
    print("================================\n")

    # Проверяем, не обрезан ли ответ
    if done_reason == "length":

        print("Ответ обрезан из-за ограничения длины.")

        return None, True

    if not content or not content.strip():

        print("Модель вернула пустой ответ.")

        return None, True

    # Преобразуем JSON в Python-словарь
    try:

        result = json.loads(content)

    except json.JSONDecodeError as e:

        print("Ошибка JSON:", e)

        return None, True

    # Проверяем структуру результата
    if not validate_result(result):

        print("Модель вернула некорректную структуру JSON.")

        return None, True

    # Сохраняем результат в кэш
    cache[cache_key] = result

    try:

        save_cache(cache)

    except Exception as e:

        print("Не удалось сохранить кэш:", e)
        print("Результат обработки будет использован без кэширования.")

    return result, False


def process_batch(paragraphs, current_hashes, start_index, file_path, model_name):
    """
    Обрабатывает группу абзацев.

    При неудаче делит группу пополам.
    Прогресс сохраняется после каждой успешной части.
    """

    end_index = start_index + len(paragraphs)

    print(
        f"\nОбработка абзацев "
        f"{start_index + 1}–{end_index}"
    )

    text = "\n\n".join(paragraphs)

    result, retryable = structure_with_llm(
        text,
        model_name
    )

    # Успешная обработка
    if result is not None:

        try:
            # Сначала сохраняем знания и Markdown
            create_obsidian_notes(result)

            # Затем подтверждаем прогресс
            save_state(
                current_hashes[:end_index],
                file_path
            )

        except Exception as error:

            print("\nОшибка при сохранении результата:")
            print(error)
            print("Прогресс этой группы не подтверждён.")

            return False

        print(
            f"Группа {start_index + 1}–{end_index} сохранена."
        )

        return True

    # Если группа не удалась, пробуем разделить
    if retryable and len(paragraphs) > 1:

        middle = len(paragraphs) // 2

        first_half = paragraphs[:middle]
        second_half = paragraphs[middle:]

        print(
            f"\nДелим группу {start_index + 1}–{end_index} "
            "на две меньшие группы."
        )

        # Сначала обрабатываем первую половину
        first_success = process_batch(
            first_half,
            current_hashes,
            start_index,
            file_path,
            model_name
        )

        if not first_success:
            return False

        # Затем вторую
        second_success = process_batch(
            second_half,
            current_hashes,
            start_index + middle,
            file_path,
            model_name
        )

        return second_success

    print(
        f"Не удалось обработать абзацы "
        f"{start_index + 1}–{end_index}."
    )

    return False

def process_document(file_path, model_name):

    paragraphs = read_docx_paragraphs(file_path)

    if paragraphs is None:
        return

    if not paragraphs:

        print("Документ пустой.")
        return

    try:
        new_paragraphs, current_hashes, start_index = (
            get_new_paragraphs(paragraphs, file_path)
        )

    except RuntimeError as error:
        print(f"\nОшибка чтения прогресса: {error}")
        print("Обработка остановлена.")
        return

    if new_paragraphs is None:
        return

    if not new_paragraphs:

        print("Новых абзацев нет.")
        return

    print(f"\nНайдено новых абзацев: {len(new_paragraphs)}")
    print(f"Всего абзацев: {len(paragraphs)}")

    total_start = time.time()

    # Обрабатываем группы последовательно
    for i in range(0, len(new_paragraphs), BATCH_SIZE):

        batch = new_paragraphs[i:i + BATCH_SIZE]

        absolute_index = start_index + i

        success = process_batch(
            batch,
            current_hashes,
            absolute_index,
            file_path,
            model_name
        )

        if not success:

            print("\nОбработка остановлена.")
            print("Успешно обработанные группы сохранены.")
            print("При следующем запуске можно продолжить.")

            return

    total_time = time.time() - total_start

    print("\n================================")
    print("Документ полностью обработан!")
    print("Всего абзацев:", len(paragraphs))
    print("Время обработки:", round(total_time, 2), "сек.")
    print("Заметки находятся в:", OUTPUT_DIR)
    print("================================\n")


def create_obsidian_notes(data):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    knowledge = load_knowledge()

    changed_titles = set()

    for note in data["notes"]:

        title = note["title"].strip()

        note_key = normalize_text(title)

        if not note_key:
            continue

        # Создаём тему, если её ещё нет.
        if note_key not in knowledge:

            knowledge[note_key] = {
                "title": title,
                "summary": "",
                "sections": [],
                "related": []
            }

        existing = knowledge[note_key]

        # Сохраняем краткое описание.
        summary = note["summary"].strip()

        if summary:

            if not existing["summary"]:

                existing["summary"] = summary

            elif normalize_text(summary) != normalize_text(
                existing["summary"]
            ):

                # Не теряем альтернативную информацию.
                add_section(
                    existing,
                    "Дополнение к описанию",
                    summary
                )

        # Добавляем новые разделы.
        for section in note["sections"]:

            heading = section["heading"].strip()
            content = section["content"].strip()

            if not heading or not content:
                continue

            add_section(
                existing,
                heading,
                content
            )

        # Добавляем связанные темы.
        for related in note["related"]:

            related = related.strip()

            if not related:
                continue

            related_keys = {
                normalize_text(item)
                for item in existing["related"]
            }

            if normalize_text(related) not in related_keys:

                existing["related"].append(related)

        changed_titles.add(note_key)

    # Сначала сохраняем базу знаний.
    save_knowledge(knowledge)

    # Затем обновляем Markdown-файлы.
    for note_key in changed_titles:

        note = knowledge[note_key]

        title = note["title"]

        safe_title = re.sub(
            r'[\\/*?:"<>|]',
            "",
            title
        ).strip().rstrip(".")

        if not safe_title:
            continue

        file_path = os.path.join(
            OUTPUT_DIR,
            safe_title + ".md"
        )

        content = f"# {title}\n\n"

        if note["summary"]:

            content += (
                "## Краткое описание\n\n"
                f"{note['summary']}\n\n"
            )

        for section in note["sections"]:

            content += (
                f"## {section['heading']}\n\n"
                f"{section['content']}\n\n"
            )

        if note["related"]:

            content += "## Связанные темы\n\n"

            for related in note["related"]:

                content += f"- [[{related}]]\n"

        temp_file = file_path + ".tmp"

        with open(temp_file, "w", encoding="utf-8") as f:
            f.write(content)

        os.replace(temp_file, file_path)

        print(f"  -> Обновлена заметка: {safe_title}.md")

def add_section(note, heading, content):

    heading_key = normalize_text(heading)
    content_key = normalize_text(content)

    # Ищем уже существующий раздел с таким заголовком.
    for section in note["sections"]:

        if normalize_text(section["heading"]) == heading_key:

            existing_parts = {
                normalize_text(part)
                for part in section["content"].split("\n\n")
            }

            # Не добавляем одинаковый фрагмент повторно.
            if content_key not in existing_parts:

                section["content"] += "\n\n" + content

            return

    # Если раздела ещё нет — создаём его.
    note["sections"].append({
        "heading": heading,
        "content": content
    })


def load_knowledge():

    if not os.path.exists(KNOWLEDGE_FILE):
        return {}

    try:

        with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError("Некорректный формат knowledge.json")

        return data

    except (json.JSONDecodeError, ValueError) as e:

        raise RuntimeError(
            f"Не удалось прочитать базу знаний: {e}"
        )

def save_knowledge(data):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    temp_file = KNOWLEDGE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )

    os.replace(temp_file, KNOWLEDGE_FILE)


def normalize_text(text):

    return " ".join(text.casefold().split())


class WordFileHandler(FileSystemEventHandler):

    def __init__(self, model_name, file_to_watch):

        self.model_name = model_name

        self.file_to_watch = os.path.normcase(
            os.path.abspath(file_to_watch)
        )

        self.timer = None
        self.timer_lock = Lock()
        self.processing_lock = Lock()

    def schedule_processing(self, changed_path):

        changed_file = os.path.normcase(
            os.path.abspath(changed_path)
        )

        if changed_file != self.file_to_watch:
            return

        with self.timer_lock:

            # Отменяем предыдущий отложенный запуск
            if self.timer is not None:
                self.timer.cancel()

            # Запускаем обработку через 2 секунды
            # после последнего события изменения файла
            self.timer = Timer(
                2.0,
                self.process_changed_file
            )

            self.timer.daemon = True
            self.timer.start()

    def process_changed_file(self):

        # Не допускаем одновременную обработку
        with self.processing_lock:

            print(
                f"\n[{time.strftime('%H:%M:%S')}] "
                "Обнаружено изменение Word-файла!"
            )

            try:
                process_document(
                    self.file_to_watch,
                    self.model_name
                )

            except Exception as error:
                print("\nОшибка автоматической обработки:")
                print(error)

    def on_modified(self, event):

        if event.is_directory:
            return

        self.schedule_processing(event.src_path)

    def on_created(self, event):

        if event.is_directory:
            return

        self.schedule_processing(event.src_path)

    def on_moved(self, event):

        if event.is_directory:
            return

        self.schedule_processing(event.dest_path)

if __name__ == "__main__":

    WORD_FILE = (
        r"C:\Users\asyag\Desktop\my_projects()\путьк офферу.docx"
    )

    if not os.path.exists(WORD_FILE):

        print(f"Файл не найден: {WORD_FILE}")

    else:

        print("Следим за файлом:", WORD_FILE)
        print("Нажмите Ctrl+C для остановки.")

        # Первичная обработка
        process_document(
            WORD_FILE,
            MODEL
        )

        # Запуск наблюдателя
        event_handler = WordFileHandler(
            MODEL,
            WORD_FILE
        )

        observer = Observer()

        observer.schedule(
            event_handler,
            path=os.path.dirname(os.path.abspath(WORD_FILE)),
            recursive=False
        )

        observer.start()

        try:

            while True:
                time.sleep(1)

        except KeyboardInterrupt:

            observer.stop()

            print("\nНаблюдатель остановлен.")

        observer.join()
