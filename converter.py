import docx
import ollama
import json
import os
import re


# 1. Чтение Word
def read_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])


# 2. Запрос к Ollama для структурирования
def structure_with_llm(text):
    prompt = f"""
    Ты — ассистент, который превращает хаотичные заметки в структурированную базу знаний для Obsidian.
    Разбей следующий текст на отдельные темы (заметки). Для каждой темы укажи:
    - Заголовок (короткий и понятный).
    - Содержимое (только факты по этой теме).
    - Связи: список заголовков других тем, с которыми эта связана.

    Верни ответ СТРОГО в формате JSON:
    {{
      "notes": [
        {{"title": "Название", "content": "Текст...", "related": ["Другая тема"]}}
      ]
    }}

    Вот текст:
    {text}
    """

    response = ollama.chat(model='qwen3:4b', messages=[{'role': 'user', 'content': prompt}])
    # Пытаемся извлечь JSON из ответа (модели иногда добавляют текст вокруг)
    content = response['message']['content']
    json_match = re.search(r'\{.*\}', content, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return None


# 3. Генерация файлов для Obsidian
def create_obsidian_notes(data, output_dir="ObsidianVault"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for note in data["notes"]:
        # Очищаем имя файла от недопустимых символов
        safe_title = re.sub(r'[\\/*?:"<>|]', "", note["title"])
        file_path = os.path.join(output_dir, f"{safe_title}.md")

        # Формируем связи
        links = "\n".join([f"- [[{related}]]" for related in note["related"]])

        content = f"# {note['title']}\n\n{note['content']}\n\n## Связанные темы\n{links}"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Создана заметка: {safe_title}.md")


# Запуск
if __name__ == "__main__":
    # Укажите путь к вашему файлу
    text = read_docx("my_notes.docx")
    structured_data = structure_with_llm(text)
    if structured_data:
        create_obsidian_notes(structured_data)