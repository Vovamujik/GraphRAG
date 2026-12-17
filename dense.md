# Векторный поиск без сети

Веса и токенизатор [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) лежат в `index/bge/`. Энкодер работает на CPU в ONNX Runtime. Он получает только тексты статей с метаданными и вопросы. Никакого дообучения на MultiHopRAG нет.

После клонирования выполните `python src/fetch_assets.py` из корня проекта, чтобы получить готовые веса и векторы. При самостоятельной сборке из исходных JSON этот шаг можно пропустить.

## Пересборка

Выполните из корня GraphRAG в активированном окружении Python 3.11. При уже установленных зависимостях достаточно второй команды.

```bash
python -m pip install numpy==2.4.6 tokenizers==0.23.3 onnxruntime==1.32.0
python src/dense.py
```

Скрипт проверяет SHA256 весов и токенизатора. Отсутствующие файлы докачивает с зафиксированной ревизии Hugging Face. Повторный запуск перезапишет четыре файла `index/dense_*`. Корпус и вопросы должны лежать в `data/`. После смены порядка строк пересоберите индекс.

## Как устроен поиск

1. Статью делим на окна по 160 WordPiece с перекрытием 32 токена. В начало каждого окна добавляем источник, дату публикации в UTC и заголовок.
2. Перед вопросом добавляем поисковую инструкцию из карточки BGE. Для ввода длиннее 512 токенов сохраняем первые 510 вместе с инструкцией и добавляем два служебных токена.
3. Берём выход последнего слоя для токена `[CLS]` и нормируем по L2. Вектор содержит 384 числа float32.
4. Косинусную близость к статье считаем по самому близкому фрагменту. Одна статья занимает одно место в выдаче.

В `dense_docs.npy` хранятся 11 181 вектор фрагментов, в `dense_ids.npy` — соответствующие номера статей с нуля в порядке `corpus.json`. Кэш `dense_queries.npy` ускоряет пакетную оценку 2 556 исходных вопросов. Для произвольного текста кэш вопросов не требуется.

### Пример живого запроса

```bash
PYTHONPATH=src python - <<'PY'
import json
import numpy as np
from dense import Encoder, INDEX, ROOT

model = Encoder()
v = model.encode(["What did TechCrunch report about the FTX trial?"])[0]
articles = json.loads((ROOT / "data/corpus.json").read_text(encoding="utf-8"))
scores = np.full(len(articles), -np.inf, dtype=np.float32)
np.maximum.at(scores, np.load(INDEX / "dense_ids.npy"), np.load(INDEX / "dense_docs.npy") @ v)
for i in np.argsort(-scores, kind="stable")[:5]:
    print(f"{scores[i]:.4f}", articles[i]["title"])
PY
```

### Учёт токенов

В `dense_meta.json` записаны размеры входа энкодера без заполнения батчей, с учётом перекрытий, префиксов, инструкций и служебных токенов. Индексация потребовала 2 085 727 WordPiece. Все запросы вместе потребовали 178 027, в среднем 69,65 на запрос. Эти затраты учитываются отдельно от токенов генеративной модели. Поиск не вызывает LLM.

## Индекс предложений графа

Второй вариант использует тот же BGE и общий кэш вопросов. Здесь одна строка в `index/dense_sentences.npy` — это вектор одной записи `passage` в `index/graph.sqlite`. Номер строки равен `passage.id`. Энкодер видит только текст предложения. Издатель, дата и заголовок доступны поиску отдельно через граф. При длине более 254 WordPiece текст обрезается, чтобы оставить место для `[CLS]` и `[SEP]`. Векторы хранятся в формате float32 после нормировки по L2.

Для полной повторной сборки выберите одну из команд ниже. Каждая перезапишет `index/dense_sentences.npy` и `index/sent_meta.json`.

**Офлайн на CPU** с уже включёнными весами ONNX FP32

```bash
python src/dense_sentences.py --device cpu
```

**На NVIDIA с CUDA** в отдельном окружении с PyTorch и Transformers

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 numpy
python src/dense_sentences.py --device cuda --batch 256
```

При первом GPU-запуске скрипт автоматически загрузит `config.json`, `model.safetensors` и `tokenizer.json` в `index/bge_pt/` с той же ревизии BGE и сверит хеши SHA256. Копии этих весов в комплекте нет. Чтобы использовать другой каталог или заранее скачанные файлы, передайте `--weights ПУТЬ`. Аргумент `--index ПУТЬ` задаёт каталог с графом и результирующими файлами. Если памяти видеокарты недостаточно, уменьшите `--batch`.

### Контроль сборки

На RTX 3080 Ti в режиме FP16 с батчем 256 кодирование 59 086 предложений заняло 4,79 с, или примерно 12 343 предложения в секунду. Таймер охватывает подготовку батчей, перенос данных, модель и копирование векторов на CPU. Загрузка модели, чтение SQLite, токенизация и запись файла в замер не входят. Всего на вход энкодера поступило 1 530 956 WordPiece без padding. Из-за ограничения длины были обрезаны три предложения.

Для проверки сверили GPU и CPU на 256 случайных строках (`random.Random(15).sample` по порядку `passage.id`) и на самой длинной строке по числу символов. Минимальная косинусная близость между парными векторами превысила 0,999999. Из-за разной точности повторная сборка на CPU может поменять порядок практически равных кандидатов.

## Лицензия модели

[Карточка BGE](https://huggingface.co/BAAI/bge-small-en-v1.5#license) ссылается на [лицензию FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE).

```
MIT License

Copyright (c) 2022 staoxiao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
