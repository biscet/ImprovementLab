![Model Improvement Lab](assets/model-improvement-lab.svg)

[English version](README.md)

Model Improvement Lab — набор консольных инструментов для дообучения моделей аудио,
речи и зрения, подготовки драфтов языковых моделей и сравнения с базовой моделью.
Для поиска музыки можно дообучить CLAP, адаптировать текстовый энкодер MuQ
или проиндексировать треки и их фрагменты с помощью Routes v2. Из весов
Oboro Aria 1.1 Full можно локально собрать и проверить Lite.

## Что нового в [v3.2.0](https://github.com/biscet/ImprovementLab/releases/tag/v3.2.0)

| Задача | Что изменилось |
| --- | --- |
| [Oboro Aria 1.1 Lite](docs/aria.ru.md) | Соберите Lite из локальных весов Full на CPU. Повторный запуск с тем же входом даёт идентичный файл весов. |
| [Проверка весов](docs/aria.ru.md) | Сравните конфигурацию, метаданные и все 468 сохранённых тензоров с Full. Если известна контрольная сумма исходного файла, укажите её при запуске. |

## Быстрая проверка без сети

Выполните команды из корня проекта. Достаточно Python 3.10 или новее.
GPU, дополнительные пакеты и ключ API для демо не нужны.

```bash
python3 coach.py demo --run-dir ../model-improvement-lab-demo
python3 coach.py status --run-dir ../model-improvement-lab-demo
```

Демо имитирует запуск на синтетических данных без обучения и сетевых запросов.
Для каждого запуска выбирайте новую папку.

## Руководства

| Задача | Команда после `python3 coach.py` |
| --- | --- |
| [Собрать Oboro Aria 1.1 Lite из Full и проверить веса](docs/aria.ru.md) | `music aria` |
| [Дообучить CLAP на SBS, объединить профили и проверить поиск](docs/clap-sbs.ru.md) · [Конфигурация](configs/clap-sbs.example.json) | `music clap` |
| [Обучить текстовый адаптер MuQ для поиска музыки по описанию](docs/muq-sbs.ru.md) | `music muq` |
| [Дообучить Routes v2 и проиндексировать фонотеку](docs/compact.ru.md) · [Конфигурация](configs/compact.example.json) | `music compact` |
| [Подобрать веса сходства или объединить выдачу CLAP и MERT](docs/music-retrieval.ru.md) | `music train` |
| [Дообучить модели зрения, речи и аудио (EN)](docs/multimodal.md) | `multimodal` |
| [Обучить драфт DFlash2 с равномерными весами или D-PACE](docs/guide.ru.md) | `run` |
| [Собрать признаки и обучить драфт EAGLE-3](docs/eagle3.ru.md) | `eagle3` |
| [Проверить совпадение токенов, долю принятых токенов и скорость](docs/llm-experiments.ru.md) | `benchmark`, `benchmark-export` |
| [Обучить выходной слой GLM и проверить GGUF после слияния](docs/llm-experiments.ru.md#glm) | `train-output-head`, `verify-gguf-merge` |

## Локальные данные

Храните настройки компьютера в `*.local.json`. Оставляйте ключи, датасеты, веса
и логи запусков вне Git. [Пример DFlash2](docs/guide.ru.md#9-deepseek) отправляет
сводки валидации и параметры управления в API DeepSeek.

```bash
python3 -m unittest discover -s tests -v
python3 coach.py privacy-check
```

[Архитектура](docs/architecture.ru.md) · [История изменений](CHANGELOG.md) · [Выпуски](docs/releases.md)

[Apache-2.0](LICENSE) для утилит Lab · [MIT](licenses/DFlash-MIT.txt) для DFlash · [Уведомления](NOTICE)
