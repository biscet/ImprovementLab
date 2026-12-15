![Model Improvement Lab](assets/model-improvement-lab.svg)

[English version](README.md)

Model Improvement Lab — набор консольных инструментов для дообучения моделей аудио,
речи и зрения, подготовки драфтов языковых моделей и сравнения с базовой моделью.
Для поиска музыки можно дообучить CLAP, адаптировать текстовый энкодер MuQ
или проиндексировать треки и их фрагменты с помощью Routes v2.

## Что нового в [v3.1.0](https://github.com/biscet/ImprovementLab/releases/tag/v3.1.0)

| Задача | Что изменилось |
| --- | --- |
| [Поиск по описанию с MuQ](docs/muq-sbs.ru.md) | Обучайте, калибруйте и комбинируйте текстовые адаптеры без пересчёта аудиовекторов. Выбранный адаптер можно проверить в [OboroLabs](https://github.com/OboroAI/OboroLabs) и встроить в модель. |
| [Compact и Routes v2](docs/compact.ru.md) | Дообучайте семантическую ветвь на локальных данных SBS. Ищите треки и фрагменты по описанию, аудио или обоим запросам сразу. Для каждого типа запроса используется свой вектор. |
| [CLAP на SBS](docs/clap-sbs.ru.md) | Возобновляйте обучение LoRA, выбирайте чекпойнты по валидации и объединяйте профили сходства в одной модели. |
| [Сходство музыки](docs/music-retrieval.ru.md) | Подбирайте веса для отдельного музыкального признака или объединяйте выдачу CLAP и MERT. |
| [Оценка моделей](docs/llm-experiments.ru.md) | Сравнивайте совпадение токенов, долю принятых токенов драфта и скорость на одинаковых задачах. Результаты можно анализировать без сети. |
| [Проверка исходников](CHANGELOG.md) | Перед публикацией проверяйте дерево проекта на локальные настройки, аудио, эмбеддинги и файлы обучения. |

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
