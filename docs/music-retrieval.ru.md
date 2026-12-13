# Обучение музыкального поиска

[English version](music-retrieval.en.md) · [Описание проекта](../README.ru.md)

Команда `music train` подбирает веса сходства по готовым эмбеддингам.
Для дообучения самого аудиоэнкодера откройте [руководство по CLAP](clap-sbs.ru.md).

## Пример на CPU

Выполняйте команды из корня проекта в отдельном окружении Python.

Для запуска на CPU нужны Python 3.10+ и NumPy. Пример создаёт синтетические
векторы с известным правилом сходства, обучает веса на 24 тройках и выбирает
вариант на восьми валидационных тройках. Укажите новую папку для примера
и новое имя файла для весов.

```bash
python3 -m pip install -r requirements-music.txt
python3 examples/music_fixture.py ../music-example
python3 coach.py music train --dataset ../music-example --profile custom \
  --axis melody --output ../melody.json
```

Для проверки на восьми оставшихся тройках установите
[OboroLabs](https://github.com/OboroAI/OboroLabs) с зависимостью `music` в среду Python 3.11+.

```bash
oborolabs music-test ../music-example --profile custom --axis melody --weights ../melody.json
```

## Профили SBS

Для работы со сборкой Oboro SBS-Music-Training укажите в `SBS` локальный
каталог с `items.jsonl`, `triplets.jsonl`, `profiles/` и `encoder_bank/`.
Манифесты и векторы подключаются отдельно. Пример не указывает автора весов.
Добавьте `--publisher`, только если хотите сохранить публичную подпись в итоговом JSON.

```bash
python3 coach.py music train --dataset "$SBS" --profile mert --axis genre \
  --output ../mert-genre.json
oborolabs music-test "$SBS" --profile mert --axis genre --weights ../mert-genre.json
```

| Профиль SBS | Что обучается |
| --- | --- |
| `mert`, `mert-mixed`, `clap`, `music-clap` | Для одного признака подбираются неотрицательные веса квадратов разностей между координатами замороженных эмбеддингов. Целевые сравнения берутся из троек основного корпуса. |
| `muq` | По банку MuQ и полевым записям Meertens обучается сходство мелодий. Укажите `--axis melody` и тот же корневой каталог сборки. |
| `hybrid` | По местам кандидатов в выдаче CLAP и MERT подбираются веса объединения рейтингов для выбранного признака. |

Кандидаты обучаются на train, на validation выбираются веса. В OboroLabs можно
сравнить результат с базовой метрикой на test. В JSON сохраняются хеши входов,
результат выбора и авторство датасета. Для метрик по одному банку также
указываются имя и ревизия энкодера. [Протокол обучения](https://github.com/biscet/LM-Docs/blob/main/docs/music/retrieval-training.ru.md)

## Свои эмбеддинги

Для своих эмбеддингов используйте профиль `custom` и структуру каталога из примера.
В `encoder_bank/custom.npz` нужны уникальные строковые `ids` и матрица конечных
чисел `vectors`. Для записи в `items.jsonl` укажите `id` и `split`. В строке
`triplets.jsonl` укажите `anchor`, `positive`, `negative`, `axis` и `split`.
Три разных ID должны принадлежать одной части корпуса из списка
`train`, `validation` и `test`. Для `overall` у каждого суждения слушателя
должен быть постоянный `comparison_id`. В `profiles/custom.json` укажите
`profile`, `id`, `revision`, `dimension` и при необходимости `dataset_credit`.
[Пример с готовой структурой](../examples/music_fixture.py)
