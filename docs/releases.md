# Release history / История версий

## English

[Model Improvement Lab](https://github.com/biscet/ImprovementLab) versions
the source code separately from models and datasets.

| Version | Source |
| --- | --- |
| [3.2.0](https://github.com/biscet/ImprovementLab/releases/tag/v3.2.0) | Tag `v3.2.0` · [Changelog](../CHANGELOG.md) |
| [3.1.0](https://github.com/biscet/ImprovementLab/releases/tag/v3.1.0) | Tag `v3.1.0` · [Changelog](../CHANGELOG.md) |
| [3.0.0](https://github.com/biscet/ImprovementLab/tree/v3.0.0) | Tag `v3.0.0` |
| 2.0.1, 2.0.0, 1.0.0 | Historical branches `v2.0.1`, `v2.0.0`, `v1.0.0` |

For each release, update `VERSION`, `NOTICE`, both guides and the changelog.
Review the staged paths. Rebuild `PUBLIC_FILES.json` from the exact published
files, omitting the manifest itself. Run these checks from a clean source tree.

```bash
python3 coach.py --version
python3 -m unittest discover -s tests -v
python3 coach.py privacy-check
```

Publish the reviewed commit on `main` and an annotated tag pointing to it.
Keep prior tags and branches intact. Build the release archive from that tag
and publish the SHA-256 checksums alongside it. Keep credentials, local settings,
weights, datasets, indexes and training runs outside the release.

## Русский

Версии [Model Improvement Lab](https://github.com/biscet/ImprovementLab)
относятся к исходному коду. У моделей и наборов данных свои версии.
В таблице выше указаны теги выпусков 3.2.0, 3.1.0 и 3.0.0 и ветки ранних версий.

Перед выпуском обновите `VERSION`, `NOTICE`, оба руководства и список изменений.
Проверьте подготовленные к публикации файлы. Пересоберите `PUBLIC_FILES.json`
по их содержимому, исключив сам манифест. В чистой копии выполните команды
проверки версии, тестов и приватности из примера выше.

Опубликуйте проверенный коммит в `main` и создайте для него аннотированный тег.
Сохраните прежние ветки и теги. Соберите архив из тега и приложите к выпуску
контрольные суммы SHA-256. Ключи, локальные настройки, веса, наборы данных,
индексы и результаты обучения храните отдельно.
