# TWM H-U1 F11 — Cross-Mask Attention

[English](README.md) · [Карточка модели](docs/MODEL_CARD_RU.md) · [Релиз](https://github.com/skatzrskx55q/twm-hu1-f11/releases/tag/v0.1.0-research)

> Исследовательский предварительный релиз · 0.1.0-research · **Отрицательный диагностический эксперимент**

## Обзор

Два остаточных оценщика 16 масок: cross-mask attention и независимый скоринг; замороженная база F9/F10.

В релизе исследуются переходы под действием команд в структурированных синтетических мирах. Модель предсказывает изменение состояния по наблюдениям, заданным исходным протоколом. Пакет предназначен для контролируемых абляций и повторения экспериментов с переходами или траекториями.

## Архитектура

```mermaid
flowchart TD
    A["Контекст мира и 16 масок"]
    B["Замороженные оценки предшественника"]
    C["Поправка с cross-mask attention или независимая"]
    D["Выбор маски и прогон"]
    A --> B --> C --> D
```

Исходный код и схема работы описаны в [ARCHITECTURE.md](ARCHITECTURE.md).

## Исторические результаты

Показатели взяты из исторического синтетического эксперимента. [Описание результатов](BENCHMARKS.md) содержит ссылки на исходные материалы.

| Эксперимент | Результат | Контроль |
|---|---:|---|
| EXAM в известном режиме | 354/640 independent · 337/640 cross-mask | 339/640 F9 |
| Точный H90 | 0/32 each | 0/32 F9 |

## Быстрый старт

Linux x86-64 CPU, Python 3.13 и от 1 GiB рабочего места на диске плюс место для зависимостей. [Установка и запуск из ZIP](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-hu1-f11.git
cd twm-hu1-f11
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-hu1-f11-demo demo
```

Выполняет исходный скрипт проверки. Его строгое условие воспроизведения может падать на CPU, как видно из архивных и новых проверок.

## Обучение и воспроизведение

Независимая ветка и ветка с cross-mask attention обучаются по исходному зафиксированному протоколу и правилам открытия EXAM.

```bash
python run.py --keep ../twm-hu1-f11-training native -- hu1_f11.py train --seed 821
```

[Исходное руководство](research/TWM_HU1_F11/README_START_HERE_RU.md) · [Инструкция по воспроизведению](docs/REPRODUCTION_RU.md)

## Данные и структура репозитория

Включены четыре файла весов F11 и исходный архив F10.

Исторические данные, код, веса и метрики лежат в `research/`. Перед запуском обёртка создаёт отдельную копию исходного дерева. В `research_manifest.json` записаны исходные SHA-256. В `validation/` хранятся архивные и новые проверки.

## Проверки и ограничения

`check` **PASS** · `demo` **PASS**. Текущий CPU-повтор прошёл. Прежний архивный прогон вышел за исходный допуск 1e-6. Сохранены оба результата. [Журналы и окружение](validation/linux-cpu.md).

В предыдущем CPU-аудите исходный допуск 1e-6 не пройден (максимум 1,91e-6); продвижения нет.

## TWM Research Series

[twm-orion-f18](https://github.com/skatzrskx55q/twm-orion-f18) · [twm-orion-nc3](https://github.com/skatzrskx55q/twm-orion-nc3) · [Каталог серии](SERIES.md)

## Лицензия и цитирование

Материалы TWM выпущены под [MIT](LICENSE). Исходное авторство указано в [лицензионных уведомлениях](LICENSE_NOTICE.md). Для цитирования релиза используйте [CITATION.cff](CITATION.cff) и указывайте исходный эксперимент и seed.
