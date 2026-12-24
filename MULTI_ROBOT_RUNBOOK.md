# Восстановление запуска SmolVLM и пилоты на серийных манипуляторах

## A40 и ошибка Hugging Face 401

По умолчанию загрузчик публичного SmolVLM запускает `hf_hub_download` и оба `from_pretrained` с `token=False`. На сервере ошибка указывала на проверку подписи OAuth токена. Публичный `config.json` проверен с точной серверной версией `huggingface-hub==0.32.4` при заведомо недействительном фоновом `HF_TOKEN`. Для приватного Hub-репозитория можно явно включить аутентификацию через `VLM_HF_AUTH=1`. Для локальных весов укажите `VLM_PATH=/absolute/path/to/snapshot`. [Настройка токенов Hugging Face](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) · [Карточка модели](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)

После публикации правок в `kine-v3` обновите код на сервере. Папки прежнего пилота и smoke остаются доступны. Если пилот уже прошёл, этот вариант начинает с нового smoke.

```bash
set -euo pipefail
cd /root/repo/KinePrimitives-v3
git pull --ff-only origin kine-v3
export RL_VLA_ROOT=/root/repo/RL_VLA_Bootstrapping-reference
export PYTHON_BIN="$PWD/.venv-a40/bin/python"
export VLM_BATCH=4

"$PYTHON_BIN" benchmarks/server_model.py
job_root=$(mktemp -d "$PWD/runs/hf-retry.XXXXXXXX")
OUT="$job_root/smoke" bash scripts/run_a40.sh smoke
VLM_REVISION=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$job_root/smoke/vlm.json")
export VLM_REVISION
OUT="$job_root/full" bash scripts/run_a40.sh full
```

## Загрузка двух A40 в CDPR

В `smoke` и `full` замороженный SmolVLM кодирует независимые диапазоны инструкций на `cuda:0` и `cuda:1`. Сборщик сверяет ревизию модели и порядок строк перед обучением голов. `VLM_BATCH` задаёт размер батча на одну карту. Во время кодирования GPU 1 также может обучать компактный исполнитель. Этапы генерации траекторий MuJoCo выполняются на CPU, а ранкеры затем учатся параллельно на двух A40. Используйте `watch -n 2 nvidia-smi` и ищите `SmolVLM feature devices: cuda:0, cuda:1` в `planner.log`. Новое распределение действует для следующего запуска из обновлённой ветки.

## Параллельные пилоты Panda и UR5e

Обе среды используют модели MuJoCo Menagerie. У Panda сохранён штатный захват модели. UR5e использует штатный фланец и отдельно присоединённый Robotiq 2F‑85. Топология и приводы обеих моделей сохраняются. Захват свободного 40‑мм куба проверяется по физическим контактам, отпускание записывается отдельно.

Сравнение использует одинаковую раскладку целей, массу куба, 20‑мс период и критерии успеха для двух манипуляторов. На входе известен правильный план. Префикс исполняется один раз на кандидата, после чего обе цели проверяются из одного снимка. Сравниваются фиксированный центр, короткий путь, локальный запас в направлении следующего навыка, оценка времени по суставным ограничениям и ретроспективные верхние границы. Номинальные сроки калибруются по отдельным сценам каждого робота, затем применяются к двум режимам ограничения приводов на общих held-out сценах. Сопоставление абсолютного успеха между роботами используйте по общей строке 2,5 с. Текущий CDPR v3 использует другой куб и другую раскладку. Межроботный перенос обучаемого ранжирования требует отдельного протокола и перезапуска CDPR на сопоставимых условиях.

В новой сессии tmux:

```bash
set -euo pipefail
cd /root/repo
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git
git -C mujoco_menagerie sparse-checkout set franka_emika_panda universal_robots_ur5e robotiq_2f85
git -C mujoco_menagerie checkout --detach 0b8773ab17a2472e819ac366cd9f73d4df352435

cd /root/repo/KinePrimitives-v3
export MENAGERIE_ROOT=/root/repo/mujoco_menagerie
ARM_SCENES=8 ARM_WORKERS=2 bash scripts/run_serial_pilots.sh
```

`ARM_WORKERS=2` означает два процесса MuJoCo на каждую среду, всего четыре CPU-воркера. GPU в этих двух пилотах отключены, поэтому они могут идти одновременно с двухкарточным CDPR full при достаточном числе CPU. При меньшем лимите начните с `ARM_WORKERS=1` и разделите CPU с `WORKERS` основного запуска. В новых пилотах пока нет рендера RGB и обучения P/E/R. В каталоге запуска сохраняются `panda/`, `ur5e/`, два лога и `comparison.csv`.

[Franka Panda в Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) · [UR5e в Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e) · [Robotiq в Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotiq_2f85)

## Локальный контрольный запуск

| Робот | Завершено до 2,5 с при ограничении | Короткие сроки PARK / CROSS | Разница верхних границ при коротких сроках | Наибольший сдвиг куба при ограничении |
|---|---:|---:|---:|---:|
| Franka Panda | 320/320 | 0,44 / 0,72 с | +20,31 п.п. | 11,81 мм |
| UR5e + Robotiq | 250/320 | 0,68 / 1,80 с | +9,38 п.п. | 1,21 мм |

В обоих режимах каждой среды было восемь независимых проверочных сцен. Из 70 незавершённых ветвей UR5e все 70 дали тайм-аут CROSS; ошибка в момент тайм-аута составила 15,03–15,78 мм при радиусе успеха 15 мм. Порог сохранён, а значение 250/320 описывает испытанный контроллер и постановку. По имеющимся проверкам зафиксировано ноль потерь куба и нарушений геометрии. Для обеих сред при 2,5 с разница между выбором общей точки и выбором по цели равна нулю. Это пилот аналитического управления.

[Сравнение в CSV](runs/serial_comparison_20261224_235608/comparison.csv) · [Panda](runs/serial_comparison_20261224_235608/panda/summary.json) · [UR5e](runs/serial_comparison_20261224_235608/ur5e/summary.json)
