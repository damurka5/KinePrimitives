# Восстановление запуска SmolVLM и пилоты на серийных манипуляторах

## A40 и ошибка Hugging Face 401

Для публичного SmolVLM задайте `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` до запуска Python и его CUDA-воркеров. Transformers 4.52.4 делает отдельный запрос к `additional_chat_templates` без передачи `token=False` из `from_pretrained`. Поэтому проверка `config.json` может пройти, а воркер на этапе `fit` получить HTTP 401 из-за фонового OAuth-токена. Для приватного Hub-репозитория предусмотрена явная аутентификация через `VLM_HF_AUTH=1`. Для локальных весов укажите `VLM_PATH=/absolute/path/to/snapshot`. [Настройка токенов Hugging Face](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) · [Карточка модели](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct)

После публикации правок в `kine-v3` обновите код на сервере. Папки прежнего пилота и smoke остаются доступны. Если пилот уже прошёл, этот вариант начинает с нового smoke.

```bash
set -euo pipefail
cd /root/repo/KinePrimitives-v3
git pull --ff-only origin kine-v3
export RL_VLA_ROOT=/root/repo/RL_VLA_Bootstrapping-reference
export PYTHON_BIN="$PWD/.venv-a40/bin/python"
export VLM_BATCH=4
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset VLM_HF_AUTH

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

## Закрытый композиционный эксперимент

Протокол, исторические показатели v3, генерирующие семейства и разбиения описаны в [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) и [compositional_data.py](benchmarks/compositional_data.py). Конфигурации роботов и контрольные суммы Menagerie заданы в [study_physics.py](benchmarks/study_physics.py). CDPR использует обучаемый исполнитель v3. Panda и UR5e используют замороженные аналитические IK-исполнители пилота. Base, Axes и Next обучаются отдельно для каждого робота и разбиения. Результаты ранжирования сравниваются внутри среды.

### Серверный tmux

На сервере откройте `tmux new -s kine-composition`. Внутри сессии, с двумя выделенными A40 и CPU по квоте:

```bash
set -euo pipefail
cd /root/repo/KinePrimitives-v3
git switch kine-v3
git pull --ff-only origin kine-v3
git rev-parse HEAD
# При отсутствии .venv-a40: bash scripts/setup_a40.sh
export PYTHON_BIN="$PWD/.venv-a40/bin/python"
export RL_VLA_ROOT=/root/repo/RL_VLA_Bootstrapping-reference
export MENAGERIE_ROOT=/root/repo/mujoco_menagerie
export VLM_REVISION=753c1752602b5e739af7a7fa6947a635051897a3
export VLM_BATCH=4 WORKERS=2
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
unset VLM_HF_AUTH

nvidia-smi --query-gpu=index,name,memory.total --format=csv
"$PYTHON_BIN" - <<'PY'
import torch
assert torch.cuda.device_count() >= 2, "Expose two scheduler-allocated A40s"
for i in (0, 1):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, p.total_memory, torch.cuda.get_device_capability(i))
    assert "A40" in p.name and torch.cuda.get_device_capability(i)[0] >= 8
PY
PYTHONPATH="$PWD/benchmarks" "$PYTHON_BIN" - <<'PY'
from transformers import AutoProcessor
from server_model import model_source, pin_revision

name, rev, token = pin_revision(model_source())
processor = AutoProcessor.from_pretrained(name, revision=rev, token=token, trust_remote_code=False)
if not processor.chat_template:
    raise RuntimeError("SmolVLM chat template is missing")
print("SmolVLM processor ready:", name, rev)
PY

mkdir -p runs
job_root=$(mktemp -d "$PWD/runs/compositional.XXXXXXXX")
printf '%s\n' "$job_root"
for robot in cdpr panda ur5e; do
  ROBOT="$robot" SPLIT=primary OUT="$job_root/smoke/$robot" bash scripts/run_compositional.sh smoke
done
```

Если Menagerie ещё нет, установите закреплённую ревизию командами из раздела о серийных пилотах. Запускайте smoke последовательно, поскольку каждый использует обе карты. В `logs/fit.log` и `logs/test.log` проверяйте строку `SmolVLM feature devices: cuda:0, cuda:1`. Если рабочая сессия менеджера задач выделила больше двух карт, ограничьте список устройств парой выделенных A40 перед запуском. `VLM_PATH` может указывать на локальный каталог снимка с именем точной ревизии.

#### Продолжение после 401

Возьмите `job_root` из вывода прерванного запуска. Если `prepared.json` уже записан, используйте прежний каталог с RGB и физическим банком. Блок пропускает завершённые smoke и повторяет незавершённые этапы в том же каталоге.

```bash
bash <<'BASH'
set -euo pipefail
cd /root/repo/KinePrimitives-v3
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 MUJOCO_GL=egl
unset VLM_HF_AUTH
export PYTHON_BIN="$PWD/.venv-a40/bin/python"
export RL_VLA_ROOT=/root/repo/RL_VLA_Bootstrapping-reference
export MENAGERIE_ROOT=/root/repo/mujoco_menagerie
export VLM_REVISION=753c1752602b5e739af7a7fa6947a635051897a3
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
job_root=/absolute/path/to/runs/compositional.XXXXXXXX
test -d "$job_root/smoke"

for robot in cdpr panda ur5e; do
  out="$job_root/smoke/$robot"
  if [[ -f "$out/complete.json" ]]; then
    continue
  fi
  if [[ ! -f "$out/prepared.json" ]]; then
    ROBOT="$robot" SPLIT=primary OUT="$out" bash scripts/run_compositional.sh smoke
    continue
  fi
  for stage in fit test; do
    if [[ $stage == fit && -f "$out/freeze.json" ]]; then
      continue
    fi
    "$PYTHON_BIN" -u benchmarks/run_compositional.py "$stage" --robot "$robot" \
      --partition primary --out "$out" --smoke --batch 4 --workers 2 \
      2>&1 | tee -a "$out/logs/$stage.log"
  done
done
BASH
```

Для прерванного основного запуска используйте `ROBOT`, `SPLIT` и `OUT` исходного запуска без `--smoke`. Вызовите `bash scripts/run_compositional.sh fit` при наличии `prepared.json` и затем `bash scripts/run_compositional.sh test` после записи `freeze.json`. Когда `freeze.json` уже существует, продолжайте с `test`. Можно обновить runbook обычным `git pull --ff-only origin kine-v3`: этот файл не входит в контрольные суммы кода эксперимента.

### Параллельные пилоты и полный прогон

Для отдельного воспроизведения исторических аналитических пилотов задайте каталог и запустите две среды параллельно:

```bash
ARM_SCENES=8 ARM_WORKERS=2 PYTHON_BIN="$PYTHON_BIN" \
  OUT="$job_root/analytical-serial-pilots" bash scripts/run_serial_pilots.sh
```

Для нового исследования после успешных smoke подготовьте банки train/validation и RGB. Следующий блок расходует до шести воркеров MuJoCo на разбиение и запускает остальные небольшие CPU-этапы подготовки в тех же процессах. При меньшей квоте поставьте `WORKERS=1` или запускайте роботов по очереди. RGB на Linux использует MuJoCo EGL. Этап `prepare` выполняет полный аудит CDPR и атомарный контроль исполнителя, для серийных роботов проверяет захват и отпускание. Обучение SmolVLM-голов и CUDA-ранкеров начинается на этапе `fit`.

```bash
for split in primary repeat; do
  pids=()
  for robot in cdpr panda ur5e; do
    ROBOT="$robot" SPLIT="$split" OUT="$job_root/$split/$robot" bash scripts/run_compositional.sh prepare &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  test "$failed" -eq 0

  for robot in cdpr panda ur5e; do
    ROBOT="$robot" SPLIT="$split" OUT="$job_root/$split/$robot" bash scripts/run_compositional.sh fit
  done

  if [[ $split == primary ]]; then
    mkdir -p "$job_root/transfer/ur5e"
    "$PYTHON_BIN" benchmarks/run_compositional.py transfer-fit --robot ur5e \
      --out "$job_root/transfer/ur5e" --sources "$job_root/primary/cdpr" "$job_root/primary/panda" \
      2>&1 | tee "$job_root/transfer/ur5e/fit.log"
  fi

  for robot in cdpr panda ur5e; do
    ROBOT="$robot" SPLIT="$split" OUT="$job_root/$split/$robot" bash scripts/run_compositional.sh test
  done

  if [[ $split == primary ]]; then
    "$PYTHON_BIN" benchmarks/run_compositional.py transfer-test --robot ur5e \
      --out "$job_root/transfer/ur5e" --target "$job_root/primary/ur5e" \
      2>&1 | tee "$job_root/transfer/ur5e/test.log"
  fi
done
```

Для одного робота и разбиения `full` последовательно выполняет `prepare`, `fit` и `test`. Для повтора используйте отдельный `OUT` и `SPLIT=repeat`. Для записи состояния запуска на Mac используйте `cpu-smoke` с отдельным `OUT`, локальными ассетами и тем же снимком энкодера. Этот режим использует FP32 и отдельные seed сцен. Вывод о генеральной совокупности делается по запечатанному full.

### Файлы одного запуска

- `study.json`, `code.json`, `runtime.json`, `environment.txt` и `physics.json` содержат условия, контрольные суммы и версии. В `cdpr_audit/physics_diagnostics.json` и NPZ рядом записан аудит контактов и чувствительности к шагу.
- `splits/{train,val,test}/scenes.json` и `instructions.json` содержат сцены, язык, семейство и разметку. Рендеры и кэши лежат в том же сплите. `splits/test/predictions.jsonl` содержит исходную фразу, результат и отказ разбора, метки и предсказания для каждого seed.
- `checkpoints/P_*.pt`, `P_fit_*.json` в той же папке, `bank/executor.npz` для CDPR, `bank/R_*.pt`, `encoder.json` и `freeze.json` позволяют воспроизвести выбор по validation и подтвердить происхождение test.
- `bank/{train,val,test}_analytic_bank.json`, `*_physical_traces.json` и `*.npz` описывают физическое исполнение, кандидатуры, время, статусы и ошибку на тайм-аутах CROSS. Обучаемые методы используют эти банки. Длинный горизонт и короткие сроки показаны отдельно.
- `splits/test/report.json`, `planner_metrics.csv`, `ranker_metrics.csv`, `rank_choices.npz` и `physical_branches.csv` содержат метрики и связь с выбранными физическими ветвями. Наличие `complete.json` подтверждает завершение test. Логи этапов находятся в `logs/{prepare,fit,test}.log`.
- `transfer/ur5e/transfer_freeze.json`, `report.json`, `predictions.jsonl` и `planner_metrics.csv` содержат отдельный эксперимент переноса P. Он использует test RGB UR5e и validation CDPR/Panda.
