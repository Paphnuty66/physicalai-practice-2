# Physical AI Practice 2 — обучение Franka Panda задаче PickCube

Учебный проект по практикуму **«Введение в Physical AI»**: обучение манипулятора **Franka Emika Panda** поднимать куб и доставлять его в цель (**PandaPickCube**) в MuJoCo Playground (MJX) методом **PPO** (RSL-RL 3.x).

Репозиторий: <https://github.com/Paphnuty66/physicalai-practice-2>

## Возможности

- Обучение с нуля в 4096 параллельных средах (GPU) или 64 (CPU/MPS) — `train.py` или `train.ipynb` (Colab).
- Инференс политики: интерактивный просмотр через `mujoco.viewer` (VNC) или запись видео в `.mp4`.
- Оценка метрик: `mean_reward`, захват куба (grasp rate), success rate.
- Готовое Docker-окружение (GPU/CPU) с noVNC; автовыбор устройства `cuda → mps → cpu`.
- OOD-эксперименты: смещение позиции куба (`--cube_x`, `--cube_y`) и шум наблюдений (`--obs_noise`).
- Автотесты (`pytest`), скриншоты и таблицы экспериментов.

## Стек

Python 3 · MuJoCo/MJX 3.5.0 · MuJoCo Playground (`playground[learning]==0.1.0`) · JAX 0.6.2 · PyTorch 2.6.0 · RSL-RL 3.x (PPO) · imageio, TensorBoard, pytest · Docker (Xvfb, x11vnc, noVNC, supervisord)

## Структура

```text
├── config.py               # Общий конфиг среды и сетей actor/critic
├── train.py                # Обучение (RSL-RL PPO), CLI
├── train.ipynb             # Самодостаточный ноутбук для Google Colab
├── inference.py            # Инференс: просмотр (VNC) или запись mp4
├── device_utils.py         # Автовыбор устройства/числа сред/MJX-бэкенда
├── panda_teleop.py         # Ручное управление суставами Panda
├── mujoco_sim.py           # Демо-сцена MuJoCo viewer (падающий куб)
├── educational_outcomes.md # Образовательные результаты по 7 урокам
├── environment/            # Dockerfile (GPU), Dockerfile.cpu, supervisord.conf
├── scripts/                # run_container.sh, kill_container.sh
├── tests/                  # test_env.py, test_train.py
├── logs/                   # Логи 5 экспериментов: config.json, чекпоинты model_*.pt, TensorBoard, video.mp4
│   ├── baseline/
│   ├── num_envs_2048/
│   ├── box_target_strong/
│   ├── qpos_strong/
│   └── gripper_box_zero/   # Самостоятельный эксперимент
├── Скриншоты/              # 22 скриншота этапов и экспериментов
└── Таблицы/                # find-the-parameters.xlsx, таблица_наблюдений.xlsx
```

## Быстрый старт

Нужен **Docker** (для GPU — NVIDIA-драйвер и Container Toolkit). Все команды `python3`/`pytest` выполняются **внутри контейнера**.

```bash
git clone https://github.com/Paphnuty66/physicalai-practice-2.git
cd physicalai-practice-2

bash scripts/run_container.sh            # автовыбор GPU/CPU
bash scripts/run_container.sh --cpu      # явно CPU
bash scripts/run_container.sh --gpu      # явно GPU
bash scripts/run_container.sh --rebuild  # пересобрать образ
bash scripts/kill_container.sh           # удалить контейнеры
```

- GPU: образ `mujoco-vnc`, контейнер `mujoco-sim`; CPU: образ `mujoco-vnc-cpu`, контейнер `mujoco-sim-cpu`.
- Проект монтируется в `/workspace`.
- **noVNC**: <http://localhost:6080/vnc.html>, VNC-клиент: `localhost:5900`.
- Удалённый сервер: `ssh -L 6080:localhost:6080 -L 5900:localhost:5900 USER@HOST`, затем открыть noVNC.

**Без локальной GPU** — откройте `train.ipynb` в Google Colab (Runtime → GPU), выполняйте ячейки сверху вниз. Параметры задаются переменными `NUM_ENVS`, `MAX_ITERS`, `SAVE_INTERVAL`, `SEED`, `EXP_NAME`, `RESUME`, `DEVICE`, `LOG_ROOT`. На T4 при OOM уменьшите `NUM_ENVS` до `1024`/`512`. Логи складываются в `logs/<имя_эксперимента>/` внутри `LOG_ROOT`.

## Обучение

```bash
python3 train.py
python3 train.py --num_envs 4096 --max_iters 1001 --exp_name my_run
python3 train.py --resume logs/my_run/model_150.pt
```

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--exp_name` | `PandaPickCube_YYYYMMDD_HHMMSS` | Имя эксперимента (`logs/<exp_name>/`) |
| `--num_envs` | `4096` (CUDA) / `64` (CPU) | Число параллельных сред |
| `--max_iters` | `1001` | Итераций обучения |
| `--device` | авто `cuda:0 → mps → cpu` | Устройство PyTorch |
| `--resume` | — | Продолжить с чекпоинта |
| `--save_interval` | `50` | Частота сохранения чекпоинтов |
| `--seed` | `1` | Random seed |

В `logs/<имя_эксперимента>/` сохраняются `config.json`, чекпоинты `model_<N>.pt` (каждые 50 итераций: от `model_0.pt` до `model_1000.pt`) и события TensorBoard (`tensorboard --logdir logs`). Логи пяти проведённых экспериментов включены в репозиторий в папке [`logs/`](logs) — см. раздел «[Логи и воспроизводимость](#логи-и-воспроизводимость)».

## Инференс

```bash
# Интерактивный просмотр (через VNC)
python3 inference.py --checkpoint logs/my_run/model_300.pt

# Запись видео
python3 inference.py --checkpoint logs/my_run/model_500.pt --record video.mp4 --episodes 5

# OOD-эксперимент: позиция куба и шум наблюдений
python3 inference.py --checkpoint logs/my_run/model_500.pt --cube_x 0.5 --cube_y 0.1 --obs_noise 0.05
```

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--checkpoint` | **обязателен** | Путь к `model_N.pt` |
| `--device` | авто | Устройство PyTorch |
| `--record` | — | Путь к mp4; без флага — интерактивный `mujoco.viewer` |
| `--episodes` | `5` | Число эпизодов |
| `--seed` | `42` | Random seed |
| `--cube_x`, `--cube_y` | случайно | Начальная позиция куба |
| `--obs_noise` | `0.0` | СКО шума наблюдений на каждом шаге |

Метрики: **захват** — куб поднялся выше `GRASP_Z_THRESHOLD = 0.2`; **успех** — расстояние куб–цель в конце эпизода меньше `SUCCESS_THRESHOLD = 0.05` м. Сравнение запусков без флагов и с флагами показывает границы робастности политики (OOD); domain randomization — способ её повысить.

## Дополнительные скрипты

- `python3 panda_teleop.py` — ручное управление суставами Panda в `mujoco.viewer` (`Ctrl+M` — слайдеры, `Ctrl+R` — сброс, `Пробел` — пауза, `Esc` — выход).
- `python3 mujoco_sim.py` — простая демо-сцена (плоскость и падающий куб) для проверки viewer/VNC.

## Конфигурация

Параметры задаются в `config.py` (общие для обучения и инференса) и через флаги/поля конфига среды (подробнее — `Таблицы/find-the-parameters.xlsx`):

| Параметр | Где | По умолчанию |
|---|---|---|
| Среда | `config.py` → `ENV_NAME` | `PandaPickCube` |
| `num_envs` | `train.py --num_envs` | `4096` (CUDA) / `64` (CPU) |
| `max_iters` | `train.py --max_iters` | `1001` |
| `learning_rate` | `algorithm.learning_rate` | `0.001` |
| Actor/Critic hidden dims | `ACTOR_HIDDEN_DIMS`, `CRITIC_HIDDEN_DIMS` | `[512, 256, 128]` |
| Активация / `init_noise_std` | `ACTIVATION`, `INIT_NOISE_STD` | `elu` / `1.0` |
| `gripper_box` | `env_cfg.reward_config.scales.gripper_box` | `4.0` |
| `box_target`, `robot_target_qpos` | `env_cfg.reward_config.scales` | веса наград Playground |

Особенности: `build_runner_cfg()` переводит конфиг Playground в формат RSL-RL 3.x; на CPU MJX-бэкенд переключается с `warp` на `jax`; чекпоинты с GPU грузятся с `map_location=device`.

## Тесты

```bash
pytest tests -v
```

- `tests/test_env.py` — загрузка `PandaPickCube`, размеры наблюдений, `action_size == 8` (7 DOF + захват), `reset`/`step` под `jax.jit`.
- `tests/test_train.py` — RSL-RL конфиг (PPO), `RSLRLBraxWrapper` (64 среды), 2 итерации обучения и сохранение чекпоинта.

## Гипотезы

До проведения экспериментов были сформулированы проверяемые гипотезы. Каждая гипотеза ниже сопоставлена с фактическим результатом в разделе «[Сопоставление гипотез с результатами](#сопоставление-гипотез-с-результатами)»; сырые метрики и логи — в разделе «[Результаты экспериментов](#результаты-экспериментов)».

| # | Эксперимент | Гипотеза (до запуска) | Ожидаемый проверяемый признак |
|---|---|---|---|
| H1 | `baseline` | Стандартные веса наград `PandaPickCube` и PPO с 4096 средами за 1001 итерацию позволяют сформировать захват и доставку куба к цели. | Высокий `mean_reward`, ненулевой SR (близкий к 10/10), в поведении есть захват и перенос куба. |
| H2 | `num_envs_2048` | Уменьшение числа параллельных сред вдвое (4096 → 2048) не ухудшит итоговое качество политики и сократит время обучения. | SR не ниже baseline (≥ 9/10), время обучения заметно меньше 118.9 мин. |
| H3 | `box_target_strong` | Усиление награды за близость куба к цели (`scales.box_target = 40.0`) ускорит и/или улучшит доставку куба. | SR не ниже baseline, поведение с доставкой куба к цели. |
| H4 | `qpos_strong` | Сильное усиление компоненты `robot_target_qpos = 30.0` удержит манипулятор в рабочей конфигурации и облегчит выполнение задачи. | Устойчивая рабочая поза и ненулевой SR; при усилении сигнала не должно быть вырождения поведения. |
| H5 | `gripper_box_zero` (самостоятельный эксперимент) | Обнуление компоненты `gripper_box` лишит политику стимула сближать гриппер с кубом и смыкать его; оставшихся наград `box_target` и `robot_target_qpos` недостаточно для pick-and-place. Политика застрянет в локальном оптимуме. | SR = 0, `mean_reward` существенно ниже baseline, робот не подходит к кубу / не захватывает его. |

### Самостоятельный эксперимент `gripper_box_zero`

**Гипотеза H5.** Компонента награды `gripper_box` критична для формирования захвата: если её обнулить, агент перестанет сближать гриппер с кубом, а оставшиеся сигналы (`box_target`, `robot_target_qpos`) приведут его в локальный оптимум без выполнения задачи. Проверяемое предсказание: `SR = 0`, `mean_reward` значительно ниже baseline, робот неподвижен или не приближается к кубу. Альтернатива (опровержение гипотезы): политика всё равно обучится захвату и доставке за счёт оставшихся наград.

**Что изменено.** В `train.py` добавлено `env_cfg.reward_config.scales.gripper_box = 0.0`; остальные параметры обучения соответствуют `logs/gripper_box_zero/config.json` (PPO, 1001 итерация, seed 1). Для воспроизведения нужно добавить эту строку в `train.py` (стандартное значение для baseline — `gripper_box = 4.0`).

**Результат.** Гипотеза **подтверждена**: `mean_reward = 82.16` (против 1388.55 у baseline), `SR = 0/10`, робот остаётся неподвижным и к кубу не подходит. Это показывает, что без компоненты `gripper_box` обучение вырождается в локальный оптимум, а сама компонента необходима для формирования захвата. Логи и чекпоинты: [`logs/gripper_box_zero/`](logs/gripper_box_zero).

## Сопоставление гипотез с результатами

| Гипотеза | Эксперимент | Фактический результат | Вердикт |
|---|---|---|---|
| H1 | `baseline` | `mean_reward = 1388.55`, SR = 9/10; робот дотягивается, захватывает и переносит куб к цели. | **Подтверждена** |
| H2 | `num_envs_2048` | `mean_reward = 1310.80`, SR = 10/10, время 38.6 мин против 118.9 мин у baseline. | **Подтверждена**: качество не хуже, обучение быстрее |
| H3 | `box_target_strong` | `mean_reward = 1059.90`, SR = 0/10; робот подходит к кубу, но гриппер не смыкается. | **Опровергнута**: усиление `box_target` не улучшило доставку и сломало формирование захвата |
| H4 | `qpos_strong` | `mean_reward = 4530.38`, SR = 0/10; робот стоит неподвижно, несмотря на высокий reward. | **Опровергнута**: политика эксплуатирует доминирующий сигнал `robot_target_qpos` (reward hacking / локальный оптимум) |
| H5 | `gripper_box_zero` | `mean_reward = 82.16`, SR = 0/10; робот неподвижен, к кубу не подходит. | **Подтверждена**: `gripper_box` критична для захвата |

Общий вывод: изменение весов наград легко приводит к локальным оптимумам (захват не формируется, высокий `mean_reward` не гарантирует успех), а уменьшение `num_envs` вдвое ускоряет обучение без потери качества. Обнуление `gripper_box` подтвердило, что эта компонента награды необходима для освоения захвата.

## Результаты экспериментов

Из `Таблицы/таблица_наблюдений.xlsx` (1001 итерация, SR — success rate на 10 эпизодах):

| Эксперимент | Изменение | `mean_reward` | SR | Время | Поведение | Логи |
|---|---|---|---|---|---|---|
| `baseline` | — | 1388.55 | 9/10 | 118.9 мин | Дотягивается, захватывает, переносит куб к цели | [`logs/baseline/`](logs/baseline) |
| `num_envs_2048` | `--num_envs 2048` | 1310.80 | 10/10 | 38.6 мин | Уверенно доставляет куб к цели | [`logs/num_envs_2048/`](logs/num_envs_2048) |
| `box_target_strong` | `scales.box_target = 40.0` | 1059.90 | 0/10 | 64.1 мин | Подходит к кубу, но гриппер не смыкается | [`logs/box_target_strong/`](logs/box_target_strong) |
| `qpos_strong` | `scales.robot_target_qpos = 30.0` | 4530.38 | 0/10 | 82.5 мин | Робот стоит неподвижно | [`logs/qpos_strong/`](logs/qpos_strong) |
| `gripper_box_zero` | `scales.gripper_box = 0.0` | 82.16 | 0/10 | 76.4 мин | Робот неподвижен, к кубу не подходит | [`logs/gripper_box_zero/`](logs/gripper_box_zero) |

### Логи и воспроизводимость

В папке [`logs/`](logs) лежат результаты всех пяти запусков. Каждый каталог `logs/<эксперимент>/` содержит:

- `config.json` — конфигурация PPO, сетей actor/critic и параметров запуска;
- 21 чекпоинт `model_0.pt`, `model_50.pt`, …, `model_1000.pt` (каждые 50 итераций) — можно продолжить обучение или независимо оценить промежуточные политики;
- TensorBoard-события `events.out.tfevents.*` — кривые обучения (`tensorboard --logdir logs`);
- `video.mp4` — записанное поведение финальной политики.

Проверка без повторного обучения (внутри контейнера):

```bash
tensorboard --logdir logs
python3 inference.py --checkpoint logs/baseline/model_1000.pt --record baseline_replay.mp4 --episodes 10 --seed 42
python3 inference.py --checkpoint logs/gripper_box_zero/model_1000.pt --record gripper_box_zero_replay.mp4 --episodes 10 --seed 42
```

Для воспроизведения экспериментов используются те же CLI-флаги и изменения масштабов наград из таблицы выше; для `gripper_box_zero` нужно добавить в `train.py` строку `env_cfg.reward_config.scales.gripper_box = 0.0`, для `baseline` изменений не требуется.

Скриншоты этапов и экспериментов — в папке [`Скриншоты/`](Скриншоты): baseline (2–4), TensorBoard (5, 6, 11), эксперименты (7, 13–22), изменения в коде (12, 16, 19).

Образовательные результаты по 7 урокам практики — в [`educational_outcomes.md`](educational_outcomes.md).

## Устранение неполадок

| Проблема | Решение |
|---|---|
| Нужен GPU-режим без `nvidia-smi` | Установите драйвер NVIDIA и Container Toolkit или запустите `--cpu` |
| Падает MJX/`warp` на CPU | Убедитесь, что вызывается `apply_mjx_overrides_to_playground_cfg()` до `registry.load()` |
| OOM в Colab (T4) | Уменьшите `NUM_ENVS` до `1024` или `512` |
| Чекпоинт с GPU на CPU/MPS | Загружайте с `map_location=device` (уже в `inference.py`) |
| Нет доступа к viewer на сервере | SSH-туннель `-L 6080:... -L 5900:...` и <http://localhost:6080/vnc.html> |
