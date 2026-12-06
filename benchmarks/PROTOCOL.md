# Протокол воспроизводимых бенчмарков DistFuse (`PROTOCOL.md`)

**Версия протокола:** `1.0-freeze` (Фаза 0, задача `0.5` мастер-плана [`docs/arxiv-v1-plan.md`](../docs/arxiv-v1-plan.md))  
**Целевой релиз кода:** `distfuse 0.4.1` (`scikit-learn==1.8.0`, `aeon==1.6.0`, окружение в [`env_versions.txt`](env_versions.txt))  
**Статус:** заморожен до запуска Фаз 1–4.

Документ задаёт единый обязательный протокол данных, генерации фона, стресс-тестов, метрик, бейзлайнов, лимитов ресурсов и форматов артефактов для всех бенчмарков (`benchmarks/*`) и исследований (`experiments/*`).

---

## 1. Железное правило анти-утечки (`Strict Anti-Leakage Rule`)

### 1.1. Исключения: ранее виденные данные и seeds

Следующие реальные датасеты и синтетические seeds уже использовались при разработке `distfuse 0.2.0–0.4.0`, в ноутбуках презентации (`experiments/benchmarks/`, `experiments/investigations/`, `experiments/synthetic/`) или юнит-тестах и **строго запрещены к включению в `holdout3`**:

- **UCR (одноканальные):** `ACSF1`, `OSULeaf`, `ArrowHead`, `GunPoint`
- **UEA (многоканальные):** `BasicMotions`
- **Реальные прикладные панели:** `S&P 500`, `BDG2` (Building Data Genome 2)
- **Синтетические seeds:**
  - раунды 1–3 (`HIST`, `dev/holdout/holdout2`): `42`, `123`, `456`, `1042`, `1123`, `1456`, `2042`, `2123`, `2456`
  - `make_scaling` и `background_high_d.ipynb`: `202609701`, `202609702`, `202609703`, `202609704`, `202609705`
  - `stage1_autocalibration_r3.ipynb`: `202609801`
  - прочие исторические/тестовые seeds в `experiments/` и `distfuse/tests/`: `0`, `1`, `2`, `3`, `4`, `5`, `7`, `11`, `300`, `1000`, `2026`, `12345`, `100000`, `20261008`, `20261009`

### 1.2. Изоляция `holdout3` и пулов доноров

1. **Полный запрет доступа до Фазы 4.1:** до заморозки конфигурации алгоритма тегом `v0.4.1-paper-freeze` категорически запрещено скачивать, кэшировать, инспектировать или запускать любые модели/селекторы порогов на датасетах `holdout3` и синтетических seeds `202699001..202699005`, а также выбирать гиперпараметры или дефолтные режимы (например, PLSCAN `distance` vs `size` в `2.3`) по итогам Фазы 3 или `holdout3`.
2. **Изоляция близнецов и пулов доноров:** сплиты `Public`, `holdout3` и пулы доноров `DONORS_*` / `SINGLETON_EXTRA_*` 100% не пересекаются ни по именам наборов, ни по родственным записям из одного эксперимента/источника (`Cricket*`, `UWaveGestureLibrary*`, `GunPoint*`, `NonInvasiveFetalECGThorax1/2`, `EOGHorizontal/VerticalSignal`, `SelfRegulationSCP1/2`, `FiftyWords/WordSynonyms`, `FaceAll/FacesUCR`, `EthanolConcentration/EthanolLevel`, `Phalanx*`, `Pig*`, `SonyAIBORobotSurface1/2`, `Freezer*`, `Worms*`).
3. **Однократный прогон (Фаза 4.1):** независимый воркер-верификатор прогоняет `holdout3` ровно один раз на `v0.4.1-paper-freeze` (seeds инъекции фона `[901, 902, 903]`, стресс масштаба `904`) и публикует все метрики, p-value и провалы **verbatim**, без повторного тюнинга.

---

## 2. Источники данных, правила загрузки и предобработки

1. **Источники и кэш:**
   - локальный кэш: `benchmarks/data/` (в `.gitignore`; хранение наборов `holdout3` в Фазах 1–3 запрещено);
   - основной загрузчик UEA/UCR: `aeon.datasets.load_classification(name, split=None, ...)` (доступность `timeseriesclassification.com` и Zenodo `tsc_zenodo` подтверждена в `0.2`);
   - резерв при офлайн-сбое: локальная копия `tsml-repo` либо встроенные `.ts` из `sktime` для `ACSF1`, `OSULeaf`, `ArrowHead`, `GunPoint`, `BasicMotions`;
   - реальные панели (`benchmarks/real_panels/`): `S&P 500` и `BDG2` (GitHub raw / Git LFS); опциональные панели (`Berka`, `Rossmann`, `Low Carbon London`) подключаются только при легальном открытом доступе без обхода ограничений, иначе логируется `status="unavailable"`.
2. **Объединение `train + test` и кодирование меток:** выборки объединяются в порядке `[TRAIN; TEST]` (стандарт Javed et al., 2020; Holder et al., 2023 / KASBA). Строковые метки кодируются детерминированно в `0..K-1` (`pd.factorize(y, sort=True)[0]`) и передаются только в `distfuse.metrics`.
3. **Каноническая форма панели:** выход `aeon` `(N, D, T)` приводится к `(N, T, D)` типа `np.float32` (`np.transpose(X, (0, 2, 1)).astype(np.float32)`).
4. **Пороги допуска:** `T >= 34` (точный минимум `OrdinalDistance(lags=(1, 4, 16)).min_length() = 34`) и `N >= 40` (`N >= 60` для `holdout3`).
5. **Обработка `NaN` / нефинитных значений:** для каждого `(i, d)` если все отсчёты нефинитны — канал заполняется `0.0` (фиксируется в метаданных загрузчика); иначе выполняется линейная интерполяция по конечным отсчётам (`np.interp(idx, finite_idx, x[finite_idx])`) с удержанием краевых значений. Обязателен инвариант `np.isfinite(X).all()`.
6. **Ряды переменной длины:** сначала используется официальная равнодлинная версия TSML `load_classification(name, load_equal_length=True)`, если `T_eq >= 34` (проверено в `aeon==1.6.0`: `CharacterTrajectories` → `(2858, 3, 119)`, `K=20`; `SpokenArabicDigits` → `(8798, 13, 65)`, `K=10`). Для прочих наборов переменной длины — линейный ресемплинг `np.interp` каждого канала на сетку длины `T_target = clip(int(median_length), 34, max_length)`.

---

## 3. Архив UEA (многомерные ряды)

Все 30 наборов канонического списка `aeon.datasets.tsc_datasets.UEA` проверены по метаданным `aeon.datasets.get_dataset_meta_data()` (`N = TrainSize + TestSize`): 6 исключено + 18 `Public` + 6 `holdout3` = 30.

### 3.1. Исключённые наборы UEA (6 из 30)

| Датасет | `N` | `T` | `D` | `K` | `Type` | Причина исключения |
|---|---:|---:|---:|---:|---|---|
| `AtrialFibrillation` | 30 | 640 | 2 | 3 | `ECG` | `N = 30 < 40` |
| `StandWalkJump` | 27 | 2500 | 4 | 3 | `ECG` | `N = 27 < 40` |
| `PenDigits` | 10992 | 8 | 2 | 10 | `MOTION` | `T = 8 < 34` |
| `RacketSports` | 303 | 30 | 6 | 4 | `HAR` | `T = 30 < 34` |
| `JapaneseVowels` | 640 | ≤ 29 | 12 | 9 | `AUDIO` | переменная длина, `T_max = 29 < 34` |
| `InsectWingbeat` | 50000 | var | 200 | 10 | `AUDIO` | `N = 50 000, D = 200` вне `O(N²)` RAM и лимита 600 с |

### 3.2. Публичный бенчмарк UEA (`Public UEA`, 18 наборов)

Включает **14 основных (`Core`)** и **4 сверхресурсных (`Extreme`)** набора, в том числе `BasicMotions` и наборы задачи `3.4` (`ArticularyWordRecognition`, `NATOPS`, `SpokenArabicDigits`, `BasicMotions`).

| # | Датасет | Группа | `N` | `T` | `D` | `K` | `Type` | Назначенный OOD-донор |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `BasicMotions` | Core | 80 | 100 | 6 | 4 | `HAR` | `SelfRegulationSCP1` |
| 2 | `Libras` | Core | 360 | 45 | 2 | 15 | `HAR` | `EthanolConcentration` |
| 3 | `Handwriting` | Core | 1000 | 152 | 3 | 26 | `HAR` | `EthanolConcentration` |
| 4 | `UWaveGestureLibrary` | Core | 4479 | 315 | 3 | 8 | `HAR` | `SelfRegulationSCP1` |
| 5 | `EthanolConcentration` | Core | 524 | 1751 | 3 | 4 | `SPECTRO` | `Handwriting` |
| 6 | `Cricket` | Core | 180 | 1197 | 6 | 12 | `HAR` | `SelfRegulationSCP1` |
| 7 | `SelfRegulationSCP1` | Core | 561 | 896 | 6 | 2 | `EEG` | `Cricket` |
| 8 | `SelfRegulationSCP2` | Core | 380 | 1152 | 7 | 2 | `EEG` | `ArticularyWordRecognition` |
| 9 | `ArticularyWordRecognition` | Core | 575 | 144 | 9 | 25 | `MOTION` | `PhonemeSpectra` |
| 10 | `PhonemeSpectra` | Core | 6668 | 217 | 11 | 39 | `AUDIO` | `NATOPS` |
| 11 | `NATOPS` | Core | 360 | 51 | 24 | 6 | `HAR` | `MotorImagery` |
| 12 | `MotorImagery` | Core | 378 | 3000 | 64 | 2 | `EEG` | `FaceDetection` |
| 13 | `CharacterTrajectories` | Core (`_eq`) | 2858 | 119 | 3 | 20 | `MOTION` | `SelfRegulationSCP1` |
| 14 | `SpokenArabicDigits` | Core (`_eq`) | 8798 | 65 | 13 | 10 | `SPEECH` | `NATOPS` |
| 15 | `FaceDetection` | Extreme | 9414 | 62 | 144 | 2 | `EEG` | `PEMS-SF` |
| 16 | `PEMS-SF` | Extreme | 440 | 144 | 963 | 7 | `OTHER` | `DuckDuckGeese` |
| 17 | `DuckDuckGeese` | Extreme | 100 | 270 | 1345 | 5 | `AUDIO` | `PEMS-SF` (§6.3) |
| 18 | `EigenWorms` | Extreme | 259 | 17984 | 6 | 5 | `MOTION` | `SelfRegulationSCP1` |

**Правило ресурсных ограничений (`Extreme Tier`):**
- Все 18 наборов запускаются в исходном разрешении с жёстким лимитом `timeout_sec = 600.0`; превышение времени/памяти фиксируется как `status="timeout"` / `"oom"` без исключения задним числом.
- Смешивать прореженные/усечённые версии с полными в основных таблицах и CD-диаграммах запрещено; опциональные диагностические прогоны с прореживанием (`EigenWorms` / `DuckDuckGeese`) помечаются `variant="subsampled"` в отдельной таблице.
- Для `DuckDuckGeese` (`D=1345`) от `PEMS-SF` (`D=963`) каналы собираются по общему правилу `D_donor < D` (§6.3).

### 3.3. Закрытый сплит `holdout3` UEA (6 наборов)

Все 6 наборов не использовались ранее, не имеют близнецов в `Public` и удовлетворяют `N >= 234`, `T >= 36`:

| # | Датасет | `N` | `T` | `D` | `K` | `Type` | OOD-донор (`DONORS_UEA_HOLDOUT3`) |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `Epilepsy` | 275 | 207 | 3 | 4 | `HAR` | `Blink` (`D=4, EEG`) |
| 2 | `ERing` | 300 | 65 | 4 | 6 | `HAR` | `Blink` (`D=4, EEG`) |
| 3 | `LSST` | 4925 | 36 | 6 | 14 | `OTHER` | `MotionSenseHAR` (`D=12, HAR`) |
| 4 | `HandMovementDirection` | 234 | 400 | 10 | 4 | `EEG` | `MotionSenseHAR` (`D=12, HAR`) |
| 5 | `FingerMovements` | 416 | 50 | 28 | 2 | `EEG` | `MindReading` (`D=204, MEG`) |
| 6 | `Heartbeat` | 409 | 405 | 61 | 2 | `AUDIO` | `MindReading` (`D=204, MEG`) |

---

## 4. Репрезентативный срез UCR (одноканальные ряды)

Все наборы принадлежат `aeon.datasets.tsc_datasets.univariate_equal_length` (`D=1`).

### 4.1. Публичный срез UCR (`Public UCR`, 34 набора)

Охватывает `T ∈ [60, 1500]`, `K ∈ [2, 60]`, `N ∈ [60, 16637]`, включая 4 ранее виденных якоря валидации с `tsml-eval` (`ACSF1`, `OSULeaf`, `ArrowHead`, `GunPoint`), потребление, сдвиги и дисбаланс классов:

| # | Датасет | `N` | `T` | `K` | `Type` | Роль в срезе |
|---:|---|---:|---:|---:|---|---|
| 1 | `ACSF1` | 200 | 1460 | 10 | `DEVICE` | ранее виден; потребление; сверка `tsml-eval` |
| 2 | `OSULeaf` | 442 | 427 | 6 | `IMAGE` | ранее виден; сверка `tsml-eval` |
| 3 | `ArrowHead` | 211 | 251 | 3 | `IMAGE` | ранее виден; сверка `tsml-eval` |
| 4 | `GunPoint` | 200 | 150 | 2 | `HAR` | ранее виден; сверка `tsml-eval` |
| 5 | `SyntheticControl` | 600 | 60 | 6 | `SIMULATED` | нижняя граница `T=60`; фоноподобный класс `normal` |
| 6 | `ElectricDevices` | 16637 | 96 | 7 | `DEVICE` | потребление; `N > exact_max_n=10000` |
| 7 | `PowerCons` | 360 | 144 | 2 | `DEVICE` | потребление домохозяйств |
| 8 | `LargeKitchenAppliances` | 750 | 720 | 3 | `DEVICE` | суточное потребление приборов |
| 9 | `SmallKitchenAppliances` | 750 | 720 | 3 | `DEVICE` | суточное потребление приборов |
| 10 | `RefrigerationDevices` | 750 | 720 | 3 | `DEVICE` | суточное потребление приборов |
| 11 | `ScreenType` | 750 | 720 | 3 | `DEVICE` | суточное потребление приборов |
| 12 | `TwoPatterns` | 5000 | 128 | 4 | `SIMULATED` | сдвинутые события во времени |
| 13 | `CBF` | 930 | 128 | 3 | `SIMULATED` | сдвинутые события во времени |
| 14 | `ECG5000` | 5000 | 140 | 5 | `ECG` | сильный дисбаланс классов |
| 15 | `ShapesAll` | 1200 | 512 | 60 | `IMAGE` | максимум классов `K=60` |
| 16 | `FiftyWords` | 905 | 270 | 50 | `IMAGE` | много классов (`K=50`) |
| 17 | `NonInvasiveFetalECGThorax1` | 3765 | 750 | 42 | `ECG` | много классов (`K=42`) и крупный `N` |
| 18 | `Phoneme` | 2110 | 1024 | 39 | `AUDIO` | много классов (`K=39`), `T=1024` |
| 19 | `Adiac` | 781 | 176 | 37 | `IMAGE` | много классов (`K=37`) |
| 20 | `SwedishLeaf` | 1125 | 128 | 15 | `IMAGE` | средний `K=15` |
| 21 | `FaceAll` | 2250 | 131 | 14 | `IMAGE` | `K=14`, `N=2250` |
| 22 | `CricketX` | 780 | 300 | 12 | `HAR` | `HAR`, `K=12` |
| 23 | `EOGHorizontalSignal` | 724 | 1250 | 12 | `EOG` | длинный ряд `T=1250` |
| 24 | `InsectWingbeatSound` | 2200 | 256 | 11 | `AUDIO` | `AUDIO`, `K=11` *(проверено прямым `load_classification`)* |
| 25 | `Mallat` | 2400 | 1024 | 8 | `SIMULATED` | вейвлет-симуляция, `T=1024` |
| 26 | `UWaveGestureLibraryX` | 4478 | 315 | 8 | `HAR` | крупный `N`, `HAR` |
| 27 | `Plane` | 210 | 144 | 7 | `SENSOR` | контуры/сенсор, `K=7` |
| 28 | `SemgHandMovementCh2` | 900 | 1500 | 6 | `SPECTRO` | верхняя граница `T=1500` |
| 29 | `Beef` | 60 | 470 | 5 | `SPECTRO` | малый `N=60` |
| 30 | `Trace` | 200 | 275 | 4 | `SENSOR` | сдвиги переходов |
| 31 | `BME` | 180 | 128 | 3 | `SIMULATED` | малый `N`, `K=3` |
| 32 | `StarLightCurves` | 9236 | 1024 | 3 | `SENSOR` | крупный `N=9236`, `T=1024` |
| 33 | `Strawberry` | 983 | 235 | 2 | `SPECTRO` | `SPECTRO`, `K=2` |
| 34 | `Wafer` | 7164 | 152 | 2 | `SENSOR` | несбалансированный бинарный (`K=2`) |

### 4.2. Закрытый сплит `holdout3` UCR (6 наборов)

Наборы ранее не просматривались, не имеют близнецов в `Public` и донорах и охватывают 5 доменов (`T ∈ [99, 1092]`, `N ∈ [214, 4307]`, `K ∈ [2, 10]`):

| # | Датасет | `N` | `T` | `K` | `Type` |
|---:|---|---:|---:|---:|---|
| 1 | `MedicalImages` | 1141 | 99 | 10 | `IMAGE` |
| 2 | `ChlorineConcentration` | 4307 | 166 | 3 | `SIMULATED` |
| 3 | `Ham` | 214 | 431 | 2 | `SPECTRO` |
| 4 | `Fish` | 350 | 463 | 7 | `IMAGE` |
| 5 | `Earthquakes` | 461 | 512 | 2 | `SENSOR` |
| 6 | `Haptics` | 463 | 1092 | 5 | `MOTION` |

---

## 5. Протокол синтетических бенчмарков (`distfuse.datasets.synthetic`)

### 5.1. Замороженные списки seeds

```python
SYNTH_DEV_SEEDS = [202611001, 202611002, 202611003, 202611004, 202611005]       # Фазы 2–3 (dev / bench_v04)
SYNTH_HOLDOUT3_SEEDS = [202699001, 202699002, 202699003, 202699004, 202699005]  # строго только Фаза 4.1
```

### 5.2. Спецификация сценариев (на каждом из 5 seeds)

1. **Базовая линейка `benchmarks/synthetic_v04_core/` (Фаза 2.1):**
   - `HIST-1D`, `HIST-2D`, `HIST-3D`: `make_hist(D, seed)` для `D ∈ {1, 2, 3}` (20 / 100 / 500 классов, 200 / 80 / 36 объектов на класс + 800 / 800 / 2000 фона; `T=500`).
   - `D-sweep`: `make_scaling(D, scenario, seed, n_per_class=40)` для `scenario ∈ {"shared", "distractor"}` и `D ∈ {1, 2, 4, 8, 16, 32}` (20 классов × 40 + 160 фона, `N=960`).
   - `N-sweep`: `make_scaling(2, "shared", seed, n_per_class=npc)` для `npc ∈ {5, 10, 20, 40, 80, 160}` (`N ∈ {120, 240, 480, 960, 1920, 3840}`).
   - `T-sweep`: `make_scaling(2, "shared", seed, n_per_class=40, scale=4)` (`T_fine = 2000`) с агрегацией `aggregate(x, T_target)` для `T_target ∈ {125, 250, 500, 1000, 2000}`.
   - Все сценарии проверяются с фоном (`bg`) и без фона (`nobg`: фильтрация `y >= 0`).
2. **Стресс-тесты `experiments/mechanisms/stress_imbalance_and_shifts/` (Фаза 2.2, на `SYNTH_DEV_SEEDS`):**
   - **Дисбаланс размеров классов `20:1`:** 10 классов сигнала размерами `[10, 12, 16, 22, 30, 42, 60, 90, 135, 200]` (`N_sig=617`) + `20%` фона (`N_bg = round(617 * 0.20 / 0.80) = 154`, `N=771`), `D=2, T=500`.
   - **Нециклические сдвиги (без `np.roll`):** базовая форма `SHAPES[typ](variant)` генерируется на расширенном горизонте `T_ext = T + 2 * J_max` (`J_max=20`) и сдвигается на `shift ∈ [-J, +J]` при `J ∈ {0, 5, 10, 20}` честным вырезанием окна (без циклического переноса конца в начало) с шумом `noisy(..., jitter=0.0)`.
   - **Кривая деградации по доле дистракторов:** `D ∈ {8, 16}`, 20 классов × 40 + 160 фона, доля когерентных каналов ∈ `{1.00, 0.75, 0.50, 0.25, 0.125}` (остальные каналы независимы, как в `"distractor"`).

Итоги по 5 seeds публикуются как **медиана ± IQR (`Q75 - Q25`)**.

---

## 6. Формальный протокол подмешивания фона и стресс-теста масштаба

### 6.1. Определение доли фона и seeds

Для чистой сигнальной панели $(X_{\text{sig}}, y_{\text{sig}})$ с $N_{\text{sig}}$ объектами целевая доля фона задаётся в итоговой смешанной выборке:

$$f = \text{bg\_fraction} = \frac{N_{\text{bg}}}{N_{\text{sig}} + N_{\text{bg}}} \in \{0.0,\; 0.15,\; 0.30,\; 0.50\}, \qquad N_{\text{bg,target}} = \operatorname{round}\!\left(N_{\text{sig}} \cdot \frac{f}{1 - f}\right).$$

**Seeds инъекции фона и стресса масштаба:**
- **Public / dev:** `INJECTION_SEEDS_PUBLIC = [101, 202, 303]`, `SCALE_SEED_PUBLIC = 404`
- **holdout3 (только Фаза 4.1):** `INJECTION_SEEDS_HOLDOUT3 = [901, 902, 903]`, `SCALE_SEED_HOLDOUT3 = 904`

После формирования $X_{\text{bg}}$ размера $(N_{\text{bg,actual}}, T, D)$ массивы объединяются (`y_bg = -1`) и перемешиваются `np.random.default_rng(seed).permutation(N_sig + N_bg_actual)`.

### 6.2. Непересекающиеся пулы доноров (`OOD` и `singletons`)

1. **Пул UCR (`D=1`, все наборы из `univariate_equal_length`):**
   - `DONORS_UCR_PUBLIC` (12 наборов, `K = 44` класса):  
     `CinCECGTorso` (4), `FordA` (2), `FordB` (2), `HandOutlines` (2), `InlineSkate` (7), `Lightning2` (2), `Lightning7` (7), `MoteStrain` (2), `OliveOil` (4), `Rock` (4), `Symbols` (6), `Yoga` (2).
   - `SINGLETON_EXTRA_PUBLIC` (12 доп. наборов только для `Public singletons`, `+117` классов → `K_pool_1d = 161` класс):  
     `PigAirwayPressure` (52), `Crop` (24), `ProximalPhalanxTW` (6), `DistalPhalanxTW` (6), `MiddlePhalanxTW` (6), `MixedShapesSmallTrain` (5), `Worms` (5), `FaceFour` (4), `InsectEPGRegularTrain` (3), `FreezerRegularTrain` (2), `PhalangesOutlinesCorrect` (2), `SonyAIBORobotSurface1` (2).
   - `DONORS_UCR_HOLDOUT3` (12 наборов, `K = 29` классов):  
     `BeetleFly` (2), `BirdChicken` (2), `Car` (4), `Coffee` (2), `DiatomSizeReduction` (4), `ECG200` (2), `ECGFiveDays` (2), `Herring` (2), `Meat` (3), `ShapeletSim` (2), `ToeSegmentation1` (2), `TwoLeadECG` (2).
   - `SINGLETON_EXTRA_HOLDOUT3` (8 доп. наборов только для `holdout3 singletons`, `+18` классов → `K_pool_1d = 47` классов):  
     `UMD` (3), `SmoothSubspace` (3), `Computers` (2), `HouseTwenty` (2), `Wine` (2), `ToeSegmentation2` (2), `Chinatown` (2), `ItalyPowerDemand` (2).
2. **Пул UEA (`D >= 2`):**
   - **`Public UEA`:** `OOD`-донор фиксирован в таблице §3.2; для `Public UEA singletons` берётся по 1 объекту из каждого класса остальных неродственных наборов `Public UEA` (`155..190` уникальных классов).
   - **`holdout3 UEA` (`DONORS_UEA_HOLDOUT3`, 5 наборов из `tsc_zenodo` вне `UEA 30` / `UCR 128`, `18` классов):**  
     `Blink` (`N=950, T=510, D=4, K=2, EEG`), `MotionSenseHAR` (`N=361, T=200, D=12, K=6, HAR`), `MindReading` (`N=1380, T=200, D=204, K=5, MEG`), `CounterMovementJump` (`N=598, T=4250, D=3, K=3, HAR`), `EyesOpenShut` (`N=98, T=128, D=14, K=2, EEG`).

### 6.3. Алгоритмы трёх типов фона

1. **`ood` (Out-of-Distribution):**
   - Для UEA берётся назначенный набор-донор; для UCR — объединённый пул `DONORS_UCR_*`. С помощью `rng = np.random.default_rng(seed)` выбираются $N_{\text{bg}}$ объектов (без возвращения при $N_{\text{bg}} \le N_{\text{donor}}$, иначе с возвращением).
   - **Длина (`T_donor -> T`):** линейная интерполяция каждого канала `np.interp(np.linspace(0, T_donor - 1, T), np.arange(T_donor), x_ch)`.
   - **Каналы (`D_donor -> D`):** при $D_{\text{donor}} \ge D$ выбираются $D$ различных каналов без возвращения; при $D_{\text{donor}} < D$ каждый из $D$ каналов берётся из независимого случайно выбранного объекта/канала пула (копирование одного вектора в несколько каналов объекта запрещено).
   - **По-канальное согласование z-нормы:** для каждого фонового объекта $i$ случайно выбирается опорный сигнал $j_i \in \{0, \dots, N_{\text{sig}}-1\}$ и каждый канал $d$ приводится к $\mu_{j_i, d}$ и $\sigma_{j_i, d}$ (при $\sigma_{j_i, d} < 10^{-8}$ берётся медиана $\sigma$ по каналу $d$ в $X_{\text{sig}}$):
     $$x_{\text{bg}}[i, :, d] = \frac{x_{\text{raw}}[i, :, d] - \bar{x}_{\text{raw}}[i, d]}{\max(s_{\text{raw}}[i, d], 10^{-8})} \cdot \sigma_{j_i, d} + \mu_{j_i, d}.$$
2. **`iaaft` (Iterative Amplitude Adjusted Fourier Transform, Schreiber & Schmitz 1996):**
   - Для каждого фонового объекта $i$ случайно выбирается опорный сигнал $i_{\text{ref}}$ из $X_{\text{sig}}$, и для каждого канала $d$ независимо строится IAAFT-суррогат с **`max_iter = 100`** и **`tol = 1e-6`**:
     - фиксируются $s_{\text{sorted}} = \operatorname{sort}(s)$ и целевой спектр амплитуд $A = |\operatorname{rfft}(s)|$; старт $x^{(0)} = \text{rng.permutation}(s)$;
     - на шаге $m = 1 \dots 100$: (a) $Y = \operatorname{rfft}(x^{(m-1)})$, $y_{\text{spec}} = \operatorname{irfft}(A \cdot Y / \max(|Y|, 10^{-12}),\, n=T)$ (с сохранением знака DC/Nyquist); (b) подстановка $s_{\text{sorted}}$ по рангам $y_{\text{spec}}$ (`mergesort`); (c) остановка при $\frac{\|x^{(m)} - x^{(m-1)}\|_2}{\|x^{(m-1)}\|_2 + 10^{-12}} < 10^{-6}$.
3. **`singletons` (одиночки без двойников):**
   - **Инвариант `<= 1` объекта на `(dataset, class)`:** ни один донорный класс не повторяется.
   - Для UCR берётся $N_{\text{bg,actual}} = \min(N_{\text{bg,target}}, K_{\text{pool,1d}})$ одиночек из пула сплита с ресемплингом к $T$ и согласованием z-нормы.
   - Для UEA: уровень 1 — до 1 объекта на `(dataset, class)` из многомерного пула сплита; уровень 2 (если не хватает до $N_{\text{bg,target}}$) — добор $D$-канальных кортежей из 1D-пула сплита с уникальным `(dataset, class)` на 0-м канале.
   - При нехватке уникальных классов число одиночек ограничивается сверху `K_pool_eff` (дублирование класса запрещено), а в отчёт обязательно пишутся оба поля: `bg_fraction_target` и `bg_fraction_actual = N_bg_actual / (N_sig + N_bg_actual)`.

### 6.4. Стресс-тест масштаба (`scale_stress`)

Для каждого объекта $i$ независимо генерируется $u_i \sim \mathrm{Uniform}(-2, 2)$ (`rng = np.random.default_rng(scale_seed)`, `404` для `Public`, `904` для `holdout3`), и все каналы/отсчёты объекта домножаются на $10^{u_i} \in [10^{-2}, 10^{2}]$ в `float64` с приведением обратно к `float32`.

---

## 7. Метрики, режимы бейзлайнов, таймауты и схема артефактов

### 7.1. Единый набор метрик

Реализация — `distfuse.metrics.evaluate(y, labels)` над трёхзначными метками (`k >= 0` — класс, `-1` — фон, `-2` — воздержание; при полном разбиении все метки `>= 0`):

| Поле | Определение | Назначение |
|---|---|---|
| `ari_all` | `distfuse.metrics.ari_all` | **Главная метрика при наличии фона:** каждый `y < 0` и `labels < 0` синглтонизируется; слияние фона в один кластер штрафуется |
| `ari_strict` | `distfuse.metrics.ari_strict` | **Главная метрика без фона:** классический ARI, где все `labels < 0` (и `y < 0`) объединены в `-1` |
| `ari_signal` | `distfuse.metrics.ari_signal` | ARI только на истинных сигналах (`y >= 0`, `labels < 0` синглтонизируются); `null` без фона |
| `pair_f1` | `distfuse.metrics.pair_f1` | Попарный F1 по всем объектам (неназначенные не образуют пар, фон в классе даёт FP-пары) |
| `coverage` | `mean(labels[y >= 0] >= 0)` | Доля истинных сигналов, отнесённых к кластерам `k >= 0` |
| `background_f1` | `distfuse.metrics.background_f1` | F1 меток `-1` против `y < 0` (`-2` не считается заявлением о фоне); `null` без фона |
| `background_leak` | `mean(labels[y < 0] >= 0)` | Доля истинного фона, ошибочно попавшего в `labels >= 0`; `null` без фона |
| `abstain_share` | `mean(labels == -2)` | Доля объектов с воздержанием `-2` |
| `n_clusters` | `|{k >= 0 in labels}|` | Число непустых найденных кластеров |
| `outlier_f_star` | `arXiv:2602.14855` | Внешняя мера сравнения разбиений с выбросами (*A Pragmatic Method for Comparing Clusterings with Overlaps and Outliers*; фиксируется в `benchmarks/common/stats.py` в задаче `1.5`) |
| `runtime_sec` | `time.perf_counter()` | Полное настенное время метода (матрицы + калибровка + кластеризация) |
| `peak_ram_mb` | RSS high-water mark (`psutil` / `ru_maxrss` в изолированном подпроцессе) | Пиковая RAM процесса в МБ |

*(Опционально в `metrics.json` может также сохраняться `background_share = mean(labels == -1)`.)*

### 7.2. Симметричный протокол бейзлайнов (`unknown_k` vs `oracle_k`)

1. **`mode = "unknown_k"` (основной честный режим без меток):**
   - `DistLagFuse`, `DistLabelLagFuse`, `catch22 + HDBSCAN/PLSCAN`, `Scattering + PLSCAN`, `SNF`, `kNN + Leiden` работают без знания $K$ (`noise="background"` при фоне, `noise="assign"` на чистых наборах).
   - Партиционные бейзлайны выбирают число кластеров по внутреннему силуэту в своей метрике (при равенстве — меньшее $k$):
     - для `kmeans_znorm`, `kmedoids_dtw`, `kmedoids_msm` (где матрица расстояний считается один раз) — полная сетка $k \in [2,\; \min(30,\; \max(2,\; \lfloor N / 5 \rfloor))]$;
     - для тяжёлых итеративных shape-методов `kshape` и `kasba` — фиксированная 8-точечная логарифмическая сетка $k \in \{2, 3, 5, 8, 12, 18, 25, 30\} \cap [2, \lfloor N / 5 \rfloor]$ (а на мульти-seed прогонах с подмешанным фоном `3.2`/`3.3` — канонический seed `101` при 3 seeds `[101, 202, 303]` для всех остальных методов).
2. **`mode = "oracle_k"` (оценка потолка при известном $K_{\text{true}}$):**
   - Партиционным бейзлайнам передаётся $k = K_{\text{true}}$ (только сигнальных классов). Результаты `oracle_k` публикуются в отдельных блоках/таблицах и не смешиваются с `unknown_k` в одном ранжировании на CD-диаграмме.

### 7.3. Железо, однопоточность BLAS и политика таймаутов (`600` с → `7 200` с)

- **Железо рабочей станции:** `AMD Ryzen 7 7700` (`8` физических ядер / `16` потоков SMT), `30 GiB RAM` (+ `59 GiB` swap), NVMe (`/home`); `NVIDIA GeForce RTX 3090 (24 GiB)` не задействуется в однопоточных CPU-фазах 1–4. Лимит Прохода 2 в `7 200` с (2 ч) скорректирован в ходе прогона относительно первоначальных `20 000` с исходя из вычислительного бюджета 8-ядерной рабочей станции (не позиционируется как общепринятый стандарт литературы); в сводках и CD-диаграммах публикуются как `n_completed / n_total`, так и сопоставление на совпадающем пересечении завершившихся задач.
- Каждый прогон выполняется в изолированном процессе/подпроцессе при `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` и `threadpoolctl.threadpool_limits(1)`. Внешняя параллелизация по независимым парам `(dataset, seed)` допускается с фиксацией `outer_workers` в метаданных.
- **Двухступенчатая политика таймаутов (полнота собираемости результатов):**
  1. **Проход 1 (быстрая отсечка):** `timeout_sec = 600.0`, чтобы быстрые и средние прогоны не блокировались тяжёлыми бейзлайнами (`kshape`/`kasba`/`kmedoids_*`).
  2. **Проход 2 (обязательный догон таймаутов):** все записи со `status="timeout"` перезапускаются с единым расширенным лимитом **`timeout_sec = 7200.0`** (`7 200` с / 2 часа, `rerun_errors=True` в `benchmarks/common/runner.py`, без пересчёта уже завершённых `status="ok"`), чтобы получить фактические метрики качества и точное `runtime_sec` (факт превышения `600` с виден по `runtime_sec > 600.0` без дыр `NaN` в таблицах).
  - **Симметричная нормализация агрегации (`apply_timeout_cap(..., 7200.0)`):** сырые файлы кэша на диске никогда не удаляются, а при формировании итоговых артефактов (`results/metrics.json`, `results/summary.csv`) любая запись с `runtime_sec > 7200.0` (включая более ранние прогоны с лимитом `20 000` с) приводится к единому 2-часовому бюджету (`status="timeout"`, `runtime_sec=7200.0`, `error_message="Timeout > 7200s"`, метрики качества `null`/`NaN`), чтобы все методы и бенчмарки сравнивались строго симметрично на одном 2-часовом одноядерном бюджете.
  - Превышение `7 200` с, аппаратный OOM или ошибка фиксируются явно (`status="timeout"`, `runtime_sec=7200.0`, `error_message="Timeout > 7200s"`, метрики качества `null`/`NaN`; аналогично `"oom"` / `"error"`). В сводках и CD-диаграммах всегда указывается `n_completed / n_total` и число прогонов с `runtime_sec > 600`.

### 7.4. Единая схема артефактов (`results/metrics.json` и `results/summary.csv`)

#### `results/metrics.json`

```json
{
  "schema_version": "1.0",
  "protocol_version": "1.0-freeze",
  "benchmark_id": "uea_with_background",
  "split": "public",
  "distfuse_version": "0.4.1",
  "git_commit": "abcdef1",
  "created_at_utc": "2026-11-22T12:00:00Z",
  "env": {
    "python": "3.13.3",
    "scikit_learn": "1.8.0",
    "blas_threads": 1,
    "outer_workers": 1,
    "timeout_sec": 600.0
  },
  "records": [
    {
      "dataset_id": "BasicMotions",
      "split": "public",
      "n_sig": 80,
      "n_bg_target": 34,
      "n_bg_actual": 34,
      "n_total": 114,
      "length": 100,
      "n_channels": 6,
      "n_classes_true": 4,
      "bg_type": "ood",
      "bg_fraction_target": 0.30,
      "bg_fraction_actual": 0.298246,
      "scale_stress": false,
      "seed": 101,
      "method_id": "distlagfuse_plscan_dist_lr",
      "mode": "unknown_k",
      "noise_mode": "background",
      "status": "ok",
      "error_message": null,
      "metrics": {
        "ari_all": 0.9124,
        "ari_strict": 0.8950,
        "ari_signal": 0.9410,
        "pair_f1": 0.9231,
        "coverage": 0.9625,
        "background_f1": 0.9254,
        "background_leak": 0.0588,
        "abstain_share": 0.0263,
        "background_share": 0.2895,
        "n_clusters": 4,
        "outlier_f_star": 0.9012,
        "runtime_sec": 1.42,
        "peak_ram_mb": 148.5
      }
    }
  ],
  "aggregates": [
    {
      "group_by": {
        "method_id": "distlagfuse_plscan_dist_lr",
        "mode": "unknown_k",
        "bg_type": "ood",
        "bg_fraction_target": 0.30
      },
      "n_total_runs": 42,
      "n_completed": 42,
      "n_timeout": 0,
      "n_error": 0,
      "ari_all_median": 0.0,
      "ari_all_iqr": 0.0
    }
  ]
}
```

**Допустимые перечисления (enum) схемы:**
- `split`: `"dev"`, `"public"`, `"holdout3"`
- `bg_type`: `"none"`, `"ood"`, `"iaaft"`, `"singletons"`
- `mode`: `"unknown_k"`, `"oracle_k"`
- `noise_mode`: `"background"`, `"assign"`, `"none"`
- `status`: `"ok"`, `"timeout"`, `"oom"`, `"error"`, `"unavailable"`
- При `status != "ok"` все численные поля `metrics` (кроме `runtime_sec`, равного `600.0` при таймауте) обязаны быть `null`.

#### `results/summary.csv`

UTF-8 CSV (`,` / `.`, пустая строка/`NaN` для `null`), одна строка на запись `records`, **фиксированный порядок колонок**:

```csv
benchmark_id,split,dataset_id,n_sig,n_bg_actual,n_total,length,n_channels,n_classes_true,bg_type,bg_fraction_target,bg_fraction_actual,scale_stress,seed,method_id,mode,noise_mode,status,ari_all,ari_strict,ari_signal,pair_f1,coverage,background_f1,background_leak,abstain_share,n_clusters,outlier_f_star,runtime_sec,peak_ram_mb
```

Все числа в `README.md` и `paper/` обязаны извлекаться программно из `results/metrics.json` / `results/summary.csv` и совпадать с выводом `demo.ipynb`.
