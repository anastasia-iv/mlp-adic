# Протокол первого эксперимента

## Порядок запуска

```bash
python scripts/run_math_tests.py
PYTHONPATH=src python -m padic_nn.experiments.math_oracles
PYTHONPATH=src python -m padic_nn.experiments.architecture_compare --config configs/experiment_polynomial.yaml
PYTHONPATH=src python -m padic_nn.experiments.architecture_compare --config configs/experiment_product.yaml
PYTHONPATH=src python -m padic_nn.experiments.sequence_pilot
PYTHONPATH=src python -m padic_nn.experiments.tabular_pilot
python scripts/probe_runtime.py
```

`scripts/run_architecture_sweep.py` выполняет suite перед сравнением. Вся сетка
ограничена маленькими CPU-моделями. Большой Cartesian sweep из ТЗ не запускается.
JSON-синтаксис конфигов является подмножеством YAML 1.2; PyYAML не требуется.
Для float controls требуется PyTorch, для фигур — Matplotlib.

## Данные и выбор модели

Данные целиком синтетические, с точными формулами `1+3x+2x²`, `xy+z`,
`su+1`; `floor(x/p)` служит несовместимым контролем. В пределах run входные
значения разбиваются без пересечений в отношении примерно 1/2,1/4,1/4.
Manifest содержит конкретные входы, seed, кольцо и hash. Модели используют
одни и те же разбиения для заданного seed. Validation и test вычисляются
после обучения; по test гиперпараметры и checkpoint не выбираются.

Сохраняется лучший **training** checkpoint. Уменьшение precision использует
те же параметры modulo p^k. Увеличение precision делает явно обозначенный
lift параметров; новые цифры не считаются обученными.

## Loss и ресурсы

В native обучении целевая функция — средняя по уровням доля несовпадений
всего выходного вектора. Все веса `w_k=1/L`. Норма и валюация невязки,
per-coordinate и joint accuracy публикуются отдельно. Эти метрики
вещественны, но арифметика модели целочисленна.

Основные поиски получают **192 полных forward evaluations на train**.
Перебор используется только на `2^3=8` и `2^9=512` tiny-конфигурациях.
Повторная оценка того же параметра тоже расходует бюджет: скрытого cache нет.
Partial evaluations не используются. Финальные отчётные проходы, timing и
noise probes регистрируются отдельно и не изменяют выбранный checkpoint.

Float controls работают на исходных остатках или тех же p-ичных цифрах;
выход — real CE по цифрам. Их hidden width выбирается по ближайшему числу
параметров к M2, фактические размеры публикуются. Каждый получает 192 full
training forwards **и 192 backwards**, поэтому одинаковое число forwards
не означает одинаковые FLOPs или wall-time. Три алгоритма native search
также сравниваются по времени. Точный compute matching и энергия пока не
установлены. Крупной float head за native backbone в данном сравнении нет.

Текущая native реализация — Python bigint reference и отдельно PyTorch
int64 tensors. Они различаются стоимостью. Inference throughput в native
пилоте включает сборку маленькой модели из параметров на каждый проход.
Плотно упакованный размер весов — только теоретическая нижняя граница,
не потребление Python-процесса. Метрики GPU VRAM и энергии не выдумываются.

## Статистика

Публикуются **все** seeds и все методы. Сводка использует среднее и
двусторонний 95% Student-t интервал для трёх seed-runs (`df=2`,
`t_0.975=4.3026527299`). Интервал намеренно не обрезается до `[0,1]`;
при трёх runs это описательная и очень неопределённая оценка, включающая
вариацию разбиения и инициализации, а не убедительный significance test.
Для другого числа seeds интервал не вычисляется с выдуманным коэффициентом.
Нормальность seed scores не установлена: покрытие 95% здесь номинальное.
Нулевая выборочная дисперсия трёх scores не доказывает отсутствия неопределённости.

## Stage C: Iris

Исходный `datasets/iris/iris.data` загружен из официального UCI с лицензией
CC BY 4.0, без исправления исторических записей. Каждый seed задаёт
стратифицированные row-disjoint splits 90/30/30. Minmax оценивается только
по train, затем применяется clipping и round-half-up quantization.
Manifest хранит row indices, границы encoder и SHA файла. Повторяющиеся
feature vectors исходного набора могут оказаться в разных splits.

Native M0/M1/M2 выдают один вычет, обучаемый native level loss к коду класса.
Внешний fixed decoder выбирает ближайший class code по **вещественной**
p-adic distance, с явным tie-break по исходному class index. Это гибридная
классификационная pipeline, а не p-adic argmax. Крупной float head нет.
Контроли: real MLP на исходных нормализованных и на тех же квантованных
признаках, digit MLP, real gated network. Непадический control переставляет
цифры входных остатков; отдельная абляция переставляет адреса классов.
Каждый seed/method получает 192 train forwards, real controls также 192
backwards. Цели native loss и CE различаются; полное compute/objective
matching не установлено. Test не используется для подбора конфигурации.

## Артефакты и продолжение

Каждый run содержит config, git commit и dirty-state, hashes исходников,
environment, dataset manifest, все objective evaluations, итоговые метрики,
checkpoint и checksums. Поэтому незакоммиченный run не приписывается одному
только SHA исходного README. Статистические параметры воспроизводимы;
wall-clock закономерно отличается между запусками.

`Trainer.save/load` хранит RNG state, текущую и лучшую точку, внутреннюю
очередь beam, полную историю и hash train data. `fit(..., budget=B)` после
загрузки продолжает до **совокупного**, а не дополнительного бюджета B.
Тест сравнивает все предложения и RNG с непрерывным запуском, включая
остановку внутри beam-очереди. Несовпадение модели/кольца/данных вызывает ошибку.
