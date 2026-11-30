# Отчёт первого эксперимента D

Автоматически сформирован из сохранённых metrics; строки отдельных seeds доступны в исходных runs.

## Источники результатов

- [20261130_024721_488710_architecture_compare](../results/20261130_024721_488710_architecture_compare/final_metrics.json), исходный commit `c7918cce060af79ea0d644a21b99646ed093596f`; дополнительные hashes в source manifest.
- [20261130_025835_017462_architecture_compare](../results/20261130_025835_017462_architecture_compare/final_metrics.json), исходный commit `203a82eed9522bf58313c8b6cd136c7fb6681602`; дополнительные hashes в source manifest.
- [20261130_024723_064864_math_oracles](../results/20261130_024723_064864_math_oracles/final_metrics.json), исходный commit `c7918cce060af79ea0d644a21b99646ed093596f`; дополнительные hashes в source manifest.
- [20261130_024721_474221_modular_sequence](../results/20261130_024721_474221_modular_sequence/final_metrics.json), исходный commit `c7918cce060af79ea0d644a21b99646ed093596f`; дополнительные hashes в source manifest.
- [20261130_025923_700907_runtime_probe](../results/20261130_025923_700907_runtime_probe/final_metrics.json), исходный commit `203a82eed9522bf58313c8b6cd136c7fb6681602`; дополнительные hashes в source manifest.
- [20261130_025835_020547_iris_tabular](../results/20261130_025835_020547_iris_tabular/final_metrics.json), исходный commit `203a82eed9522bf58313c8b6cd136c7fb6681602`; дополнительные hashes в source manifest.

Математический suite: 33 tests, failures=0, errors=0, skipped=2. Результат: `True`.

## Строгая representability-проверка

M1 содержит только 8 из 16 Boolean truth tables на двух входах; M3 покрывает 16.
Минимальная доля ошибок M1 на AND: 1/4; M2 вручную реализует AND/NAND/XOR точно.

| Exhaustive fitting | Full forwards | Минимальный loss AND |
| --- | ---: | ---: |
| affine | 8 | 0.250 |
| scalar | 512 | 0.250 |
| bilinear | 512 | 0.000 |

## Фиксированный бюджет: held-out exact accuracy

Ниже заранее выбранный coordinate search и real controls. Random/beam результаты целиком сохранены в ссылках выше; выбор лучшего по test не производится.
Среднее по seeds 11,29,47; 95% Student-t CI с df=2 не обрезается. CI описательный, при трёх runs выводы очень неопределённы.

Нормальность seed scores не установлена; номинальный CI не является биномиальным интервалом по тестовым объектам. Совпавшие три scores и нулевая sample variance не доказывают отсутствие неопределённости.

| Task | p,L | Family | Optimizer | Mean accuracy | 95% CI |
| --- | --- | --- | --- | ---: | --- |
| polynomial | 2,4 | affine | coordinate_digit | 0.000 | [0.000, 0.000] |
| polynomial | 2,4 | float_digits | real_Adam | 0.083 | [-0.275, 0.442] |
| polynomial | 2,4 | float_gated | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 2,4 | float_raw | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 2,4 | gated | coordinate_digit | 0.667 | [-0.768, 2.101] |
| polynomial | 2,4 | polynomial | coordinate_digit | 0.167 | [-0.550, 0.884] |
| polynomial | 2,4 | scalar | coordinate_digit | 0.000 | [0.000, 0.000] |
| polynomial | 3,3 | affine | coordinate_digit | 0.042 | [-0.138, 0.221] |
| polynomial | 3,3 | float_digits | real_Adam | 0.250 | [-0.288, 0.788] |
| polynomial | 3,3 | float_gated | real_Adam | 0.042 | [-0.138, 0.221] |
| polynomial | 3,3 | float_raw | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 3,3 | gated | coordinate_digit | 0.042 | [-0.138, 0.221] |
| polynomial | 3,3 | polynomial | coordinate_digit | 0.208 | [-0.688, 1.105] |
| polynomial | 3,3 | scalar | coordinate_digit | 0.167 | [-0.550, 0.884] |
| polynomial | 5,2 | affine | coordinate_digit | 0.000 | [0.000, 0.000] |
| polynomial | 5,2 | float_digits | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 5,2 | float_gated | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 5,2 | float_raw | real_Adam | 0.000 | [0.000, 0.000] |
| polynomial | 5,2 | gated | coordinate_digit | 0.143 | [-0.472, 0.758] |
| polynomial | 5,2 | polynomial | coordinate_digit | 0.000 | [0.000, 0.000] |
| polynomial | 5,2 | scalar | coordinate_digit | 0.048 | [-0.157, 0.253] |
| right_shift | 2,4 | affine | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 2,4 | float_digits | real_Adam | 0.250 | [-0.371, 0.871] |
| right_shift | 2,4 | float_gated | real_Adam | 0.083 | [-0.275, 0.442] |
| right_shift | 2,4 | float_raw | real_Adam | 0.167 | [-0.192, 0.525] |
| right_shift | 2,4 | gated | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 2,4 | polynomial | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 2,4 | scalar | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 3,3 | affine | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 3,3 | float_digits | real_Adam | 0.333 | [-0.141, 0.808] |
| right_shift | 3,3 | float_gated | real_Adam | 0.208 | [0.029, 0.388] |
| right_shift | 3,3 | float_raw | real_Adam | 0.208 | [0.029, 0.388] |
| right_shift | 3,3 | gated | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 3,3 | polynomial | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 3,3 | scalar | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 5,2 | affine | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 5,2 | float_digits | real_Adam | 0.381 | [-0.963, 1.724] |
| right_shift | 5,2 | float_gated | real_Adam | 0.524 | [-0.215, 1.263] |
| right_shift | 5,2 | float_raw | real_Adam | 0.524 | [-0.018, 1.066] |
| right_shift | 5,2 | gated | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 5,2 | polynomial | coordinate_digit | 0.000 | [0.000, 0.000] |
| right_shift | 5,2 | scalar | coordinate_digit | 0.000 | [0.000, 0.000] |
| product | 2,3 | affine | coordinate_digit | 0.181 | [0.061, 0.300] |
| product | 2,3 | bilinear | coordinate_digit | 0.194 | [0.135, 0.254] |
| product | 2,3 | gated | coordinate_digit | 0.222 | [0.162, 0.282] |
| product | 2,3 | polynomial | coordinate_digit | 0.194 | [0.075, 0.314] |
| product | 2,3 | scalar | coordinate_digit | 0.139 | [-0.077, 0.354] |
| product | 3,2 | affine | coordinate_digit | 0.250 | [0.146, 0.354] |
| product | 3,2 | bilinear | coordinate_digit | 0.486 | [-0.630, 1.603] |
| product | 3,2 | gated | coordinate_digit | 0.250 | [-0.061, 0.561] |
| product | 3,2 | polynomial | coordinate_digit | 0.139 | [0.019, 0.258] |
| product | 3,2 | scalar | coordinate_digit | 0.056 | [-0.004, 0.115] |
| product | 5,2 | affine | coordinate_digit | 0.069 | [-0.050, 0.189] |
| product | 5,2 | bilinear | coordinate_digit | 0.069 | [0.010, 0.129] |
| product | 5,2 | gated | coordinate_digit | 0.042 | [0.042, 0.042] |
| product | 5,2 | polynomial | coordinate_digit | 0.042 | [-0.062, 0.145] |
| product | 5,2 | scalar | coordinate_digit | 0.028 | [-0.032, 0.088] |

## Согласованность и стоимость

В 261 native runs суммарно 0 нарушений commutation / сохранения шумового префикса.
В architecture comparisons выполнено 60480 полных training forwards;
real controls дополнительно выполнили 10368 backwards. Числа не являются FLOPs matching.
Проверка higher precision использует явный zero-digit lift; старшие цифры не объявляются восстановленными.

CPU runtime probe одинакового gated-графа: exact int64 / real float32 median forward = **8.95x**.
Сработал порог >10x: `False`. Это стоимость с проверками, без quality comparison; GPU не измерялся.

## Модульная последовательность

Target `s_(t+1)=s_t*u_t+1 mod 16`, 12 шагов, 16 траекторий на seed. One-step inputs disjoint; rollout может посещать обучающие переходы.

| Family | Mean one-step exact | Mean trajectory maximum p-adic norm |
| --- | ---: | ---: |
| affine | 0.111 | 0.969 |
| bilinear | 0.250 | 0.708 |
| gated | 0.111 | 0.979 |
| scalar | 0.167 | 1.000 |

## Реальные данные: UCI Iris

90/30/30 row-disjoint stratified split; train-only minmax и quantization. Native models обучаются на level mismatch к коду класса; фиксированный внешний decoder выбирает ближайший код по вещественной p-adic distance. Float controls используют CE, поэтому цели обучения отличаются.

| Family | Input variant | Class codes | Mean test accuracy | Mean macro F1 |
| --- | --- | --- | ---: | ---: |
| affine | identity | [0, 1, 2] | 0.367 | 0.354 |
| affine | identity | [2, 0, 1] | 0.300 | 0.279 |
| float_digits | digits | n/a | 0.978 | 0.978 |
| float_gated | gated | n/a | 0.967 | 0.966 |
| float_quantized | quantized | n/a | 0.978 | 0.978 |
| float_raw | raw | n/a | 0.967 | 0.966 |
| gated | identity | [0, 1, 2] | 0.322 | 0.223 |
| gated | identity | [2, 0, 1] | 0.289 | 0.251 |
| gated | reverse_digits | [0, 1, 2] | 0.500 | 0.452 |
| gated | reverse_digits | [2, 0, 1] | 0.633 | 0.555 |
| scalar | identity | [0, 1, 2] | 0.367 | 0.310 |
| scalar | identity | [2, 0, 1] | 0.389 | 0.326 |

При исходной кодировке M2 даёт 0.289–0.322 accuracy, real controls — 0.967–0.978. Это отрицательный результат для данной фиксированной постановки, с учётом различий loss и optimizer.

Перестановка class codes и reverse-digits control проверяют зависимость результата от искусственной адресации. Reverse digits — несовместимое преобразование исходных остатков; этот control не называется совместимой native сетью как функция исходных остатков.

## Интерпретация и go/no-go

Архитектурный барьер M1 и выход через bilinear gates подтверждены конструкцией и exhaustive fitting.
Пилот не устанавливает общего преимущества M2. Ошибка обучаемой сети отражает одновременно архитектуру, ограниченный поиск и размер выборки; даже polynomial baseline может недообучаться.
Несовместимый right shift должен оставаться отрицательным контролем. Нулевое число нарушений совместимости — ожидаемое свойство формул, а не доказательство практического выигрыша.
**LLM go/no-go: no-go для масштабного обучения.** Следующая содержательная стадия требует более сильного воспроизводимого сигнала и сопоставления вычислительной стоимости.
SageMath и CUDA недоступны; соответствующие тесты пропущены. Источники и ограничения см. [литературный аудит](literature_matrix.md) и [known limitations](known_limitations.md).
