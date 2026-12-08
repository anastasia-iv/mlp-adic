# Предварительный протокол метрик

Primary dataset: отфильтрованный, document-disjoint UD English-EWT r2.19.
Это НЕ стандартный полный official split. Primary E1-A metric:
`depth_mae = mean_pairs |clip(r_pred,0,4)-clip(depth_gold,0,4)|`, затем среднее
по предложениям. Для всех p общий cap 4 и rho=1/2. Для кодов collision имеет
truncated shared depth L>=4; это НЕ утверждение, что совпавшие адреса имеют
истинную глубину L или ненулевое расстояние. Для continuous baselines depth
surrogate = log(distance)/log(rho), также clip [0,4]. Это surrogate, не доказанная
иерархия. Metric/config фиксируются ДО test.

Почему cap явный: равные адреса имеют бесконечную полную общую глубину, а разные
p/L дают разный конечный диапазон. Неявно присваивать L только digit model и
огромную глубину евклидовым нулям было бы нечестно. Общий cap не устраняет
архитектурный ceiling: отдельно обязательны distance MSE, collision rate,
representability, deeper prefix accuracy. Нельзя выбирать cap/L по test.

## E1-A

- Hard predictions — основные. Soft expected MSE и hard-minus-expected gap
  сохраняются отдельно. Это не одно и то же, что squared error of the soft mean.
- Resolved triplet agreement: на gold triples с единственной ближайшей парой
  predicted единственная ближайшая пара должна совпасть. Predicted ties не
  засчитываются. На gold stars resolved metric пропускается; сохраняются число
  stars и отдельное star agreement. Strict weak-order agreement — дополнительный
  diagnostic, а НЕ основной unfair критерий для Euclidean triangles.
- Все пары внутри предложения для distances. Triplets <=2048: все, иначе
  uniform без повторений с фиксированным seed, перечисление по IDs стабильно.
- Pairwise Spearman использует средние ранги при ties. Константная выборка даёт
  `null`, число пропущенных предложений обязательно публикуется, не заменяется 0.
- Prefix accuracy@k: сравнение r_pred>=k и gold LCA-depth>=k, отдельно для k<=L.
- Gold representability не маскирует трудные предложения. Сохраняются branching,
  deepest split; exact exhaustive hard-code minimum MSE только если q^n<=4096.
  В остальных случаях oracle metric `null`: оптимальный ceiling не вычислен.
- Near (linear distance<=3), far (>=8), deep LCA (>=3) — pair strata внутри
  sentence. Word length, dependency depth, unseen form/lemma fraction и train
  frequency сохраняются для последующей стратификации.

Наличие ограничения `n<=p^L` само по себе не доказывает exact representability.
Synthetic/UD/semantic результаты не смешиваются. Train sentence risk равновесен
по предложениям: длина не получает скрытый квадратичный вес.

## E1-B

H&M path: squared L2 projection, оригинальная sentence-normalized full-matrix
L1 = 2 sum_unordered|error|/n². Depth — отдельная модель squared norm/L1.
Validation checkpoint selection использует явно выбранный MSE; это не точная
реплика всех paper hyperparameters. MST одинаково применяется к predicted
и gold graph distances, исключая UD UPOS=PUNCT. Ties — лексикографически по
word index, без gold tie-breaking. Выводятся macro UUAS и corpus-edge micro UUAS.
Flat-pair Spearman и wordwise Spearman названы отдельно. UAS/LAS отсутствуют.
UUAS не primary p-adic metric: ultrametric ties делают MST неединственным.

## E0

Тройной дефект = largest-second-largest, охватывает все ориентации; есть
нормировка на largest distance. Euclidean distances, не `1-cosine` под именем
метрики. Single-linkage minimax ultrametric, average-linkage заранее отдельной
абляцией. Relative L2 cophenetic distortion, rank correlation и coefficient of
variation расстояний публикуются совместно. Gaussian null совпадает с train
diagonal moments до той же normalization; это не full covariance-matched null.
Row permutation геометрически инвариантна и не самостоятельное evidence H0.

## Selection, seeds и inference

1. Screening: 3 seeds, все заявленные слои, только train/validation/calibration.
2. Зафиксировать один метод/config/layer до test confirmation. CLI запрещает
   selector смешивать методы, seeds, control conditions и sample sets.
3. Confirmation: >=5 seeds одной конфигурации, фиксированные sample IDs. Тест
   отдельной командой после immutable selection, ровно один раз/checkpoint.
4. Bootstrap парной разности по документам (default) либо предложениям. Не по
   зависимым token pairs и не объявлять предложения×seeds независимыми samples.
5. Seed mean/std отдельно; CI одного seed не даёт cross-seed claim. Для семейства
   слоёв/гипотез заранее определить family и Holm correction. Utility `holm`
   предоставлена, но исследователь сам задаёт корректные p-values и family.

Процедура не умеет автоматически проверить, что человек не выбрал config после
test другого run. Необходим preregistration ledger вне кода. Нет автоматического
Go/B-Op решения из положительного CI; учитываются controls и представимость.
