# Литература и проверенные реализации

Аудит 2026-12-08. Это не заявление о новизне или exhaustive systematic review.
Ревизии и SHA256 прочитанных baseline files: [source_audit.json](source_audit.json).
Сначала изучены исходники, затем написаны независимые формулы; чужой код не
используется как непрозрачный oracle и не вендорится.

| Источник | Объект / пространство / supervision | Обучение и контроли | Использование и граница |
| --- | --- | --- | --- |
| [Анашин, The p-adic Ergodic Theory — and applications](https://home.mis.u-picardie.fr/~leve/ejc2011/PDF_EJC2011/cours_Anashin.pdf); [Анашин–Хренников, Applied Algebraic Dynamics, гл. 3](https://www.degruyterbrill.com/document/doi/10.1515/9783110203011.1.48/html) | Z_p, редукции, шары и p-адическая динамика | Математический источник, не NLP probe | Уточнена библиография: указанное в ТЗ название встречается как курс/лекции, не приписываем ему непроверенные главы другой монографии. Нет claim о T-функции R^d→Z/p^L. |
| [Kozyrev, 2000/2001](https://arxiv.org/abs/math-ph/0012019) | p-adic spectral/wavelet analysis | Аналитическая теория | Контекст B-Op; не аргумент о синтаксической структуре Transformer. |
| [Martins, Learning with the p-adics, v1 2025](https://arxiv.org/html/2512.22692v1) | p-adic classification/regression и representations семантических сетей | p-adic модели и теоретические конструкции | Близкая prior art; здесь frozen REAL input и discrete probabilistic address output. Само древовидное кодирование/обучаемая иерархия не новы. |
| [Roberts, 2015](https://ufal.mff.cuni.cz/pbml/103/art-roberts.pdf) | Синтаксические phrase-structure hierarchy / ultrametric | Иерархическое описание | Не отождествлять dependency graph path с ultrametric. |
| [Hewitt–Manning, NAACL 2019](https://aclanthology.org/N19-1419/); [код](https://github.com/john-hewitt/structural-probes) | Frozen word states / squared Euclidean / dependency path и depth | Linear PSD projection, L1 distance/depth loss | `ad37b024…`, Apache-2.0. Сверены probe.py/loss.py и reporter.py: gold и predicted MST, пунктуация исключается. Здесь UD UPOS policy, не original PTB XPOS policy; macro и micro UUAS различаются. |
| [Hewitt–Liang, EMNLP 2019](https://aclanthology.org/D19-1275/) | Selectivity и memorization / реальные states | Control tasks с word-type-consistent labels | У нас фиксированный train-vocab address map и явный OOV; это distance-task adaptation, не исходная token classification selectivity. |
| [Voita–Titov, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.14/); [код](https://github.com/lena-voita/description-length-probing) | Information-theoretic model complexity | Online/variational MDL | Repo `2696af04…`; изучен как ориентир. MDL не реализован; число параметров не заменяет MDL. |
| [Pimentel et al., ACL 2020](https://aclanthology.org/2020.acl-main.420/) | Information-theoretic interpretation of probing | Контроль сложности/декодируемости | Не интерпретировать quality как доказательство внутренних вычислений модели. |
| [Chen et al., ICLR 2021 / PoincareProbe](https://github.com/FranxYao/PoincareProbe) | Frozen BERT / hyperbolic syntax probes | Expmap, Möbius projection, Poincare distance/depth | `1a088d67…`, hyper.py прочитан. Root license не найден (license API 404): нет копирования/импорта. Собственная curvature -1 формула с matched parameter budget, SAME cophenetic objective; paper scores не воспроизведены. |
| [Diego-Simón et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/be36e50757bf9cd280aa74f89a7d1c23-Abstract-Conference.html) | Polar syntax representation: distance/depth/direction | Направленные и типизированные связи | Polar обязателен при directed/labeled claims; здесь UAS/LAS нет и Polar не реализован. |
| [Diego-Simón et al., COLM 2025](https://arxiv.org/abs/2508.03211) | LLM syntax probing / controlled stimuli | Linear-distance bias, deep structures/interference | Реализованы near/far/depth strata; полный воспроизводимый controlled-stimuli benchmark остаётся отдельной задачей. |
| [Marro, *SEM 2026](https://aclanthology.org/2026.starsem-conference.13/) | Critical review of compositional-semantic probing | Различение lexical/compositional claims | Синтаксический probe не подтверждает композиционную семантику. |

## Что не является самостоятельным преимуществом

Regular p-ary hierarchy и адреса в Z/p^L — две записи одной геометрии. Ordinary
tree control имеет **те же** probabilities, expected objective и параметры.
Его совпадение с p-adic probe проверено executable integration test. Из этого
эксперимента нельзя получить отдельный claim об арифметическом ускорении Qwen.

Exact expectation — конечная сумма по условно независимым categorical digits,
не p-adic derivative. Вывод находится в математической документации и проверен
независимым exhaustive/Fraction oracle; заявлений об оригинальности вывода нет.

## Воспроизводимый аудит

```bash
python scripts/audit_sources.py --output results/source_audit_recheck.json
```

Это opt-in сеть и проверка фиксированных текстов исходников, не запуск baseline.
Исходный PoincareProbe не включается в зависимость из-за невыясненной лицензии.
Numerical parity с полным upstream training stack не заявляется.
