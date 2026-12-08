# Данные, модели, лицензии и offline-перенос

## Зафиксированные источники

- [UD English EWT](https://universaldependencies.org/treebanks/en_ewt/),
  [репозиторий](https://github.com/UniversalDependencies/UD_English-EWT),
  релиз r2.19, `6b021622f3ab7902730f313fa5955a8b8cdd52b8`, проверен 2026-12-08.
  CC BY-SA 4.0; LICENSE.txt копируется в подготовленный каталог. Исходный корпус
  не коммитится. Для публикации производных данных сохранять attribution,
  изменения и ShareAlike-условия; hidden caches не объявляются автоматически
  освобождёнными от ограничений исходного корпуса.
- [Qwen2.5-0.5B Base](https://huggingface.co/Qwen/Qwen2.5-0.5B),
  revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- [Qwen2.5-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-1.5B),
  revision `8faed761d45a263340a0528343f099c05c9a4323`.
  Model cards — Apache-2.0; хранить upstream LICENSE при переносе весов.
  Revisions прочитаны из официального Hub API. Это не утверждение, что веса
  были обучены/прогнаны в данной сессии.

## CoNLL-U и split policy

[Формат UD](https://universaldependencies.org/format.html): integer word IDs,
range IDs (MWT), decimal empty nodes. Берётся basic HEAD tree. Empty nodes
игнорируются, enhanced DAG не используется. Предложения с MWT исключаются
целиком: dependency words часто нельзя однозначно расположить в исходном token
surface. Нет split(' ') alignment, нет неявной Unicode normalization.
FORM должен посимвольно соответствовать #text; при его отсутствии соблюдается
SpaceAfter=No. Punctuation остаётся в иерархическом задании, исключается из UUAS.

Приоритет изоляции: test, затем dev→validation, затем train. Между splits
исключаются пересекающиеся document IDs, text hashes и sentence IDs; внутри
split дубликаты текста удаляются с детерминированным выбором по ID. Document
calibration hash fraction=0.2 берётся из оставшегося train, не из test/dev.
Это может давать не ровно 20% предложений: единица разбиения — документ.

Локальная CPU-подготовка настоящего r2.19 дала (до BPE filtering):

| split | retained sentences |
| --- | ---: |
| train | 7028 |
| calibration | 2484 |
| validation | 1583 |
| test | 1670 |

MWT sentence exclusions: train 2192, dev 303, test 302. Ещё 1060 removals
дубликатов/пересечений. Это НЕ стандартный benchmark split — paper должен
сообщать фильтрацию и не сравнивать напрямую scores с полным UD/PTB.

SHA256 исходных файлов:

```
train  fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37
dev    ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356
test   5b5df91ca23677345b941dc58d81617753e0d2d8bee12094e2a25cead3c18973
license b3d1b0f4c6ae151f7eb78738f46ebd5ee140f8a7f76501ba26af123140d35ae7
```

## Fast tokenizer и frozen cache

Offsets — character intervals исходного текста. Требуется полное покрытие
каждого слова; leading whitespace допускается. Несколько BPE pieces одного
Unicode symbol допустимы. Piece, пересекающий два UD words, неоднозначен:
предложение исключается и причина сохраняется. На полном retained r2.19
настоящий Qwen tokenizer принял 6242 train / 2209 calibration / 1441 validation /
1529 test, отклонил 1344 предложения по этому правилу (до word-length filtering).
Pilot сначала берёт фиксированную hash-ID sample каждого split, затем фильтрует;
его число accepted records может быть меньше заявленных 1000.

Last-subtoken default: видит слово и прошлый префикс, не будущий текст.
Mean-subtoken — явно другая causal-context абляция. Right padding, explicit
position IDs, eager FP32 и проверка batch/prefix equivalence. При расхождении
аудита extraction завершается ошибкой, не выдаёт completed manifest.

HF snapshots разрешаются по immutable SHA в локальный каталог ДО вызова
AutoTokenizer/AutoModel. Это обходит лишний Hub metadata call, наблюдавшийся
у Transformers 5.3 даже с tokenizer local_files_only=True на remote model ID.
По умолчанию сеть запрещена кодом; `--allow-download` разрешает её явно.

Cache использует непиклированные compressed NPZ и JSON, checksums каждого файла
и fingerprint source metadata. Normalization fit принимает только train.
Единые offsets/cache нужны всем matched probe comparisons. Embedding layer и
untrained-model extraction отдельны от trained late-layer features.

## Что переносить

Код целиком, окружение/lock информации, prepared corpus вместе с лицензией,
immutable HF snapshots, полные cache dirs с checksums и все run artifacts.
Не переносить только best.pt: потеряются splits, normalization, RNG и evidence.
Сырые данные/cache/results gitignored. GPU mask задаётся на удалённой compute
node, scheduler assignment имеет приоритет над ручным CUDA_VISIBLE_DEVICES=3.

WordNet/SemCor не включены. Лицензия, sense mapping и DAG→tree protocol для них
пока не исследованы достаточно для готового семантического benchmark.
