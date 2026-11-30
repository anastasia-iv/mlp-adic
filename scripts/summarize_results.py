"""Generate the research report from immutable run metrics, never hand-enter scores."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def load(run):
    return json.loads((run / "final_metrics.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", type=Path, nargs="+", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--tabular", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/experiment_report.md"))
    args = parser.parse_args()
    paths = args.architecture + [args.oracle, args.sequence] + ([args.runtime] if args.runtime else []) + ([args.tabular] if args.tabular else [])
    lines = ["# Отчёт первого эксперимента D", "",
             "Автоматически сформирован из сохранённых metrics; строки отдельных seeds доступны в исходных runs.", "",
             "## Источники результатов", ""]
    for path in paths:
        commit = (path / "git_commit.txt").read_text().strip()
        lines.append(f"- [{path.name}](../{path.as_posix()}/final_metrics.json), исходный commit `{commit}`; дополнительные hashes в source manifest.")
    if args.validation:
        validation = json.loads(args.validation.read_text())
        lines += ["", f"Математический suite: {validation['tests_run']} tests, failures={validation['failures']}, errors={validation['errors']}, skipped={len(validation['skipped'])}. Результат: `{validation['successful']}`."]
    oracle = load(args.oracle)
    lines += ["", "## Строгая representability-проверка", "",
              f"M1 содержит только {oracle['affine_table_count']} из {oracle['all_boolean_table_count']} Boolean truth tables на двух входах; M3 покрывает {oracle['M3_truth_table_coverage']}.",
              f"Минимальная доля ошибок M1 на AND: {oracle['best_M1_AND_truth_table_gap']}/4; M2 вручную реализует AND/NAND/XOR точно.", "",
              "| Exhaustive fitting | Full forwards | Минимальный loss AND |", "| --- | ---: | ---: |"]
    for family, result in oracle["exhaustive_fitting"].items():
        lines.append(f"| {family} | {result['full_evaluations']} | {result['best_loss']:.3f} |")
    lines += ["", "## Фиксированный бюджет: held-out exact accuracy", "",
              "Ниже заранее выбранный coordinate search и real controls. Random/beam результаты целиком сохранены в ссылках выше; выбор лучшего по test не производится.",
              "Среднее по seeds 11,29,47; 95% Student-t CI с df=2 не обрезается. CI описательный, при трёх runs выводы очень неопределённы.", "",
              "Нормальность seed scores не установлена; номинальный CI не является биномиальным интервалом по тестовым объектам. Совпавшие три scores и нулевая sample variance не доказывают отсутствие неопределённости.", "",
              "| Task | p,L | Family | Optimizer | Mean accuracy | 95% CI |", "| --- | --- | --- | --- | ---: | --- |"]
    all_rows = []
    all_summaries = []
    for path in args.architecture:
        result = load(path)
        all_rows.extend(result["rows"])
        all_summaries.extend(result["summary"])
        for row in result["summary"]:
            if row["optimizer"] not in {"coordinate_digit", "real_Adam"}:
                continue
            ci = row["ci95_student_t_unclipped"]
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "not estimated"
            lines.append(f"| {row['task']} | {row['p']},{row['L']} | {row['family']} | {row['optimizer']} | {row['mean_test_exact_accuracy']:.3f} | {ci_text} |")
    native_rows = [row for row in all_rows if row["native_arithmetic_forward"]]
    violations = sum(row["transfer"]["commutation_violations"] + sum(row["noise_preserved_prefix_violations"]) for row in native_rows)
    lines += ["", "## Согласованность и стоимость", "",
              f"В {len(native_rows)} native runs суммарно {violations} нарушений commutation / сохранения шумового префикса.",
              f"В architecture comparisons выполнено {sum(row['full_training_evaluations'] for row in all_rows)} полных training forwards;",
              f"real controls дополнительно выполнили {sum(row.get('backward_evaluations', 0) for row in all_rows)} backwards. Числа не являются FLOPs matching.",
              "Проверка higher precision использует явный zero-digit lift; старшие цифры не объявляются восстановленными.", ""]
    if args.runtime:
        probe = load(args.runtime)
        lines += [f"CPU runtime probe одинакового gated-графа: exact int64 / real float32 median forward = **{probe['exact_to_real_median_ratio']:.2f}x**.",
                  f"Сработал порог >10x: `{probe['tenfold_cost_stop_triggered']}`. Это стоимость с проверками, без quality comparison; GPU не измерялся.", ""]
    sequence = load(args.sequence)
    groups = {}
    for row in sequence["rows"]:
        groups.setdefault(row["family"], []).append(row)
    lines += ["## Модульная последовательность", "",
              "Target `s_(t+1)=s_t*u_t+1 mod 16`, 12 шагов, 16 траекторий на seed. One-step inputs disjoint; rollout может посещать обучающие переходы.", "",
              "| Family | Mean one-step exact | Mean trajectory maximum p-adic norm |",
              "| --- | ---: | ---: |"]
    for family, rows in sorted(groups.items()):
        lines.append(f"| {family} | {mean(row['one_step_test']['exact_accuracy'] for row in rows):.3f} | {mean(row['trajectory']['mean_max_padic_norm'] for row in rows):.3f} |")
    if args.tabular:
        tabular = load(args.tabular)
        lines += ["", "## Реальные данные: UCI Iris", "",
                  "90/30/30 row-disjoint stratified split; train-only minmax и quantization. Native models обучаются на level mismatch к коду класса; фиксированный внешний decoder выбирает ближайший код по вещественной p-adic distance. Float controls используют CE, поэтому цели обучения отличаются.", "",
                  "| Family | Input variant | Class codes | Mean test accuracy | Mean macro F1 |",
                  "| --- | --- | --- | ---: | ---: |"]
        for row in tabular["summary"]:
            lines.append(f"| {row['family']} | {row['input_variant']} | {row['class_codes'] or 'n/a'} | {row['mean_test_accuracy']:.3f} | {row['mean_test_macro_f1']:.3f} |")
        native_identity = [row["mean_test_accuracy"] for row in tabular["summary"] if row["family"] == "gated" and row["input_variant"] == "identity"]
        real_scores = [row["mean_test_accuracy"] for row in tabular["summary"] if row["family"].startswith("float_")]
        lines += ["", f"При исходной кодировке M2 даёт {min(native_identity):.3f}–{max(native_identity):.3f} accuracy, real controls — {min(real_scores):.3f}–{max(real_scores):.3f}. Это отрицательный результат для данной фиксированной постановки, с учётом различий loss и optimizer."]
        lines += ["", "Перестановка class codes и reverse-digits control проверяют зависимость результата от искусственной адресации. Reverse digits — несовместимое преобразование исходных остатков; этот control не называется совместимой native сетью как функция исходных остатков."]
    lines += ["", "## Интерпретация и go/no-go", "",
              "Архитектурный барьер M1 и выход через bilinear gates подтверждены конструкцией и exhaustive fitting.",
              "Пилот не устанавливает общего преимущества M2. Ошибка обучаемой сети отражает одновременно архитектуру, ограниченный поиск и размер выборки; даже polynomial baseline может недообучаться.",
              "Несовместимый right shift должен оставаться отрицательным контролем. Нулевое число нарушений совместимости — ожидаемое свойство формул, а не доказательство практического выигрыша.",
              "**LLM go/no-go: no-go для масштабного обучения.** Следующая содержательная стадия требует более сильного воспроизводимого сигнала и сопоставления вычислительной стоимости.",
              "SageMath и CUDA недоступны; соответствующие тесты пропущены. Источники и ограничения см. [литературный аудит](literature_matrix.md) и [known limitations](known_limitations.md).", ""]
    args.output.write_text("\n".join(lines))
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "p", "L", "family", "optimizer", "seeds", "mean_test_exact_accuracy", "ci95_low", "ci95_high", "mean_training_seconds"])
        for row in all_summaries:
            ci = row["ci95_student_t_unclipped"] or [None, None]
            writer.writerow([row["task"], row["p"], row["L"], row["family"], row["optimizer"], row["seeds"], row["mean_test_exact_accuracy"], *ci, row["mean_training_seconds"]])
    print(args.output)


if __name__ == "__main__":
    main()
