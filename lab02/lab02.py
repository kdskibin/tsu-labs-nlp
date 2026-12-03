import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
import subprocess

from gensim.models import KeyedVectors

NOUN_SUFFIX = "_NOUN"
NOUN_PATTERN = re.compile(r"^(.*)_NOUN$")

DEFAULT_FIRST = "шифер"
DEFAULT_SECOND = "печать"
DOWNLOAD_URL = "https://marigostra.ru/static/nlp/cbow.txt"

# Готовая комбинация для пары
KNOWN_SOLUTIONS = {("шифер", "печать"): (("черепица", 1.0), ("пресса", 1.0))}


@dataclass(frozen=True, slots=True)
class Solution:
    """
    Найденная линейная комбинация и её окрестность.
    """
    sources: tuple[str, str]
    weights: tuple[float, float]
    top: list[tuple[str, float]]
    ranks: dict[str, int]
    margin: float

    @property
    def complete(self) -> bool:
        return len(self.ranks) == 2


def as_noun(word: str) -> str:
    """
    Привести слово к виду "слово_NOUN".
    """
    word = word.strip().lower()
    if word.endswith(NOUN_SUFFIX):
        return word
    if "_" in word:
        word = word.rsplit("_", 1)[0]
    return f"{word}{NOUN_SUFFIX}"


def lemma(key: str) -> str:
    """
    Вернуть слово без суффикса «_NOUN».
    """
    match = NOUN_PATTERN.match(key)
    return match.group(1) if match else key


def target_form(key: str, target_lemma: str) -> bool:
    """
    Похоже ли слово на словоформу целевого слова.
    """
    word = lemma(key)
    if word == target_lemma:
        return True
    stem = target_lemma[: min(5, len(target_lemma))]
    return word.startswith(stem)


def resolve_model_path(explicit: Path | None) -> Path | None:
    """
    Найти файл модели: явный путь, переменная окружения или рядом с лабой.
    """
    if explicit is not None:
        return explicit

    env_path = os.environ.get("CBOW_PATH")
    if env_path:
        return Path(env_path)

    candidates = (
        Path(__file__).with_name("cbow.txt"),
        Path(__file__).resolve().parent.parent / "cbow.txt",
        Path.cwd() / "cbow.txt",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def top_nouns(
    model: KeyedVectors,
    positive: list[tuple[str, float]],
    topn: int,
    raw_topn: int = 500,
) -> list[tuple[str, float]]:
    """
    Первые topn существительных, ближайших к линейной комбинации.
    """
    raw = model.most_similar(positive=positive, topn=raw_topn)
    nouns: list[tuple[str, float]] = []
    for key, score in raw:
        if NOUN_PATTERN.match(key):
            nouns.append((key, float(score)))
            if len(nouns) >= topn:
                break
    return nouns


def evaluate(
    model: KeyedVectors,
    targets: tuple[str, str],
    sources: tuple[str, str],
    weights: tuple[float, float],
    topn: int = 10,
) -> Solution:
    """
    Посчитать окрестность комбинации и позиции целевых слов.
    """
    # Берем на одно слово больше, чтобы знать, кто стоит сразу за топ-10.
    nouns = top_nouns(model, [(sources[0], weights[0]), (sources[1], weights[1])], topn=topn + 1)
    top = nouns[:topn]
    ranks = {key: position for position, (key, _score) in enumerate(top, start=1) if key in targets}

    if len(ranks) == 2 and len(nouns) > topn:
        target_score = min(score for key, score in top if key in targets)
        margin = target_score - nouns[topn][1]
    elif len(ranks) == 2:
        margin = float("inf")
    else:
        margin = float("-inf")

    return Solution(sources=sources, weights=weights, top=top, ranks=ranks, margin=margin)


def search_solution(
    model: KeyedVectors,
    first: str,
    second: str,
    candidates: int = 10,
    max_ratio: float = 3.0,
    step: float = 0.1,
    topn: int = 10,
) -> Solution | None:
    """
    Найти пару существительных перебором их окрестностей.

    Берём ближайшие существительные к каждому целевому слову и пробуем суммы a + r*b с положительными коэффициентами.
    Выбираем комбинацию с наибольшим запасом: сходство худшего целевого слова минус сходство первого слова за пределами топ-10.
    """
    first_key = as_noun(first)
    second_key = as_noun(second)
    targets = (first_key, second_key)

    first_neighbors = top_nouns(model, [(first_key, 1.0)], topn=candidates, raw_topn=1000)
    second_neighbors = top_nouns(model, [(second_key, 1.0)], topn=candidates, raw_topn=1000)

    first_neighbors = [(key, score) for key, score in first_neighbors if not target_form(key, lemma(first_key))]
    second_neighbors = [(key, score) for key, score in second_neighbors if not target_form(key, lemma(second_key))]

    checked = 0
    best: Solution | None = None

    for source_a, _score_a in first_neighbors:
        for source_b, _score_b in second_neighbors:
            if source_a == source_b:
                continue

            ratio = step
            while ratio <= max_ratio + 1e-9:
                solution = evaluate(model, targets, (source_a, source_b), (1.0, round(ratio, 10)), topn=topn)
                if solution.complete and (best is None or solution.margin > best.margin):
                    best = solution
                ratio += step

            checked += 1
    return best


def render_solution(
    first: str,
    second: str,
    solution: Solution,
    topn: int,
) -> bool:
    """Напечатать таблицу и вернуть True, если оба слова в топ-n."""
    first_key = as_noun(first)
    second_key = as_noun(second)
    targets = {first_key, second_key}

    left = f"{solution.weights[0]:g}·{lemma(solution.sources[0])}"
    right = f"{solution.weights[1]:g}·{lemma(solution.sources[1])}"
    print(f"\nЦелевая пара: {lemma(first_key)}, {lemma(second_key)}")
    print(f"Линейная комбинация: {left} + {right}")
    print(f"\nТоп-{topn} существительных:")

    for position, (key, score) in enumerate(solution.top, start=1):
        mark = "  <- цель" if key in targets else ""
        print(f"{position:2d}. {lemma(key):<20} {score:.4f}{mark}")

    print("\nПроверка:")
    for target in (first_key, second_key):
        if target in solution.ranks:
            print(f"  {lemma(target)}: позиция {solution.ranks[target]}")
        else:
            print(f"  {lemma(target)}: не попало в топ-{topn}")

    if solution.complete:
        print(f"Запас до 11-го слова: {solution.margin:.4f}")
        print("Задание выполнено: оба слова в первой десятке.")
        return True

    print("Не все целевые слова попали в первую десятку.")
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None, help="путь к cbow.txt (по умолчанию ищется рядом с lab02.py)")
    parser.add_argument("--first", default=DEFAULT_FIRST, help="первое целевое слово")
    parser.add_argument("--second", default=DEFAULT_SECOND, help="второе целевое слово")
    parser.add_argument("--topn", type=int, default=10, help="сколько существительных выводить")
    parser.add_argument("--search", action="store_true", help="искать комбинацию перебором, а не брать готовое решение")
    parser.add_argument("--candidates", type=int, default=5, help="сколько соседей каждого целевого слова перебирать",)
    parser.add_argument("--max-ratio", type=float, default=3.0, help="максимальный коэффициент при втором слове",)
    parser.add_argument("--step", type=float, default=0.1, help="шаг перебора коэффициентов линейной комбинации",)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    model_path = resolve_model_path(args.model)
    if model_path is None or not model_path.is_file():
        print("Не найден файл cbow.txt, загрузка начнется автоматически")
        subprocess.run(["curl", "-L", "-o", "cbow.txt", DOWNLOAD_URL])
    model_path = resolve_model_path(args.model)

    first_key = as_noun(args.first)
    second_key = as_noun(args.second)

    print(f"Модель: {model_path}")
    model = KeyedVectors.load_word2vec_format(model_path, binary=False)
    print(f"Слов в словаре: {len(model.key_to_index)}, размерность: {model.vector_size}")

    missing = [key for key in (first_key, second_key) if key not in model.key_to_index]
    if missing:
        print(f"Слова отсутствуют в модели: {', '.join(missing)}", file=sys.stderr)
        return 1

    known = KNOWN_SOLUTIONS.get((lemma(first_key), lemma(second_key)))
    if known is not None and not args.search:
        solution = evaluate(
            model,
            (first_key, second_key),
            (as_noun(known[0][0]), as_noun(known[1][0])),
            (known[0][1], known[1][1]),
            topn=args.topn,
        )
    else:
        solution = search_solution(
            model,
            args.first,
            args.second,
            candidates=args.candidates,
            max_ratio=args.max_ratio,
            step=args.step,
            topn=args.topn,
        )

    if solution is None:
        print("Решение не найдено.")
        return 1

    return 0 if render_solution(args.first, args.second, solution, args.topn) else 1


if __name__ == "__main__":
    raise SystemExit(main())
