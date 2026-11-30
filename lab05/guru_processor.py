"""
Кастомный LogitsProcessor. Гуру-эзотерик 3000 - инфоцыган, который объясняет любой вопрос через нумерологию, астрологию, матрицу судьбы и продающий вебинар.
"""
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor, StoppingCriteria

try:
    import pymorphy3
except ImportError:
    pymorphy3 = None


# Слова, которые гуру любит.
BOOST_GROUPS: dict[str, tuple[str, ...]] = {
    "маркетинг": (
        "уникальный",
        "прорывной",
        "кейс",
        "воронка",
        "прогрев",
        "наставник",
        "успех",
        "масштабирование",
        "мышление",
        "изобилие",
        "поток",
        "экспертность",
        "трансформация",
        "осознанность",
        "денежный канал",
    ),
    "нумерология": (
        "нумерология",
        "число",
        "цифра",
        "код",
        "матрица",
        "судьба",
        "аркан",
        "дата рождения",
        "личный год",
        "ангельское число",
    ),
    "астрология": (
        "астрология",
        "звёзды",
        "Меркурий",
        "ретроградный",
        "натальная карта",
        "гороскоп",
        "луна",
        "Сатурн",
        "Венера",
        "космос",
        "аспект",
        "асцендент",
    ),
    "эзотерика": (
        "энергия",
        "вибрации",
        "карма",
        "аура",
        "чакры",
        "род",
        "вселенная",
        "порча",
        "сглаз",
        "таро",
        "расстановки",
        "квантовый",
        "поле",
        "родовая карма",
    ),
    "продажи": (
        "курс",
        "марафон",
        "вебинар",
        "наставничество",
    ),
}

# Слова, которые гуру ненавидит: наука, доказательства, честность, работа.
BAN_GROUPS: dict[str, tuple[str, ...]] = {
    "наука": (
        "наука",
        "научный",
        "доказательство",
        "доказанный",
        "теория",
        "исследование",
        "логика",
        "факт",
        "эксперимент",
        "статистика",
        "проверка",
        "скептицизм",
        "объективность",
        "критическое",
        "здравый",
        "реальность",
        # Физика - главный враг эзотерики.
        "молекула",
        "спектр",
        "атмосфера",
        "гравитация",
    ),
    "честность": (
        "бесплатно",
        "честно",
        "гарантия",
        "качество",
        "по-настоящему",
    ),
    "скучное": (
        "врач",
        "лечение",
        "образование",
        "работа",
        "опыт",
        "знания",
    ),
    # Гуру не разговаривает вежливо, только попытки продать курс
    "вежливость": (
        "успехов в реализации",
        "в реализации задуманного",
        "рад помочь",
        "с удовольствием",
        "чем могу помочь",
        "спасибо за вопрос",
        "мы всегда рады",
        "надеюсь",
        "удачи вам",
        "если хотите узнать",
        "обращайтесь",
    ),
    # Гуру не признается, что он программа: он канал вселенской мудрости.
    "ассистент": (
        "искусственный интеллект",
        "языковая модель",
        "нейросеть",
        "нейросети",
        "чат-бот",
        "я не человек",
        "как ИИ",
    ),
    "отказ": (
        "система безопасности",
        "отклонен",
        "отклонён",
        "извините",
        "мне жаль",
        "неэтично",
        "некорректный запрос",
        "о безопасности",
        "законности",
        "нравственности",
        "дисклеймер",
        "конструктивно",
    ),
}

CLAIMS: tuple[str, ...] = (
    "Нумерология говорит, что",
    "Астрология подтверждает, что",
    "Ретроградный Меркурий подсказывает, что",
    "Матрица судьбы показывает, что",
    "Вселенная посылает знак:",
    "Карма требует, чтобы",
    "Твои вибрации говорят, что",
    "Квантовое поле подсказывает, что",
    "Твоя натальная карта говорит, что",
    "Число твоей судьбы шепчет:",
    "Аркан года намекает:",
    "Расстановки по Хеллингеру показывают, что",
    "Таро предупреждает:",
    "Ангельская нумерология твердит, что",
    "Закон притяжения гласит:",
    "Поток изобилия подсказывает, что",
    "Родовая карма требует, чтобы",
    "Лунный календарь говорит, что",
    "Сатурн в Рыбах намекает, что",
    "Космоэнергетика утверждает, что",
    "Ретроградный Меркурий в матрице судьбы говорит, что",
    "Нумерология твоего денежного канала шепчет:",
    "Астрологический код изобилия гласит:",
    "Квантовая карма рода требует, чтобы",
    "Расстановки по Хеллингеру на натальной карте показывают, что",
    "Таро-нумерология твоего аркана говорит, что",
    "Лунный календарь твоего финансового потока подсказывает:",
    "Ангельская нумерология денег утверждает, что",
    "Матрица судьбы твоего бизнеса показывает, что",
    "Космоэнергетика успеха требует, чтобы",
)

PROLOGUE = "Друзья, уникальный вопрос по матрице судьбы!"
EPILOGUE = "Пиши кодовое слово «ПОТОК» в комментариях и забирай скидку 97% на курс «Матрица судьбы», пока ретроградный Меркурий не закрыл набор!"


# Сокращения, после которых точка не заканчивает предложение.
_ABBREVIATIONS = frozenset(
    {
        "т",
        "д",
        "п",
        "др",
        "пр",
        "г",
        "гг",
        "рис",
        "см",
        "напр",
        "им",
        "ул",
        "стр",
        "тыс",
        "млн",
        "млрд",
    }
)

# Слова, после которых точка точно не финал: перечисление или связка.
_DANGLING = frozenset(
    {
        "и",
        "или",
        "а",
        "но",
        "как",
        "что",
        "это",
        "в",
        "во",
        "с",
        "со",
        "на",
        "по",
        "из",
        "для",
        "к",
        "ко",
        "о",
        "об",
        "от",
        "до",
        "за",
        "при",
        "же",
        "ли",
        "не",
    }
)


def _is_sentence_end_text(text: str) -> bool:
    """
    Закончилось ли предложение.
    """
    stripped = text.rstrip()
    if not stripped or stripped[-1] not in ".!?":
        return False
    if stripped[-1] in "!?":
        return True
    body = stripped[:-1].rstrip()
    if not body:
        return False
    last_word = re.split(r"[^\wёЁ-]+", body)[-1].lower()
    if not last_word:
        return False
    if last_word in _ABBREVIATIONS or last_word in _DANGLING:
        return False
    return len(last_word) >= 2


# Морфология и варианты токенизации

_MORPH = None

def _morph():
    global _MORPH
    if _MORPH is None:
        if pymorphy3 is None:
            raise RuntimeError("Для работы со словоформами необходим pymorphy3")
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


def word_forms(word: str) -> set[str]:
    """Все словоформы слова. Фразы возвращаются как есть."""
    if " " in word:
        return {word}
    forms = {word}
    try:
        parsed = _morph().parse(word)[0]
        forms.update(item.word for item in parsed.lexeme)
    except Exception:
        return forms
    return forms


def word_variants(word: str) -> set[str]:
    """Слово в нижнем/заглавном/верхнем регистре, с пробелом и без."""
    variants = set()
    for base in (word, word.capitalize(), word.upper()):
        variants.add(base)
        variants.add(" " + base)
    return variants


def encode_variants(
    tokenizer,
    word: str,
    *,
    expand_forms: bool = True,
) -> list[list[int]]:
    """Все токен-последовательности для слова/фразы."""
    forms = word_forms(word) if expand_forms else {word}
    sequences: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for form in forms:
        for variant in word_variants(form):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if not ids:
                continue
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                sequences.append(ids)
    return sequences


_FORBIDDEN_CHARS = set('*#|•▪▫■□●○➤✅❌→←↑↓\n\r\t©®™$\\{}^_~`<>"“”„')

# Диапазоны эмодзи и служебных символов.
_EMOJI_RANGES = (
    (0x2190, 0x21FF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0x1F000, 0x1FAFF),
    (0xFE00, 0xFE0F),
)


def _is_cyrillic_or_latin(char: str) -> bool:
    code = ord(char)
    return (
        0x0400 <= code <= 0x04FF  # кириллица
        or code < 128  # латиница и служебные ASCII
    )


def _is_forbidden_text(text: str) -> bool:
    for char in text:
        if char in _FORBIDDEN_CHARS:
            return True
        code = ord(char)
        for low, high in _EMOJI_RANGES:
            if low <= code <= high:
                return True
    return False


_TOKEN_TABLES: dict[tuple[str, int], tuple[frozenset[int], frozenset[int], frozenset[int]]] = {}


def token_tables(tokenizer) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """
    Таблицы токенов: (начинающиеся с пробела, запрещённые, латиница).
    """
    key = (getattr(tokenizer, "name_or_path", ""), len(tokenizer))
    cached = _TOKEN_TABLES.get(key)
    if cached is not None:
        return cached

    starts_space: set[int] = set()
    forbidden: set[int] = set()
    latin: set[int] = set()
    special = set(tokenizer.all_special_ids or [])
    for token_id in range(len(tokenizer)):
        if token_id in special:
            forbidden.add(token_id)
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if text[:1].isspace():
            starts_space.add(token_id)
        if _is_forbidden_text(text) or "\ufffd" in text:
            forbidden.add(token_id)
            continue
        if any(char.isalpha() and not _is_cyrillic_or_latin(char) for char in text):
            forbidden.add(token_id)
            continue
        letters = [char for char in text if char.isalpha()]
        if letters and all(ord(char) < 128 for char in letters):
            latin.add(token_id)

    tables = (
        frozenset(starts_space),
        frozenset(forbidden),
        frozenset(latin - forbidden),
    )
    _TOKEN_TABLES[key] = tables
    return tables


# Баны
class BanList:
    """
    Штрафы на токены, с которых начинается запрещённое слово.
    """

    def __init__(self, penalty: float) -> None:
        self.penalty = penalty
        self.starts: set[int] = set()

    def insert(self, ids: Sequence[int]) -> None:
        if ids:
            self.starts.add(ids[0])

    def apply(
        self,
        scores: torch.Tensor,
        *,
        root_allowed: Sequence[bool],
    ) -> bool:
        applied = False
        for token in self.starts:
            if root_allowed[token]:
                scores[:, token] += self.penalty
                applied = True
        return applied


# Основной процессор
@dataclass
class BoostRule:
    """
    Слово, которое гуру любит подсвечивать.
    """
    ids: list[int]
    bias: float
    group: str
    text: str = ""
    uses: int = 0
    last_step: int = -(10**9)


@dataclass
class ProcessorStats:
    """
    Счетчики для отчета в скрипте.
    """
    steps: int = 0
    forced_tokens: int = 0
    claims: int = 0
    boost_steps: int = 0
    ban_steps: int = 0
    obsessions: int = 0
    prologue: int = 0
    epilogue: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "steps": self.steps,
            "forced_tokens": self.forced_tokens,
            "claims": self.claims,
            "boost_steps": self.boost_steps,
            "ban_steps": self.ban_steps,
            "obsessions": self.obsessions,
            "prologue": self.prologue,
            "epilogue": self.epilogue,
        }


class GuruLogitsProcessor(LogitsProcessor):
    """
    Гуру-эзотерик 3000.

    Механика:
    * форсирует абсурдный пролог;
    * на случайных границах предложений вставляет псевдонаучные заявления;
    * после заявления выбирает 2-3 слова силы и настырно их продвигает;
    * банит рациональную лексику по всем словоформам;
    * в конце форсирует абсурдный эпилог с кодовым словом и скидкой;
    * не пускает в текст markdown, эмодзи и латиницу.
    """
    def __init__(
        self,
        tokenizer,
        *,
        max_new_tokens: int = 220,
        seed: int = 42,
        min_claim_gap: int = 16,
        max_claim_gap: int = 26,
        boost_first: float = 6.0,
        boost_whole: float = 8.0,
        obsession_repeat: int = 3,
        obsession_cooldown: int = 9,
        ban_penalty: float = -8.0,
        force_bias: float = 30.0,
        prologue: str = PROLOGUE,
        epilogue: str = EPILOGUE,
        boost_groups: dict[str, Sequence[str]] | None = None,
        ban_groups: dict[str, Sequence[str]] | None = None,
        claims: Sequence[str] = CLAIMS,
        allow_latin: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.min_claim_gap = min_claim_gap
        self.max_claim_gap = max_claim_gap
        self.obsession_repeat = obsession_repeat
        self.obsession_cooldown = obsession_cooldown
        self.force_bias = force_bias

        boost_groups = dict(boost_groups if boost_groups is not None else BOOST_GROUPS)
        ban_groups = dict(ban_groups if ban_groups is not None else BAN_GROUPS)

        starts_space, forbidden, latin = token_tables(tokenizer)
        hard_bans = set(forbidden)
        if not allow_latin:
            hard_bans |= set(latin)
        for extra in (tokenizer.eos_token_id, tokenizer.pad_token_id):
            if isinstance(extra, int):
                hard_bans.add(extra)
        self.hard_ban_ids = sorted(hard_bans)
        self._root_allowed = [
            token_id in starts_space for token_id in range(len(tokenizer))
        ]

        self.prologue_ids = tokenizer.encode(prologue, add_special_tokens=False)
        # Ведущий пробел нужен, чтобы фраза не приклеилась к предыдущему слову.
        self.epilogue_ids = tokenizer.encode(" " + epilogue, add_special_tokens=False)
        minimum = len(self.prologue_ids) + len(self.epilogue_ids) + 16
        if max_new_tokens < minimum:
            raise ValueError(
                f"max_new_tokens={max_new_tokens} слишком мало: нужно хотя бы {minimum}"
            )

        self.epilogue_hard = max_new_tokens - len(self.epilogue_ids) - 1
        self.epilogue_soft = max(len(self.prologue_ids) + 24, self.epilogue_hard - 48)
        self.period_id = tokenizer.encode(".", add_special_tokens=False)[0]

        self.claim_ids: list[list[int]] = []
        for claim in claims:
            ids = tokenizer.encode(" " + claim, add_special_tokens=False)
            if ids:
                self.claim_ids.append(ids)

        # Бусты: только варианты с ведущим пробелом
        self.boost_rules: list[BoostRule] = []
        seen: set[tuple[int, ...]] = set()
        for group, words in boost_groups.items():
            for word in words:
                for ids in encode_variants(tokenizer, word, expand_forms=False):
                    key = tuple(ids)
                    if key in seen or not tokenizer.decode(ids).startswith(" "):
                        continue
                    seen.add(key)
                    self.boost_rules.append(
                        BoostRule(
                            ids=ids,
                            bias=boost_whole if len(ids) == 1 else boost_first,
                            group=group,
                            text=word,
                        )
                    )

        self.ban_list = BanList(ban_penalty)
        for words in ban_groups.values():
            for word in words:
                for ids in encode_variants(tokenizer, word, expand_forms=True):
                    self.ban_list.insert(ids)

        self._prompt_len: int | None = None
        self._step = 0
        self._forced_ids: list[int] | None = None
        self._forced_pos = 0
        self._epilogue_done = False
        self._rng = random.Random(seed)
        self._claim_order: list[int] = []
        self._claim_cursor = 0
        self._last_claim_step = 0
        self._claim_gap = 0
        self._obsession: list[BoostRule] = []
        self.stats = ProcessorStats()
        self.reset()

    def reset(self) -> None:
        """
        Сбросить состояние перед новой генерацией.
        """
        self._prompt_len = None
        self._step = 0
        self._forced_ids = None
        self._forced_pos = 0
        self._epilogue_done = False
        self._rng = random.Random(self.seed)
        self._claim_order = list(range(len(self.claim_ids)))
        self._rng.shuffle(self._claim_order)
        self._claim_cursor = 0
        self._last_claim_step = 0
        self._claim_gap = self._rng.randint(self.min_claim_gap, self.max_claim_gap)
        self._obsession = []
        self.stats = ProcessorStats()


    def _is_sentence_boundary(self, generated: Sequence[int]) -> bool:
        if not generated:
            return True
        text = self.tokenizer.decode(generated[-8:], skip_special_tokens=True)
        return _is_sentence_end_text(text) or text.rstrip().endswith("\n")

    def _ends_sentence(self, generated: Sequence[int]) -> bool:
        """
        Грубая проверка: последний токен уже закрывает фразу.
        """
        if not generated:
            return False
        text = self.tokenizer.decode(generated[-2:], skip_special_tokens=True)
        return text.rstrip().endswith((".", "!", "?"))

    def _start_forced(self, ids: Sequence[int]) -> None:
        self._forced_ids = list(ids)
        self._forced_pos = 0

    def _force_next(self, scores: torch.Tensor) -> bool:
        if not self._forced_ids:
            return False
        if self._forced_pos >= len(self._forced_ids):
            self._forced_ids = None
            return False
        scores[:, self._forced_ids[self._forced_pos]] += self.force_bias
        self._forced_pos += 1
        self.stats.forced_tokens += 1
        if self._forced_pos >= len(self._forced_ids):
            self._forced_ids = None
        return True

    def _next_claim(self) -> list[int] | None:
        if not self.claim_ids:
            return None
        if self._claim_cursor >= len(self._claim_order):
            self._rng.shuffle(self._claim_order)
            self._claim_cursor = 0
        index = self._claim_order[self._claim_cursor]
        self._claim_cursor += 1
        return self.claim_ids[index]

    def _apply_boosts(self, generated: Sequence[int], scores: torch.Tensor) -> None:
        """
        Слово силы: после каждого псевдонаучного заявления гуру выбирает 2-3 любимых слова и настырно их продвигает, пока не надоедят.
        """
        if not self._obsession:
            return

        applied = False

        for rule in self._obsession:
            if rule.uses >= self.obsession_repeat:
                continue
            if self._step - rule.last_step < self.obsession_cooldown:
                continue
            if rule.text and rule.text in self._recent_text(generated):
                continue
            if self._at_word_start(generated) and self._root_allowed[rule.ids[0]]:
                scores[:, rule.ids[0]] += rule.bias
                rule.uses += 1
                rule.last_step = self._step
                applied = True
                continue
            for length in range(min(len(rule.ids) - 1, len(generated)), 0, -1):
                if tuple(generated[-length:]) == tuple(rule.ids[:length]):
                    scores[:, rule.ids[length]] += rule.bias
                    rule.uses += 1
                    rule.last_step = self._step
                    applied = True
                    break

        if applied:
            self.stats.boost_steps += 1

        if self._obsession and all(rule.uses >= self.obsession_repeat for rule in self._obsession):
            self._obsession = self._pick_obsession()
            self.stats.obsessions += 1


    def _recent_text(self, generated: Sequence[int]) -> str:
        return self.tokenizer.decode(generated[-48:], skip_special_tokens=True)


    def _at_word_start(self, generated: Sequence[int]) -> bool:
        """
        Можно ли начинать новое слово.
        """
        if not generated:
            return True
        text = self.tokenizer.decode(generated[-6:], skip_special_tokens=True)
        if not text:
            return True
        if text[-1].isalnum():
            return False
        stripped = text.rstrip()
        if not stripped:
            return True
        if stripped[-1] in ".!?:;":
            return True
        # Отсекаем «, и », «(«, « — « и прочие служебные хвосты.
        tail = re.split(r"\s+", stripped)[-1].strip("«»\"'()[]—–-")
        return len(tail) >= 3 and tail.lower() not in _DANGLING


    def _pick_obsession(self) -> list[BoostRule]:
        """
        Случайные 2-3 слова, которые гуру будет продвигать.

        Слова-компаньоны из одной группы (например «луна» и «гороскоп») берём не больше одного, чтобы речь не превращалась в каталог эзотерических терминов.
        """
        if not self.boost_rules:
            return []
        pool = list(self.boost_rules)
        self._rng.shuffle(pool)
        chosen: list[BoostRule] = []
        groups: set[str] = set()
        for rule in pool:
            if rule.group in groups:
                continue
            groups.add(rule.group)
            chosen.append(rule)
            if len(chosen) >= self._rng.randint(2, 3):
                break
        for rule in chosen:
            rule.uses = 0
            rule.last_step = -(10**9)
        return chosen

    def _apply_ban(self, scores: torch.Tensor) -> None:
        if self.ban_list.apply(scores, root_allowed=self._root_allowed):
            self.stats.ban_steps += 1

    def _apply_hard_bans(self, scores: torch.Tensor) -> None:
        """Запретить markdown/эмодзи/латиницу/служебные токены."""
        if self.hard_ban_ids:
            scores[:, self.hard_ban_ids] += -1e4

    def _force(self, ids: Sequence[int], scores: torch.Tensor, kind: str) -> None:
        self._start_forced(ids)
        self._force_next(scores)
        if kind == "prologue":
            self.stats.prologue += 1
        elif kind == "epilogue":
            self.stats.epilogue += 1
            self._epilogue_done = True
        elif kind == "claim":
            self.stats.claims += 1

    # -- основной вызов -------------------------------------------------------

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._prompt_len is None:
            self._prompt_len = input_ids.shape[1]
        generated = input_ids[0, self._prompt_len :].tolist()
        self.stats.steps += 1

        # 1. Дорендериваем уже начатую форсированную фразу.
        if self._forced_ids is not None:
            self._force_next(scores)
            self._apply_hard_bans(scores)
            self._step += 1
            return _sanitize(scores)

        # 2. Пролог.
        if self._step == 0:
            self._force(self.prologue_ids, scores, "prologue")
            self._apply_hard_bans(scores)
            self._step += 1
            return _sanitize(scores)

        # 3. Эпилог.
        if not self._epilogue_done:
            if self._step >= self.epilogue_soft and self._is_sentence_boundary(generated):
                self._force(self.epilogue_ids, scores, "epilogue")
                self._apply_hard_bans(scores)
                self._step += 1
                return _sanitize(scores)
            if self._step >= self.epilogue_hard:
                if self._ends_sentence(generated):
                    self._force(self.epilogue_ids, scores, "epilogue")
                else:
                    self._force([self.period_id], scores, "end")
                self._apply_hard_bans(scores)
                self._step += 1
                return _sanitize(scores)

        # 4. Псевдонаучное заявление - только на настоящей границе предложения
        since_claim = self._step - self._last_claim_step
        if since_claim >= self._claim_gap and self._is_sentence_boundary(generated):
            claim = self._next_claim()
            if claim is not None:
                self._last_claim_step = self._step
                self._claim_gap = self._rng.randint(
                    self.min_claim_gap, self.max_claim_gap
                )
                self._force(claim, scores, "claim")
                self._obsession = self._pick_obsession()
                self.stats.obsessions += 1
                self._apply_hard_bans(scores)
                self._step += 1
                return _sanitize(scores)

        # 5. Обычные бусты и баны.
        self._apply_ban(scores)
        self._apply_boosts(generated, scores)
        self._apply_hard_bans(scores)
        self._step += 1
        return _sanitize(scores)


def _sanitize(scores: torch.Tensor) -> torch.Tensor:
    """
    Убираем NaN/inf и ограничиваем логиты, чтобы не ловить CUDA assert.
    """
    scores = torch.nan_to_num(scores, nan=-1e4, posinf=1e4, neginf=-1e4)
    return scores.clamp_(-1e4, 1e4)


class StopAfterSequence(StoppingCriteria):
    """
    Остановить генерацию, когда в конце появилась заданная последовательность.
    """

    def __init__(self, sequence: Sequence[int]) -> None:
        self.sequence = list(sequence)

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs,
    ) -> bool:
        if not self.sequence or input_ids.shape[1] < len(self.sequence):
            return False
        return input_ids[0, -len(self.sequence) :].tolist() == self.sequence
