from dotenv import load_dotenv
load_dotenv()
import argparse
import re
import time
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    StoppingCriteriaList,
)

from .guru_processor import (
    BAN_GROUPS,
    BOOST_GROUPS,
    CLAIMS,
    EPILOGUE,
    PROLOGUE,
    GuruLogitsProcessor,
    StopAfterSequence,
    word_forms,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


@dataclass
class RunResult:
    label: str
    text: str
    new_tokens: int
    seconds: float
    processor: GuruLogitsProcessor | None = None


def build_inputs(tokenizer, prompt: str) -> dict[str, torch.Tensor]:
    messages = [{"role": "user", "content": prompt}]
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
    }
    try:
        encoded = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    # Если у модельки нет переключателя thinking
    except TypeError:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    return dict(encoded)


def generate(
    model,
    tokenizer,
    inputs: dict[str, torch.Tensor],
    max_new_tokens: int,
    seed: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    processor: GuruLogitsProcessor | None = None,
) -> RunResult:
    if processor is not None:
        processor.reset()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }

    if processor is not None:
        kwargs["logits_processor"] = LogitsProcessorList([processor])
        # Останавливаемся ровно на эпилоге, а не на первом EOS токене модели.
        kwargs["stopping_criteria"] = StoppingCriteriaList([StopAfterSequence(processor.epilogue_ids)])
        kwargs["eos_token_id"] = None

    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    elapsed = time.perf_counter() - started

    prompt_len = inputs["input_ids"].shape[1]
    new_ids = output[0, prompt_len:]

    return RunResult(
        label="guru" if processor is not None else "baseline",
        text=tokenizer.decode(new_ids, skip_special_tokens=True),
        new_tokens=int(new_ids.shape[0]),
        seconds=elapsed,
        processor=processor)


def _word_pattern(word: str) -> re.Pattern[str]:
    """
    Регулярка по всем словоформам слова.
    """
    forms = sorted(word_forms(word), key=len, reverse=True)
    alternatives = "|".join(re.escape(form) for form in forms)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


def count_groups(text: str, groups: dict[str, tuple[str, ...]]) -> dict[str, int]:
    """
    Сколько слов каждой группы встретилось в тексте.
    """
    result: dict[str, int] = {}
    for group, words in groups.items():
        total = 0
        for word in words:
            total += len(_word_pattern(word).findall(text))
        result[group] = total
    return result


def print_block(title: str, text: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(text.strip())


def print_groups() -> None:
    print("Слова, которые гуру любит:")
    for group, words in BOOST_GROUPS.items():
        print(f"{group}: {', '.join(words)}")
    print("\nСлова, которые гуру ненавидит:")
    for group, words in BAN_GROUPS.items():
        print(f"{group}: {', '.join(words)}")
    print(f"\nЗаявлений в ротации: {len(CLAIMS)}")
    for claim in CLAIMS:
        print(f"  - {claim}")
    print(f"\nПролог: {PROLOGUE}")
    print(f"Эпилог: {EPILOGUE}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Кастомный LogitsProcessor Гуру-эзотерик 3000.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="id модели на Hugging Face")
    parser.add_argument("--prompt", required=True, help="вопрос пользователя")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--show-groups", action="store_true", help="показать словари бустов и банов")
    args = parser.parse_args(argv)

    if args.show_groups:
        print_groups()
        return 0

    print(f"Модель: {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    inputs = build_inputs(tokenizer, args.prompt)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    print(f"Токенов в промпте: {inputs['input_ids'].shape[1]}")

    common = {
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
    }

    baseline = generate(model, tokenizer, inputs, **common)

    processor = GuruLogitsProcessor(
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    guru_inputs = {key: value.clone() for key, value in inputs.items()}
    guru = generate(model, tokenizer, guru_inputs, processor=processor, **common)

    print_block("BASELINE", baseline.text)
    print_block("GURU", guru.text)

    print(f"\nСтатистика процессора: {guru.processor.stats.as_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
