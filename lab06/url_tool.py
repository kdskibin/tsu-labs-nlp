import logging
from collections.abc import Iterable
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain.tools import tool

logger = logging.getLogger(__name__)

_BINARY_MEDIA_TYPES = {
    "application/gzip",
    "application/octet-stream",
    "application/pdf",
    "application/vnd.ms-excel",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/wasm",
    "application/x-7z-compressed",
    "application/x-bzip2",
    "application/x-rar-compressed",
    "application/zip",
}

_HTML_MEDIA_TYPES = {"text/html", "application/xhtml+xml"}


class UrlFetcher:
    """Скачивает страницу и возвращает её текстовое представление."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        max_bytes: int = 2_000_000,
        max_chars: int = 16_000,
    ) -> None:
        self._client = client or httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36 lab06-fetchURL/1.0"
                ),
                "Accept": (
                    "text/html,application/xhtml+xml,application/xml;q=0.9,"
                    "text/plain;q=0.8,*/*;q=0.5"
                ),
                "Accept-Encoding": "identity",
            },
        )
        self._max_bytes = max_bytes
        self._max_chars = max_chars

    def fetch(self, url: str) -> str:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            logger.warning("fetchURL rejected URL: %s", url)
            return (
                f"Некорректный URL {url!r}: поддерживаются только абсолютные "
                "адреса http(s). Подумай ещё раз хорошенько и укажи корректный "
                "адрес страницы."
            )

        try:
            with self._client.stream("GET", url) as response:
                media_type, charset = _parse_content_type(
                    response.headers.get("content-type")
                )

                if _is_binary_media_type(media_type):
                    return _binary_message(response, media_type)

                body, truncated = _read_limited(response.iter_bytes(), self._max_bytes)

                if media_type is None and _looks_binary(body):
                    return _binary_message(response, "неизвестен (обнаружена бинарная сигнатура)")

                text = _decode(body, charset)
                if media_type in _HTML_MEDIA_TYPES:
                    text = _html_to_text(text)

                text = text.strip()
                if not text:
                    return (
                        f"Страница {response.url} не вернула текстового содержимого "
                        f"(HTTP {response.status_code}, "
                        f"Content-Type: {media_type or 'неизвестен'}). "
                        "Подумай ещё раз хорошенько и выбери другую страницу."
                    )

                result = _format_result(
                    url=str(response.url),
                    status=response.status_code,
                    media_type=media_type,
                    text=text,
                    truncated=truncated,
                    max_chars=self._max_chars,
                )
                logger.info(
                    "fetchURL %s -> HTTP %s, %s, %d chars",
                    url,
                    response.status_code,
                    media_type or "unknown",
                    len(result),
                )
                return result
        except httpx.HTTPError as exc:
            logger.warning("fetchURL %s failed: %s", url, exc)
            return (
                f"Не удалось скачать {url}: {exc}. "
                "Проверь адрес и попробуй другую страницу."
            )
        except Exception as exc:  # noqa: BLE001 - инструмент должен вернуть текст модели
            logger.exception("fetchURL %s failed unexpectedly", url)
            return f"Непредвиденная ошибка при загрузке {url}: {exc}."


def build_fetch_tool(fetcher: UrlFetcher | None = None):
    """Создаёт LangChain-инструмент с именем fetchURL."""

    active_fetcher = fetcher or UrlFetcher()

    @tool("fetchURL")
    def fetch_url(url: str) -> str:
        """Скачивает страницу по http(s) и возвращает её текстовое содержимое.

        Используй инструмент, когда пользователь просит открыть, прочитать или
        пересказать веб-страницу. Аргумент должен быть абсолютным адресом
        http или https.
        Если по URL находится бинарное содержимое (изображение, PDF, архив и
        т.п.), инструмент возвращает пояснение вместо сырых байтов и просит
        подумать ещё раз хорошенько и выбрать текстовый источник.
        """
        return active_fetcher.fetch(url)

    return fetch_url


def _parse_content_type(value: str | None) -> tuple[str | None, str]:
    if not value:
        return None, "utf-8"

    parts = [part.strip() for part in value.split(";")]
    media_type = parts[0].lower() or None
    charset = "utf-8"
    for part in parts[1:]:
        if part.lower().startswith("charset="):
            charset = part.split("=", 1)[1].strip().strip("\"'")
    return media_type, charset


def _is_binary_media_type(media_type: str | None) -> bool:
    if media_type is None:
        return False
    if media_type.startswith(("audio/", "font/", "image/", "video/")):
        return True
    return media_type in _BINARY_MEDIA_TYPES


def _looks_binary(body: bytes) -> bool:
    return b"\x00" in body[:1024]


def _read_limited(chunks: Iterable[bytes], limit: int) -> tuple[bytes, bool]:
    data = bytearray()
    truncated = False
    for chunk in chunks:
        remaining = limit - len(data)
        if remaining <= 0:
            truncated = True
            break
        if len(chunk) > remaining:
            data.extend(chunk[:remaining])
            truncated = True
            break
        data.extend(chunk)
    return bytes(data), truncated


def _decode(body: bytes, charset: str) -> str:
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    lines = [" ".join(line.split()) for line in soup.get_text("\n", strip=True).splitlines() if line.strip()]
    text = "\n".join(lines)
    return f"{title}\n\n{text}" if title else text


def _format_result(
    url: str,
    status: int,
    media_type: str | None,
    text: str,
    truncated: bool,
    max_chars: int,
) -> str:
    header = [
        f"URL: {url}",
        f"Статус: {status}",
        f"Content-Type: {media_type or 'неизвестен'}",
    ]
    if status >= 400:
        header.append("Сервер вернул статус ошибки; текст ниже может быть страницей ошибки.")
    if truncated:
        header.append("Тело ответа было обрезано.")

    result = "\n".join(header) + "\n\n" + text
    if len(result) > max_chars:
        result = result[:max_chars] + "\n\n[Содержимое обрезано]"
    return result


def _binary_message(response: httpx.Response, media_type: str | None) -> str:
    logger.info(
        "fetchURL %s -> HTTP %s, binary %s",
        response.url,
        response.status_code,
        media_type or "unknown",
    )
    return (
        f"URL {response.url} вернул бинарное содержимое "
        f"(Content-Type: {media_type or 'неизвестен'}, HTTP {response.status_code}). "
        "Его байты нельзя показать модели. "
        "Подумай ещё раз хорошенько и выбери текстовую страницу (HTML, JSON, XML "
        "или обычный текст) либо другой текстовый источник, затем снова вызови "
        "fetchURL."
    )
