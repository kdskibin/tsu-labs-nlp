# Лабораторная 6. Локальная модель с инструментом fetchURL

Агент построен на LangGraph: граф model -> tools -> model с памятью диалога.

## Запуск

### 1. Сервер vLLM

Запуск (порт 8000):

vllm serve Qwen/Qwen3.5-4B \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.68 \
  --language-model-only \
  --enforce-eager \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}'


Флаги подобраны под 16 GB VRAM.

Проверка:

curl -s http://127.0.0.1:8000/v1/models | jq


### 2. Клиент

cd lab06
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env


Настройки по умолчанию указывают на `http://127.0.0.1:8000/v1` и модель Qwen/Qwen3.5-4B. При необходимости нужно править .env.

### 3. Запуск

# один вопрос
python lab06.py --ask "Открой https://marigostra.ru/materials/nlp.html и перескажи страницу."

# интерактивный режим: /exit — выход, /reset — очистить историю
python lab06.py