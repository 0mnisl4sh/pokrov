# Покров (Pokrov) – Open-Source AI Security Gateway

[![CI](https://github.com/0mnisl4sh/pokrov/actions/workflows/ci.yml/badge.svg)](https://github.com/0mnisl4sh/pokrov/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2EA44F)](LICENSE)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-1E40AF)](pyproject.toml)
[![ruff](https://img.shields.io/badge/linter-ruff-D7FF64?labelColor=261230)](pyproject.toml)
[![UI: Air-Gapped](https://img.shields.io/badge/UI-100%25%20air--gapped-0F766E)](src/pokrov/ui/routes.py)

**Покров** – открытый шлюз безопасности (AI Security Gateway) с Zero-Retention аудитом для защиты трафика при работе с большими языковыми моделями (LLM), RAG-конвейерами и ИИ-агентами. Шлюз работает как прозрачный обратный прокси перед OpenAI- и Anthropic-совместимыми API: выявляет российские ПДн, секреты и prompt-инъекции до отправки запроса во внешнее облако, обратимо маскирует чувствительные данные или перенаправляет запрос в локальный/российский контур и включает автономную веб-панель `/ui` без внешних зависимостей и API-ключей.

### Постановка задачи и контекст

При использовании внешних LLM и AI-ассистентов сотрудники и агенты передают в промптах договоры с ПДн, исходный код с секретами и ответы внутренних инструментов. В российской юрисдикции это создаёт прямые риски по **152-ФЗ** (включая запрет первичной записи ПДн в зарубежные БД по ч. 5 ст. 18 в ред. 23-ФЗ и повышенные штрафы по ст. 13.11 КоАП РФ в ред. 420-ФЗ) и требует технических мер фильтрации входящего/исходящего трафика, квотирования и регистрации событий безопасности по **Приказу ФСТЭК № 117** (разд. 3.18 методического документа ФСТЭК).

В отличие от узкоспециализированных прокси-фильтров маскирования (например, `cloud-ru-tech/guardrails-llm-filter`, решающих задачу редактирования ПДн и секретов), Покров объединяет в едином ядре нормализацию против техник обхода, математическую валидацию контрольных сумм РФ-ПДн, детекцию prompt injection, контроль исходящего SSE-потока (защита от EchoLeak), маршрутизацию по резидентности модели, Zero-Retention аудит и комплаенс-отчётность под 152-ФЗ / ФСТЭК № 117 / ГОСТ, а в рамках развития проекта расширяется на кластерную эксплуатацию, ML-слой на ONNX, защиту MCP/IDE-агентов и статический аудит AI-инфраструктуры.

> **English summary:** Pokrov is an open-source, Zero-Retention AI Security Gateway (OpenAI/Anthropic reverse proxy and RAG checkpoint) with anti-evasion normalization, checksum-verified Russian PII detection, prompt injection rules, AES-256-GCM tokenization, and SSE exfiltration protection. The core runs on CPU without `torch` or GPU and ships with a 100% air-gapped `/ui` dashboard.

---

## Быстрый запуск

Требуются Python 3.11+ и [`uv`](https://docs.astral.sh/uv/). Базовая установка включает 6 зависимостей (`fastapi`, `uvicorn`, `httpx`, `pydantic`, `pyyaml`, `cryptography`); ядро работает на CPU без `torch` и `transformers`.

```bash
git clone https://github.com/0mnisl4sh/pokrov.git
cd pokrov
uv sync --locked
uv run pokrov serve
```

### Демонстрационная панель `/ui`

После запуска откройте **`http://127.0.0.1:8080/ui`** (по умолчанию активны встроенный эмулятор `mock-local` и профиль `balanced-152fz`, внешние ключи не требуются):

1. **Live Playground** – проверка произвольного текста или 4 встроенных синтетических сценариев: подсветка найденных спанов, обратимое маскирование, решение маршрутизатора и сработавшие статьи 152-ФЗ и ФСТЭК № 117.
2. **Live Audit и метрики** – лента Zero-Retention событий (хранятся только `HMAC-SHA256` и метаданные) и выгрузка отчётов в DOCX, HTML и CEF.
3. **Политики и профили** – просмотр активной YAML-конфигурации и переключение профиля безопасности в однопроцессном режиме.

![Веб-панель Покров: анти-обход гомоглифов и Base64, обратимое маскирование и нормативные привязки](docs/assets/playground-ui.png)

---

## Текущее состояние и проверки качества (`v0.1.x`)

Все показатели ниже соответствуют текущему состоянию ветки `main` и подтверждаются автотестами в CI:

| Гарантия | Как проверяется | Фактический результат |
| :--- | :--- | :--- |
| Тесты и покрытие | `pytest --cov=pokrov` (`branch = true`) по 31 модулю `src/pokrov/` | **486 автотестов**, **90% branch coverage** (10 857 инструкций, 4 774 ветвления) |
| Типизация и контракты | `mypy --strict` (с `pydantic.mypy`), `ruff` ([`pyproject.toml`](pyproject.toml)) | 0 ошибок; модули разделены через 14 `@runtime_checkable` протоколов `typing.Protocol` и неизменяемые модели Pydantic v2 (`frozen=True`) в [`contracts.py`](src/pokrov/core/contracts.py) |
| Zero-Retention на диске | [`test_e2e_zero_retention_binary_scan_and_cli`](tests/test_e2e_v01_core.py): 20 синтетических образцов ПДн и секретов через живой шлюз + `PRAGMA wal_checkpoint(TRUNCATE)` | **0 совпадений** при побайтном сканировании `.db`, `.db-wal`, `.db-shm`, XML внутри `.docx`, HTML, CEF и логов (включая отсутствие сырых значений `Authorization: Bearer` и `payload.user`) |
| Задержка и защита от ReDoS (слой L1) | Негативные тесты на 100 КБ adversarial-строках и IPv4-логах (12 400+ адресов); замер на 2 000-символьном тексте | Пороги детерминированного слоя L1: `p95 < 15 мс` без кэша и `p95 < 2 мс` при попадании в SHA-256-кэш (типовой замер на CPU: ~4–5 мс / < 0.1 мс) |
| Автономность и XSS-гигиена `/ui` | [`test_ui_static_assets_airgapped_and_xss_safe`](tests/test_ui_dashboard.py) | 0 внешних URL и CDN, строгий CSP (`default-src 'self'`), запрет небезопасных DOM-синков (`innerHTML`, `insertAdjacentHTML`, `eval`, `new Function`) |
| Кросс-платформенный CI | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Полный quality gate на матрице **Linux (`ubuntu-latest`) и Windows (`windows-latest`)**, **Python 3.11 / 3.13** |

Локальный запуск проверок:

```bash
uv sync --locked --group dev
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest --cov=pokrov
```

---

## Архитектура (текущая реализация)

На схеме показаны только подсистемы, уже реализованные и покрытые тестами в репозитории:

```mermaid
flowchart TD
    Clients["Клиенты: OpenAI / Anthropic SDK · RAG · Офлайн /ui"]
    GW["FastAPI Gateway (HTTP / SSE маршруты и /ui)"]
    Quota["TokenBucketQuotaManager (5 лимитов · HTTP 429)"]

    subgraph Pipeline["PokrovDetectionPipeline (CPU, Layer 1 + Layer 2)"]
        Norm["AntiEvasionNormalizer (анти-обход и декодирование)"]
        L1["Layer 1: RuPiiDetector · SecretsDetector · PromptInjectionDetector"]
        Cascade["SHA-256-кэш · Multi-Turn окно · Early-Exit при BLOCK"]
        L2["Layer 2: RuNerDetector · точка подключения ONNX"]
        Norm --> L1 --> Cascade --> L2
    end

    Policy["DeclarativePolicyEngine (выбор действия по профилю)"]
    Vault["InMemoryAesVault (RAM AES-256-GCM · AAD-изоляция)"]
    Router["DataAwareRouter (маршрутизация по резидентности)"]
    SSE["SlidingWindowStreamGuard (SSE демаскирование и блок EchoLeak)"]

    subgraph Audit["Асинхронный аудит (неблокирующие asyncio.Queue)"]
        SQLite["SqliteAuditStore (Zero-Retention WAL · HMAC-SHA256)"]
        SIEM["PokrovSiemExporter (CEF / Syslog / JSONL)"]
        Reports["Отчёты: stdlib DOCX · offline HTML5 · карточки ГОСТ"]
    end

    Clients --> GW --> Quota --> Norm
    L2 --> Policy
    Cascade -.->|"Early-Exit при BLOCK"| Policy
    Policy -->|"mask_reversible"| Vault
    Policy -->|"allow / mask / route_local"| Router
    Policy -->|"block (HTTP 403)"| Clients
    Router --> SSE --> Clients
    Vault -.->|"демаскирование по сессии"| SSE
    GW -.->|"асинхронно"| SQLite
    GW -.->|"асинхронно"| SIEM
    SQLite --> Reports
```

## Реализованные подсистемы

| Подсистема | Ключевые механизмы |
| :--- | :--- |
| **Российские ПДн и секреты (24 категории)** | Контрольные суммы СНИЛС (`mod 101`, с подавлением ложных срабатываний на 11-значных идентификаторах и телефонах `8495…`/`8800…`), ИНН 10/12 (веса ФНС), ОГРН/ОГРНИП, банковских карт (алгоритм Луна, включая «Мир», CVV и срок действия), БИК и счетов ЦБ РФ. Выявление паспортов РФ (серия, контекст, стоп-слова), полисов ОМС, ВУ, госномеров, ФИО и адресов (`RuNerDetector`, опционально `pokrov[ner]` с `natasha`), API-ключей, JWT, PEM, DB URL (энтропия Шеннона) и пользовательских правил из YAML. |
| **Анти-обход (`AntiEvasionNormalizer`)** | Удаление zero-width-, bidi-override-, combining-символов и Unicode-тегов; контекстная нормализация кириллических, латинских, греческих и цифро-буквенных гомоглифов; ограниченное рекурсивное декодирование Base64, Hex и URL-кодирования (`%XX`) с защитой от decode-бомб; склейка разорванных цифр; контекстное преобразование числительных прописью по триггерам («паспорт», «серия», «СНИЛС», «карта», «телефон», «ИНН», «номер») с обратным маппингом координат `map_span()`. |
| **Детекция Prompt Injection и каскадный пайплайн** | Детерминированный `PromptInjectionDetector` (прямые/косвенные инструкции, ролевые, нарративные и «бабушкины» перефразы на RU/EN с негативными тестами против ложных срабатываний) и условный Layer 2 (`RuNerDetector` + точка подключения `pokrov[ml]` ONNX). Early-Exit пропускает Layer 2 только при итоговом `Action.BLOCK` или исчерпании тайм-бюджета. Потокобезопасный LRU SHA-256-кэш с TTL и `multi_turn_window` для атак, разбитых на несколько реплик. |
| **Обратимый Vault и SSE-страж** | `InMemoryAesVault` хранит оригиналы в RAM (AES-256-GCM, TTL 15 мин), отдавая в LLM плейсхолдеры `<PKR:CATEGORY:12-hex-hmac>` с AAD-привязкой к `(principal, session_id, placeholder)`. `SlidingWindowStreamGuard` восстанавливает токены из 1–3-байтовых SSE-чанков и блокирует эксфильтрацию через Markdown/HTML (`![...](url)`, `<img src=...>`, атрибут `alt` > 1024 байт – EchoLeak / CVE-2025-32711). |
| **Маршрутизация и квоты** | `DataAwareRouter` разделяет апстримы по резидентности (`local`: Ollama, vLLM, MockLLM; `ru_cloud`: GigaChat, YandexGPT; `foreign_cloud`: OpenAI, Anthropic), инспектирует и демаскирует `tool_calls`, `tool_use` и `tool_result`. `TokenBucketQuotaManager` применяет 5 лимитов (`max_prompt_chars`, `max_estimated_tokens`, `rpm`, `tpm`, `daily_requests` → HTTP 429); попытки понизить профиль через заголовки или тело запроса отклоняются с HTTP 403. |
| **Zero-Retention аудит, отчёты и SIEM** | Неблокирующий `AuditDispatcher` отделяет аудит от критического пути; `SqliteAuditStore` (WAL) хранит только `HMAC-SHA256`, `masked_preview` и метаданные. Отчёты формируются в `.docx` на чистой стандартной библиотеке Python (`zipfile` + XML) и автономный HTML5 (ГОСТ Р 59709–59712, ГОСТ Р 56545-2015); экспорт в **CEF 0**, **RFC 5424 Syslog** и **JSONL** (KUMA, MaxPatrol SIEM, RuSIEM). |

---

## Подключение клиентов, CLI и профили политик

В [`policy.example.yaml`](policy.example.yaml) настроены три встроенных профиля:

| Профиль | Назначение | ПДн | Секреты и инъекции | Внешние облака |
| :--- | :--- | :--- | :--- | :--- |
| `dev-audit` | Теневой аудит без блокировок | `flag` | `flag` | Разрешены |
| `balanced-152fz` | Баланс защиты и удобства (по умолчанию) | `mask_reversible` (Vault) | `block` | Разрешены |
| `strict-fstec-117` | Строгий контур ФСТЭК № 117 | `route_local` | `block` | Запрещены |

Подключение приложений и сервисов к локальному шлюзу:

- OpenAI SDK и совместимые клиенты: `base_url="http://127.0.0.1:8080/v1"` (`/v1/chat/completions`, `/v1/models`)
- Anthropic SDK и Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (`/v1/messages`)
- Проверка RAG-контекста: `POST http://127.0.0.1:8080/v1/inspect/context`
- Проверка живости процесса: `GET http://127.0.0.1:8080/healthz`

Запуск со своим конфигом и экспорт отчётов из CLI (флаг `-c` передаётся до подкоманды; поддерживаются `docx`, `html`, `cef`, `jsonl`):

```bash
uv run pokrov -c policy.example.yaml serve --profile strict-fstec-117
uv run pokrov report --format docx --output pokrov-report.docx
```

---

## План развития (Roadmap до v1.0)

Весь функционал проекта (включая кластерный режим) разрабатывается как полностью открытое ПО под лицензией Apache-2.0. Ниже зафиксированы запланированные этапы перехода от локального MVP к промышленной и экспериментально верифицированной системе (перечисленные ниже компоненты ещё **не реализованы**; соответствующие CLI-подкоманды пока возвращают код выхода `2`).

### Этап 1. Контейнеризация и наблюдаемость
- Multi-stage `Dockerfile` (облегчённая цель `pokrov:slim` < 200 МБ, non-root `10001:10001`, read-only rootfs, `HEALTHCHECK`), эндпоинт готовности `/readyz` и корректный graceful shutdown.
- `docker-compose.yml` с базовым запуском (`pokrov` + `mock-local`) и профилями `ollama`, `open-webui`, `redis`, `postgres`, `monitoring`.
- Базовые манифесты Kubernetes (`deploy/k8s/base/`: Deployment с hardened `securityContext`, Service, ConfigMap, Secret, PDB, HPA).
- Структурированное JSON-логирование в `stdout` с корреляцией `request_id` и Zero-Retention скрабом ошибок валидации HTTP 422 / 500; метрики Prometheus `/metrics` (extra `[metrics]`, без персональных лейблов) и дашборд Grafana.

### Этап 2. Горизонтальное масштабирование и кластерный режим
- Обратно совместимое добавление асинхронных протоколов (`AsyncVaultBackend`, `AsyncAuditStore`, `AsyncQuotaManager`) рядом с существующими синхронными интерфейсами в `contracts.py`.
- Общий менеджер ключей `VaultKeyring` (мастер-ключи из env / K8s Secret, HKDF-вывод ключей AES и HMAC, ротация по `key_id`, ключ никогда не хранится в Redis).
- Распределённый `RedisAesVault` (extra `[redis]`, `redis.asyncio`, TLS, TTL, хранение только AES-GCM шифротекста и пакетная предзагрузка сессии на старте SSE-стрима).
- Атомарный `RedisQuotaManager` (Lua token bucket `EVALSHA`, профильная политика деградации при недоступности Redis) и `PostgresAuditStore` (extra `[postgres]`, Apache-2.0 драйвер `asyncpg`, SQL-агрегаты статистики).
- Запуск в несколько воркеров (`workers > 1`) и сквозной интеграционный CI-тест с двумя репликами, Redis и PostgreSQL.

### Этап 3. Методика оценки качества (`pokrov bench`) и ML-слой (Layer 2 ONNX)
- **Открытый бенчмарк `pokrov bench`:** единый JSONL-формат, детерминированный синтетический генератор (≥ 1 000 кейсов: валидные РФ-ПДн с контрольными суммами, обходы, RU/EN инъекции, multi-turn и чистые тексты для FPR), загрузчики открытых датасетов (`just-ai/jayguard-ner-benchmark`, открытые наборы PI с пиннингом ревизии и SHA-256 без коммита сырых данных), сравнительный HTTP-режим и регрессионный CI-gate.
- **Собственная ONNX-модель детекции Prompt Injection (План А) и fallback (План Б):** оффлайн дообучение компактного энкодера (`rubert-tiny2` / `mDeBERTa-v3`) на RU/EN наборах при строгом разделении train/val/test (без утечки тестового бенчмарка) и экспорт в ONNX (fp32/INT8); сравнительный эксперимент на CPU против открытых ONNX-моделей (`mDeBERTa`, `gliner-guard-uniencoder-onnx`) без добавления `torch` в runtime-зависимости шлюза.
- Интеграция Layer 2 в выделенном threadpool со скользящим окном (> 512 токенов) и профильной политикой тайм-бюджета (`skip` / `flag` / `route_local` / `block`), отдельный air-gapped Docker-образ `pokrov:ml` с проверкой SHA-256 весов, оценка словарного NER для ФИО строчными и публикация раздельных цифр качества и latency (`L1` vs `L1+L2`).

### Этап 4. Защита AI-агентов, IDE и аудит инфраструктуры
- **MCP Agent Firewall (`pokrov mcp`):** прозрачный прокси по `stdio` (NDJSON) и Streamable HTTP/SSE; YAML/RBAC-контроль `tools/call`, валидация SQL (read-only `SELECT`), защита от path traversal / symlinks / SSRF, Human-in-the-Loop подтверждение рискованных вызовов в `/ui` (с очередью в Redis в кластере), санитизация ответов инструментов и встроенный `safe_read_file`.
- **Universal IDE Guard (`pokrov hook` / `protect` / `watch` / `restore`):** stdlib-парсер `.docx`/`.xlsx`/текстовых файлов и опциональный `.pdf`, pre-read/pre-tool хуки для Claude Code, Cursor, Windsurf и Codex CLI (с защитой от обхода через Bash), санитизированные зеркала документов `.pokrov/sanitized/` с локальным восстановлением и синхронизация ignore-файлов.
- **AI Infrastructure Auditor (`pokrov audit`):** статический сканер небезопасной сериализации моделей (`.pkl`/`.pt`/`.pth`/`.bin`) через `pickletools` без исполнения кода (п. 3.18 методического документа ФСТЭК), правила `AI001–AI020` для конфигов AI-стека (Ollama, vLLM, OpenWebUI, LiteLLM, векторные БД, MCP-конфиги, Redis/PostgreSQL), вывод в `text` / `json` / `SARIF 2.1.0` и паспорта уязвимостей по ГОСТ Р 56545-2015.

### Этап 5. Противодействие Shadow AI, red-team и производительность
- Референсная архитектура закрытия теневого ИИ (блокировка публичных LLM-доменов на периметре + корпоративный Open WebUI через Покров + IDE-хуки и MCP) и R&D-оценка браузерного расширения.
- Регрессионный red-team набор (`tests/test_red_team.py`), упаковка v1.0 (PyPI, `airgap-bundle.tar.gz`, CycloneDX SBOM), демонстрационный стенд и самооценка по ГОСТ Р 56939-2024 (РБПО).
- Нагрузочное профилирование (`py-spy`), оптимизация Python-стека (`uvloop`, `orjson`, пулы `httpx`), выделение black-box HTTP контрактных тестов и принимаемое строго по замерам решение о возможном выносе критического пути прокси на Go (при требованиях > 1 000 RPS на узел).

---

## Лицензия и юридический дисклеймер

Распространяется под лицензией [Apache-2.0](LICENSE).

> Покров (Pokrov) является инструментом технической поддержки и автоматизации мер защиты информации при использовании технологий ИИ. Продукт не является сертифицированным СЗИ и не заменяет аттестацию информационной системы; нормативные привязки (152-ФЗ, КоАП РФ ст. 13.11, Приказ ФСТЭК № 117, ГОСТ Р 59709–59712, ГОСТ Р 56545-2015) носят справочный характер и подлежат верификации по модели угроз и политике безопасности организации.
>
> Источник: `LEGAL_DISCLAIMER` в [`src/pokrov/core/compliance_map.py`](src/pokrov/core/compliance_map.py).
