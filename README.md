# Покров (Pokrov) — Open-Source AI Security Gateway

[![CI](https://github.com/0mnisl4sh/pokrov/actions/workflows/ci.yml/badge.svg)](https://github.com/0mnisl4sh/pokrov/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2EA44F)](LICENSE)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-1E40AF)](pyproject.toml)
[![ruff](https://img.shields.io/badge/linter-ruff-D7FF64?labelColor=261230)](pyproject.toml)
[![UI: Air-Gapped](https://img.shields.io/badge/UI-100%25%20air--gapped-0F766E)](src/pokrov/ui/routes.py)

**Покров (v0.1)** — CPU-first AI Security Gateway с Zero-Retention аудитом, который встаёт прозрачным прокси перед OpenAI/Anthropic-совместимыми LLM и RAG-конвейерами: выявляет российские ПДн, секреты и prompt-инъекции до выхода трафика наружу, обратимо маскирует данные или маршрутизирует запрос в локальный/российский контур и включает 100% офлайн веб-панель `/ui`, работающую из коробки без API-ключей.

Сотрудники и AI-агенты ежедневно отправляют во внешние LLM договоры с ПДн, код с API-ключами и ответы инструментов. В российской юрисдикции это создаёт прямые риски по **152-ФЗ** (включая запрет первичной записи ПДн в зарубежные БД по ч. 5 ст. 18 в ред. 23-ФЗ и повышенные штрафы по ст. 13.11 КоАП РФ в ред. 420-ФЗ) и требует технического контроля входящего и исходящего трафика, квотирования и регистрации событий безопасности по **Приказу ФСТЭК № 117** (разд. 3.18 методического документа ФСТЭК).

> **English summary:** Pokrov (v0.1) is a CPU-first, zero-retention AI Security Gateway (OpenAI/Anthropic reverse proxy and RAG checkpoint) with checksum-verified Russian PII detection, in-memory AES-256-GCM tokenization, and SSE protection against EchoLeak-style exfiltration. It requires no `torch` or GPU and includes a 100% air-gapped `/ui` playground that runs without API keys.

## Быстрый старт за 30 секунд

Требуются Python 3.11+ и [`uv`](https://docs.astral.sh/uv/). Базовая установка включает 6 зависимостей (`fastapi`, `uvicorn`, `httpx`, `pydantic`, `pyyaml`, `cryptography`); шлюз работает на CPU без `torch` и `transformers`.

```bash
git clone https://github.com/0mnisl4sh/pokrov.git
cd pokrov
uv sync --locked
uv run pokrov serve
```

### Попробовать Live Playground

Откройте **`http://127.0.0.1:8080/ui`** в браузере (по умолчанию активны встроенный эмулятор LLM `mock-local` и профиль `balanced-152fz`):

1. **Live Playground** — запустите один из 4 готовых синтетических сценариев и посмотрите подсвеченные фрагменты (спаны), обратимое маскирование, решение маршрутизатора и сработавшие статьи 152-ФЗ и ФСТЭК № 117.
2. **Live Audit и метрики** — проверьте Zero-Retention ленту событий (только `HMAC-SHA256` и метаданные) и скачайте отчёт в нужном формате.
3. **Политики и профили** — переключите активный профиль и просмотрите итоговую YAML-конфигурацию.

![Live Playground Покров: анти-обход гомоглифов и Base64, обратимое маскирование и нормативные привязки](docs/assets/playground-ui.png)

## Инженерное качество и проверки

| Гарантия | Как проверяется | Результат / порог |
| :--- | :--- | :--- |
| Тесты и покрытие | `pytest --cov=pokrov` (`branch = true`) по 31 модулю `src/pokrov/` | 312 автотестов, **90% branch coverage** (9 576 инструкций, 4 144 ветвления) |
| Типизация и контракты | `mypy --strict` (с плагином `pydantic.mypy`), `ruff` ([`pyproject.toml`](pyproject.toml)) | 0 ошибок; изоляция модулей через 14 `@runtime_checkable`-интерфейсов `typing.Protocol` и модели Pydantic v2 (`frozen=True`) в [`contracts.py`](src/pokrov/core/contracts.py) |
| Zero-Retention на диске | [`test_e2e_zero_retention_binary_scan_and_cli`](tests/test_e2e_v01_core.py): 20 синтетических образцов ПДн и секретов через живой шлюз + `PRAGMA wal_checkpoint(TRUNCATE)` | **0 совпадений** при побайтном скане `.db`, `.db-wal`, `.db-shm`, XML внутри `.docx`, HTML, CEF и логов (включая отсутствие сырых значений `Authorization: Bearer` и `payload.user`) |
| Линейные regex-шаблоны и задержка | Тесты без ReDoS на 100 КБ специально сформированных (adversarial) строк и IPv4-логов (12 400+ адресов); замер на 2000-символьном русском тексте | Пороги задержки пайплайна: `p95 < 15 мс` без кэша и `p95 < 2 мс` при попадании в SHA-256-кэш (типовой замер на CPU: ~4–5 мс / < 0.1 мс) |
| Air-Gap и XSS-гигиена `/ui` | [`test_ui_static_assets_airgapped_and_xss_safe`](tests/test_ui_dashboard.py) | 0 внешних URL и CDN, строгий CSP (`default-src 'self'`), запрет небезопасных DOM-синков (`innerHTML`, `eval`) |
| Кросс-платформенный CI | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Полный quality gate на матрице **Linux (`ubuntu-latest`) и Windows (`windows-latest`)**, **Python 3.11 / 3.13** |

Локальный запуск проверок:

```bash
uv sync --locked --group dev
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest --cov=pokrov
```

## Архитектура (v0.1)

На схеме показаны только компоненты, реализованные и покрытые тестами в **v0.1**:

```mermaid
flowchart TD
    Clients["Клиенты: OpenAI / Anthropic SDK · RAG · Офлайн /ui"]
    GW["FastAPI Gateway (HTTP / SSE маршруты и /ui)"]
    Quota["TokenBucketQuotaManager (5 лимитов · HTTP 429)"]

    subgraph Pipeline["PokrovDetectionPipeline (CPU-first)"]
        Norm["AntiEvasionNormalizer (анти-обход и декодирование)"]
        L1["Layer 1: RuPiiDetector · SecretsDetector · PromptInjectionDetector"]
        Cascade["SHA-256-кэш · Multi-Turn окно · Early-Exit при BLOCK"]
        L2["Layer 2: RuNerDetector · опц. ONNX-хук"]
        Norm --> L1 --> Cascade --> L2
    end

    Policy["DeclarativePolicyEngine (выбор действия по профилю)"]
    Vault["InMemoryAesVault (RAM AES-256-GCM · AAD-изоляция)"]
    Router["DataAwareRouter (маршрутизация по резидентности)"]
    SSE["SlidingWindowStreamGuard (SSE демаскирование и блок EchoLeak)"]

    subgraph Audit["Dual-Layer Async Audit (неблокирующие asyncio.Queue)"]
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

## Что внутри (v0.1)

| Подсистема | Ключевые механизмы |
| :--- | :--- |
| **Российские ПДн и секреты (24 категории)** | Контрольные суммы СНИЛС (`mod 101`), ИНН 10/12 (веса ФНС), ОГРН/ОГРНИП, банковских карт (алгоритм Луна, включая «Мир», а также CVV и срок действия), БИК и счетов ЦБ РФ. Выявление паспортов РФ (серия, контекст и стоп-слова), полисов ОМС, ВУ, госномеров, ФИО и адресов (`RuNerDetector`, опционально `pokrov[ner]` с `natasha`), API-ключей, JWT, PEM, DB URL (энтропия Шеннона) и совпадений по regex из YAML. |
| **Анти-обход (`AntiEvasionNormalizer`)** | Удаление zero-width-, bidi-override-, combining-символов и Unicode-тегов; контекстная нормализация кириллических, латинских, греческих и цифро-буквенных гомоглифов без порчи обычного текста и госномеров; ограниченное рекурсивное декодирование Base64, Hex и URL-кодирования (`%XX`) с защитой от decode-бомб, обратным маппингом координат `map_span()` и склейкой разорванных цифр. |
| **Каскадный пайплайн (`PokrovDetectionPipeline`)** | Детерминированный Layer 1 и условный Layer 2 (`RuNerDetector` и опциональный `pokrov[ml]` ONNX-хук): Early-Exit пропускает Layer 2 только при итоговом `Action.BLOCK` или исчерпании тайм-бюджета, не ослабляя маскирование ФИО и адресов. Потокобезопасный LRU SHA-256-кэш с TTL ускоряет обработку повторяющихся системных промптов, а `multi_turn_window` ловит ПДн и инъекции, разбитые на несколько реплик. |
| **RAM Vault и SSE-страж (`InMemoryAesVault`, `SlidingWindowStreamGuard`)** | При обратимой токенизации оригиналы хранятся в RAM (AES-256-GCM, TTL 15 мин), а в LLM уходят плейсхолдеры `<PKR:CATEGORY:12-hex-hmac>`; привязка AAD к `(principal, session_id, placeholder)` исключает расшифровку из другой сессии. Потоковый страж восстанавливает токены из 1–3-байтовых SSE-чанков и обрывает эксфильтрацию через Markdown и HTML (`![...](url)`, `<img src=...>`, атрибут `alt` > 1024 байт — EchoLeak / CVE-2025-32711). |
| **Маршрутизация и квоты (`DataAwareRouter`, `TokenBucketQuotaManager`)** | Разделение апстримов по резидентности (`local`: Ollama, vLLM, MockLLM; `ru_cloud`: GigaChat, YandexGPT; `foreign_cloud`: OpenAI, Anthropic), инспекция и демаскирование `tool_calls`, `tool_use` и `tool_result`. Квотирование по 5 лимитам (`max_prompt_chars`, `max_estimated_tokens`, `rpm`, `tpm`, `daily_requests` → HTTP 429); попытки понизить строгость профиля через заголовки или тело запроса блокируются с HTTP 403. |
| **Zero-Retention аудит, отчёты и SIEM (`SqliteAuditStore`, `PokrovSiemExporter`)** | Неблокирующий `AuditDispatcher` отделяет аудит от критического пути LLM; SQLite WAL хранит только солёный `HMAC-SHA256`, `masked_preview` и метаданные. Отчёты формируются в `.docx` на чистой стандартной библиотеке Python (`zipfile` + XML без `python-docx` и `lxml`) и автономный HTML5 (ГОСТ Р 59709–59712, ГОСТ Р 56545-2015); события экспортируются в **CEF 0**, **RFC 5424 Syslog** и **JSONL** (Kaspersky KUMA, MaxPatrol SIEM, RuSIEM). |

## Подключение, CLI и профили политик

В [`policy.example.yaml`](policy.example.yaml) настроены три встроенных профиля:

| Профиль | Назначение | ПДн | Секреты и инъекции | Внешние облака |
| :--- | :--- | :--- | :--- | :--- |
| `dev-audit` | Теневой аудит без блокировок | `flag` | `flag` | Разрешены |
| `balanced-152fz` | Баланс защиты и удобства (по умолчанию) | `mask_reversible` (Vault) | `block` | Разрешены |
| `strict-fstec-117` | Строгий контур ФСТЭК № 117 | `route_local` | `block` | Запрещены |

Drop-in подключение приложений к локальному шлюзу:

- OpenAI SDK и совместимые клиенты: `base_url="http://127.0.0.1:8080/v1"` (`/v1/chat/completions`, `/v1/models`)
- Anthropic SDK и Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (`/v1/messages`)
- Проверка RAG-контекста: `POST http://127.0.0.1:8080/v1/inspect/context`
- Healthcheck: `GET http://127.0.0.1:8080/healthz`

Запуск со своим конфигом и экспорт отчётов из CLI (флаг `-c` передаётся до подкоманды; поддерживаются форматы `docx`, `html`, `cef`, `jsonl`):

```bash
uv run pokrov -c policy.example.yaml serve --profile strict-fstec-117
uv run pokrov report --format docx --output pokrov-report.docx
```

## Roadmap (v0.2 — в разработке)

Контракты и `Protocol`-интерфейсы для модулей ниже уже зафиксированы в [`contracts.py`](src/pokrov/core/contracts.py); их CLI-подкоманды пока возвращают код выхода `2`:

| Модуль | CLI `[planned]` | Назначение |
| :--- | :--- | :--- |
| **MCP Agent Firewall** | `pokrov mcp` | Прокси для MCP-серверов по `stdio` (NDJSON) и HTTP: RBAC по инструментам, read-only SQL, защита от path traversal и SSRF, санитизация ответов и ручное подтверждение рискованных операций (HITL). |
| **Universal IDE Guard** | `pokrov protect` / `watch` / `restore` / `hook` | Синхронизация ignore-правил, санитизированные зеркала локальных документов, мониторинг изменений файлов и хуки `PreToolUse` / `beforeReadFile` для Claude Code, Cursor, Windsurf и Codex. |
| **AI Infrastructure Auditor** | `pokrov audit` | Статический сканер конфигов ИИ-инфраструктуры и файлов моделей (`pickletools` без `pickle.load`), вывод `text` / `json` / `sarif` и паспорта уязвимостей по ГОСТ Р 56545-2015. |
| **Synthetic Evaluation Benchmarks** | `pokrov bench` | Воспроизводимая оценка Precision/Recall/F1, устойчивости к техникам обхода и задержки на синтетических наборах данных. |

## Лицензия и юридический дисклеймер

Распространяется под лицензией [Apache-2.0](LICENSE).

> Покров (Pokrov) является инструментом технической поддержки и автоматизации мер защиты информации при использовании технологий ИИ. Продукт не является сертифицированным СЗИ и не заменяет аттестацию информационной системы; нормативные привязки (152-ФЗ, КоАП РФ ст. 13.11, Приказ ФСТЭК № 117, ГОСТ Р 59709–59712, ГОСТ Р 56545-2015) носят справочный характер и подлежат верификации по модели угроз и политике безопасности организации.
>
> Источник: `LEGAL_DISCLAIMER` в [`src/pokrov/core/compliance_map.py`](src/pokrov/core/compliance_map.py).
