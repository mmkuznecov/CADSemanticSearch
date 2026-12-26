# Проверка CADFind перед отправкой изменений

Запускайте команды из корня репозитория. Для тестов STEP и IGES нужна сборка с поддержкой Open CASCADE.

```bash
uv sync --locked --python 3.12 --extra cad
uv run --no-sync black --check .
uv run --no-sync ruff check
uv run --no-sync ty check
uv run --no-sync vulture
uv run --no-sync pytest -q
npm --prefix ui ci
npm --prefix ui run lint
npm --prefix ui run format:check
npm --prefix ui run build
```

Black и Prettier проверяют форматирование. Ruff и ESLint находят ошибки и неиспользуемые импорты. Vulture ищет неиспользуемый Python-код с уверенностью от 80%, Knip проверяет файлы, экспорты и зависимости интерфейса.

Статический анализатор ty допускает отсутствие опциональных пакетов для нейросети и графиков. Нативные привязки OCP проверяются тестами импорта STEP и IGES. Во время работы beartype проверяет типы аргументов и результатов при нормализации сеток и выборке точек на поверхности.

Следующая команда ищет повторяющиеся блоки от 7 строк и 75 токенов.

```bash
npx --yes jscpd@4.3.0 api common dataset embedders evaluation indexer scripts tests ui/src ui/tests --min-lines 7 --min-tokens 75 --reporters console
```

## Браузерный тест

Запустите [локальное демо](../README.md#локальное-демо) и выполните в другом терминале `npm --prefix ui run test:demo`. При отсутствии Chromium из Playwright тест попробует запустить установленный Google Chrome. Тест проверяет исходный запрос, исключение оригинала, фильтр проходов, веса, CSV, сравнение, поиск по габаритам и мобильную вёрстку.

Если оба браузера отсутствуют, установите Chromium командой `cd ui && npx playwright install chromium`. Для явного выбора Chrome укажите `CAD_BROWSER=chrome`. Адрес демо задаётся через `CAD_DEMO_URL`. GitHub Actions выполняет проверки Python, сборку UI и тест в Chromium при отправке изменений и создании pull request.
