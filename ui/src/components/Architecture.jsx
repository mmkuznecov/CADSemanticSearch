import { useEffect, useState } from "react";
import { ArrowUpRight, Search, ZoomIn, ZoomOut } from "lucide-react";

// draw.io preserves the cell IDs in the SVG export, including connectors.
const vectors = [
  "query-vectors",
  "embed",
  "lookup",
  "faiss",
  "rescore",
  "fusion",
];
const direct = ["direct", "skip-label"];
const surface = ["shortlist", "refine", "rerank"];
const sizes = ["query-size", "dimensions", "only-size"];
const routes = [
  {
    title: "Все пути",
    description:
      "Выберите режим, чтобы проследить путь запроса. Внизу показан поиск по форме с уточнением.",
    inactive: [],
  },
  {
    title: "Форма с ICP",
    description:
      "FAISS находит кандидатов. Для первых 20 система совмещает поверхности и уточняет порядок по расстоянию Chamfer.",
    inactive: [...direct, ...sizes],
  },
  {
    title: "Форма без ICP",
    description:
      "Порядок определяет взвешенное сходство признаков. Сравнить поверхности выбранной пары можно и после поиска.",
    inactive: [...surface, ...sizes],
    options: { refine: false },
  },
  {
    title: "Габариты",
    description:
      "Система сравнивает три размера в миллиметрах. У деталей одинакового размера могут отличаться отверстия и форма.",
    inactive: [...vectors, ...surface, ...direct],
    options: { mode: "dimensions", refine: false },
  },
];

export default function Architecture({ onExample }) {
  const [route, select] = useState(routes[0]);
  const [zoom, setZoom] = useState(false);
  const [diagram, loaded] = useState(null);

  useEffect(() => {
    if (!diagram) return;
    const cells = route.inactive
      .map((id) => diagram.querySelector(`[data-cell-id="${id}"]`))
      .filter(Boolean);
    for (const cell of cells) cell.style.opacity = "0.2";
    return () => {
      for (const cell of cells) cell.style.removeProperty("opacity");
    };
  }, [diagram, route]);

  return (
    <>
      <div className="title">
        <h1>Архитектура CADFind</h1>
        <div className="row diagram-actions">
          <button
            className="subtle"
            aria-pressed={zoom}
            onClick={() => setZoom(!zoom)}
          >
            {zoom ? <ZoomOut /> : <ZoomIn />} {zoom ? "Целиком" : "Увеличить"}
          </button>
          <a
            className="subtle"
            target="_blank"
            rel="noopener"
            href="/project_scheme.svg"
          >
            Открыть SVG <ArrowUpRight />
          </a>
        </div>
      </div>
      <section className="panel">
        <div className="routes">
          <div className="tabs" role="group" aria-label="Путь запроса">
            {routes.map((r) => (
              <button
                key={r.title}
                className={route === r ? "on" : ""}
                aria-pressed={route === r}
                onClick={() => select(r)}
              >
                {r.title}
              </button>
            ))}
          </div>
          {onExample && (
            <button
              className="primary"
              onClick={() => onExample(route.options)}
            >
              <Search />{" "}
              {route.options ? "Искать по FL-101" : "Повторить пример FL-101"}
            </button>
          )}
          <p aria-live="polite">{route.description}</p>
        </div>
        <div className={zoom ? "diagram zoom" : "diagram"}>
          <object
            type="image/svg+xml"
            data="/project_scheme.svg"
            onLoad={(event) => loaded(event.currentTarget.contentDocument)}
            aria-label="Подготовка каталога, поиск и сравнение деталей в CADFind"
          >
            <a href="/project_scheme.svg">Схема поиска CADFind</a>
          </object>
        </div>
      </section>
    </>
  );
}
