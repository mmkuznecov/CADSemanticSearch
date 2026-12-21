import { useState, useRef, useEffect } from "react";
import {
  Box,
  Boxes,
  ChevronDown,
  CloudUpload,
  Cuboid,
  Expand,
  FileBox,
  FolderOpen,
  Grid3x3,
  Layers,
  Mouse,
  Network,
  RotateCcw,
  Search,
  Settings2,
  Shapes,
  Upload,
  X,
  LoaderCircle,
  Clock3,
  ScanLine,
} from "lucide-react";
import { labels, modes } from "./constants";
import { request, catalogQuery } from "./utils/api";
import useMesh from "./hooks/useLocalMesh";
import useFeatureData from "./hooks/useFeatureData";
import MeshCanvas from "./components/MeshCanvas";
import FeatureControls from "./components/FeatureControls";
import FeatureMapView from "./components/FeatureMapView";
import Review from "./components/Review";
import { SearchCsv } from "./components/Csv";
import WeightEditor from "./components/WeightEditor";
import Architecture from "./components/Architecture";
import Compare from "./components/Compare";
import ResultCard, { Preview } from "./components/ResultCard";

const defaults = { k: 10, mode: "shape", refine: true, embedder: "fused" };
const sample = {
  model_id: "FL-101",
  name: "Фланец с буртом",
  mesh_url: "/model/FL-101/mesh",
};
function searchParams(options, sourceId) {
  const { weights, ...params } = options;
  params.exclude_source = Boolean(sourceId && options.exclude_source);
  params.same_genus = Boolean(
    options.same_genus && !["partial", "dimensions"].includes(options.mode),
  );
  if (weights && options.mode === "shape" && options.embedder === "fused")
    params.weights = JSON.stringify(weights);
  return params;
}
function IconButton({ label, children, ...props }) {
  return (
    <button title={label} aria-label={label} className="icon" {...props}>
      {children}
    </button>
  );
}
function Catalog({ choose }) {
  const [tab, select] = useState("models");
  const [pair, openPair] = useState();

  const [q, type] = useState(""),
    [offset, move] = useState(0),
    [data, set] = useState(),
    [error, fail] = useState("");
  useEffect(() => {
    const ctrl = new AbortController();
    request(
      "/model?q=" + encodeURIComponent(q) + "&offset=" + offset + "&limit=24",
      null,
      ctrl.signal,
    )
      .then(set)
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    return () => ctrl.abort();
  }, [offset, q]);
  return (
    <>
      {!pair && (
        <div className="title">
          <h1>Каталог {tab === "models" && <em>{data?.count}</em>}</h1>
          <div className="tabs" role="group" aria-label="Раздел каталога">
            {Object.entries({
              models: "Модели",
              pairs: "Дубликаты",
              history: "Оценки",
            }).map(([key, label]) => (
              <button
                key={key}
                className={tab === key ? "on" : ""}
                aria-pressed={tab === key}
                onClick={() => select(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
      {tab === "models" ? (
        <>
          <div className="catalog-tools">
            <p>Выберите деталь для поиска аналогов.</p>
            <input
              type="search"
              placeholder="Название или ID"
              value={q}
              onChange={(e) => {
                move(0);
                type(e.target.value);
              }}
            />
          </div>
          <div className="catalog">
            {data?.models.map((m) => (
              <button
                key={m.model_id}
                className="panel"
                onClick={() => choose(m)}
              >
                <Preview model={m} />
                <strong>{m.name}</strong>
                <small>
                  {m.model_id} · {m.n_faces.toLocaleString("ru-RU")} граней
                </small>
              </button>
            ))}
          </div>
          {error || (data?.count === 0 && "Нет совпадений")}
          {data?.count > 24 && (
            <div className="line">
              <button disabled={!offset} onClick={() => move(offset - 24)}>
                Назад
              </button>
              <button
                disabled={offset + 24 >= data.count}
                onClick={() => move(offset + 24)}
              >
                Дальше
              </button>
            </div>
          )}
        </>
      ) : (
        <Review
          key={tab}
          history={tab === "history"}
          choose={choose}
          pair={pair}
          open={openPair}
        />
      )}
    </>
  );
}

function pageFromHash() {
  return window.location.hash === "#architecture" ? "scheme" : "search";
}
export default function App() {
  const [page, go] = useState(pageFromHash),
    [health, ready] = useState(),
    [count, total] = useState(0);
  const [query, setQuery] = useState(),
    [run, setRun] = useState(),
    [item, compare] = useState();
  const [busy, wait] = useState(false),
    [error, fail] = useState(""),
    [settings, set] = useState(defaults);
  const [tab, view] = useState("model"),
    [advanced, toggle] = useState(false),
    [wire, lines] = useState(false);
  const [channel, setChannel] = useState("SA"),
    [resolution, setResolution] = useState(16);
  const [reset, resetCam] = useState(0),
    [wide, expand] = useState(false),
    [drag, dragging] = useState(false);
  const upload = useRef(),
    pending = useRef();
  const mesh = useMesh(query?.file);
  const feat = useFeatureData({
    file: query?.file,
    enabled: tab === "feat" && page === "search" && !item,
    resolution,
  });
  function navigate(id) {
    if (id === "scheme" || window.location.hash === "#architecture") {
      const url = new URL(window.location.href);
      url.hash = id === "scheme" ? "architecture" : "";
      window.history.replaceState(null, "", url);
    }
    go(id);
    compare(null);
    expand(false);
    toggle(false);
  }
  async function start(input, opts = settings) {
    if (!input) return;
    pending.current?.abort();
    const ctrl = new AbortController();
    pending.current = ctrl;
    const { signal } = ctrl;
    navigate("search");
    wait(true);
    fail("");
    setRun(null);
    try {
      const next = input.mesh_url ? await catalogQuery(input, signal) : input;
      if (signal.aborted) return;
      if (next.file.size > 64 * 1024 * 1024)
        throw Error("Максимальный размер файла 64 МБ");
      if (next !== query) {
        view("model");
        lines(false);
        resetCam((v) => v + 1);
      }
      setQuery(next);
      const params = searchParams(opts, next.id);
      const res = await request(
        "/search/upload",
        {
          file: next.file,
          ...params,
          ...(next.id ? { source_id: next.id } : {}),
        },
        signal,
      );
      if (!signal.aborted) setRun({ ...res, ...params });
    } catch (e) {
      if (!signal.aborted) fail(e.message);
    } finally {
      if (!signal.aborted) wait(false);
    }
  }
  const choose = (m, options = defaults) => {
    set(options);
    start(m, options);
  };
  useEffect(() => {
    const ctrl = new AbortController();
    request("/health", null, ctrl.signal)
      .then((h) => {
        ready(h);
        if (h.status !== "ok")
          throw Error("Загрузите каталог и соберите индексы. См. README.");
        return request("/model?limit=1", null, ctrl.signal);
      })
      .then((d) => total(d.count))
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    const escape = (e) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        compare(null);
        expand(false);
        toggle(false);
      }
    };
    const syncPage = () => navigate(pageFromHash());
    window.addEventListener("hashchange", syncPage);
    window.addEventListener("keydown", escape);
    return () => {
      ctrl.abort();
      pending.current?.abort();
      window.removeEventListener("hashchange", syncPage);
      window.removeEventListener("keydown", escape);
    };
  }, []);
  useEffect(() => {
    if (
      page === "search" &&
      health?.status === "ok" &&
      health.demo &&
      !pending.current
    )
      choose(sample);
  }, [page, health]);
  const add = (f) => {
    if (f) start({ file: f, title: f.name });
  };
  const info = run?.query;
  const current = searchParams(settings, query?.id);
  const changed =
    run &&
    (run.weights !== current.weights ||
      Object.keys(current).some((key) => current[key] !== run[key]));
  const warning = error || mesh.error || feat.error?.message;
  return (
    <div
      className="app"
      onDragOver={(e) => {
        e.preventDefault();
        dragging(true);
      }}
      onDrop={(e) => {
        e.preventDefault();
        dragging(false);
        add(e.dataTransfer.files[0]);
      }}
    >
      <header>
        <div className="wrap bar">
          <button className="brand" onClick={() => navigate("search")}>
            <span>
              <Boxes />
            </span>
            CADFind
          </button>
          <nav>
            {[
              ["search", "Поиск", Search],
              ["catalog", "Каталог", Layers],
              ["scheme", "Архитектура", Network],
            ].map(([id, title, I]) => (
              <button
                key={id}
                className={page === id ? "current" : ""}
                onClick={() => navigate(id)}
              >
                <I />
                {title}
              </button>
            ))}
          </nav>
          <div className="status">
            <i className={health?.status === "ok" ? "online" : ""} />
            {health?.status === "ok"
              ? (health.demo ? "Демо" : "Каталог") +
                " · " +
                count.toLocaleString("ru-RU") +
                " мод."
              : "Нет индекса"}
          </div>
        </div>
      </header>
      <input
        type="file"
        hidden
        ref={upload}
        accept=".stl,.obj,.ply,.stp,.step,.igs,.iges"
        onChange={(e) => {
          add(e.target.files[0]);
          e.target.value = "";
        }}
      />
      {drag && (
        <div className="drop" onDragLeave={() => dragging(false)}>
          Отпустите файл для поиска
        </div>
      )}
      <main className="wrap">
        {page === "catalog" ? (
          <Catalog choose={choose} />
        ) : page === "scheme" ? (
          <Architecture
            onExample={
              health?.demo
                ? (options) => choose(sample, { ...defaults, ...options })
                : null
            }
          />
        ) : item ? (
          <Compare
            {...{
              item,
              query,
              geometry: mesh.geometry,
              choose,
              run,
              rank: run.results.indexOf(item) + 1,
            }}
            back={() => compare(null)}
          />
        ) : (
          <>
            <div className="title">
              <h1>Поиск деталей</h1>
              <div className="row">
                {health?.demo && (
                  <button className="subtle" onClick={() => choose(sample)}>
                    <RotateCcw /> Пример
                  </button>
                )}
                <button
                  className="primary"
                  onClick={() => upload.current.click()}
                >
                  <Upload /> Загрузить модель
                </button>
              </div>
            </div>
            {warning && (
              <div className="error" role="alert">
                {warning}
              </div>
            )}
            <div className="columns">
              <section className={"panel model " + (wide ? "wide" : "")}>
                <div className="line modelhead">
                  <span className="fileIcon">
                    <FileBox />
                  </span>
                  <div className="file">
                    <h2>{query?.title || "Исходная деталь"}</h2>
                    <small>
                      {query?.id ? query.file.name + "  ·  " : ""}
                      {query
                        ? (query.file.size / 1024).toFixed(0) + " КБ"
                        : "PLY, STL, OBJ, STEP, IGES"}
                    </small>
                  </div>
                  <div className="tabs">
                    {[
                      ["model", "Модель", Cuboid],
                      ["feat", "Воксели", Boxes],
                    ].map(([id, t, I]) => (
                      <button
                        key={id}
                        onClick={() => view(id)}
                        className={tab === id ? "on" : ""}
                      >
                        <I />
                        {t}
                      </button>
                    ))}
                  </div>
                </div>
                {tab === "feat" && (
                  <FeatureControls
                    {...{ channel, setChannel, resolution, setResolution }}
                  />
                )}
                <div className="viewport">
                  {mesh.geometry ? (
                    tab === "feat" ? (
                      <FeatureMapView
                        data={feat.data}
                        geometry={mesh.geometry}
                        channel={channel}
                        loading={feat.loading}
                      />
                    ) : (
                      <MeshCanvas
                        key={reset}
                        geometry={mesh.geometry}
                        axis
                        wire={wire}
                      />
                    )
                  ) : mesh.loading ? (
                    <div className="empty">Читаем модель…</div>
                  ) : (
                    <button
                      className="empty"
                      onClick={() => upload.current.click()}
                    >
                      <CloudUpload /> Перетащите деталь или выберите файл{" "}
                      <small>PLY, OBJ, STL, STEP и IGES · до 64 МБ</small>
                    </button>
                  )}
                  <div className="tools">
                    <IconButton
                      label={wide ? "Свернуть" : "На весь экран"}
                      onClick={() => expand(!wide)}
                    >
                      {wide ? <X /> : <Expand />}
                    </IconButton>
                    {tab === "model" && (
                      <>
                        <IconButton
                          label="Сетка"
                          aria-pressed={wire}
                          onClick={() => lines(!wire)}
                        >
                          <Grid3x3 />
                        </IconButton>
                        <IconButton
                          label="Сбросить вид"
                          onClick={() => resetCam((v) => v + 1)}
                        >
                          <RotateCcw />
                        </IconButton>
                      </>
                    )}
                  </div>
                  {tab === "model" && mesh.geometry && (
                    <div className="hint">
                      <Mouse /> Вращение · Масштаб
                    </div>
                  )}
                </div>
                {info && (
                  <div className="facts">
                    <div>
                      <small>Вершины</small>
                      <strong>{info.vertices.toLocaleString("ru-RU")}</strong>
                    </div>
                    <div>
                      <small>Грани</small>
                      <strong>{info.faces.toLocaleString("ru-RU")}</strong>
                    </div>
                    <div>
                      <small>
                        Габариты
                        {info.unit === "mm" ? ", мм" : ""}
                      </small>
                      <strong>
                        {info.extents.map((x) => +x.toFixed(2)).join(" × ")}
                      </strong>
                    </div>
                    <div>
                      <small>Сетка</small>
                      <strong>
                        {info.watertight ? "Замкнутая" : "Открытая"}
                      </strong>
                    </div>
                    {info.genus != null && (
                      <div title="Включая центральное отверстие">
                        <small>Сквозные проходы</small>
                        <strong>{info.genus}</strong>
                      </div>
                    )}
                  </div>
                )}
                {info?.brep && (
                  <p className="brep">
                    {Object.entries(info.brep.surfaces)
                      .map(([n, c]) => n + " × " + c)
                      .join("  ·  ")}{" "}
                    · {info.brep.area_mm2.toFixed(1)} мм² ·{" "}
                    {info.brep.volume_mm3.toFixed(1)} мм³
                  </p>
                )}
              </section>
              <section className="panel results">
                <div className="controls">
                  <div className="row">
                    <div className="select">
                      <Shapes />
                      <select
                        aria-label="Режим поиска"
                        value={settings.mode}
                        onChange={(e) =>
                          set({ ...settings, mode: e.target.value })
                        }
                      >
                        {Object.entries(modes).map(([id, t]) => (
                          <option key={id} value={id}>
                            {t}
                          </option>
                        ))}
                      </select>
                      <ChevronDown />
                    </div>
                    <IconButton
                      label="Параметры поиска"
                      aria-pressed={advanced}
                      onClick={() => toggle(!advanced)}
                    >
                      <Settings2 />
                    </IconButton>
                    <button
                      className="primary"
                      onClick={() => start(query)}
                      disabled={!query || busy}
                    >
                      {busy ? <LoaderCircle className="spin" /> : <Search />}{" "}
                      Найти
                    </button>
                  </div>
                  {advanced && (
                    <div className="options">
                      <label>
                        Признаки{" "}
                        <select
                          value={settings.embedder}
                          disabled={settings.mode === "dimensions"}
                          onChange={(e) =>
                            set({ ...settings, embedder: e.target.value })
                          }
                        >
                          {["fused", ...(health?.embedders || [])].map((id) => (
                            <option key={id} value={id}>
                              {labels[id]}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Результатов{" "}
                        <select
                          value={settings.k}
                          onChange={(e) =>
                            set({ ...settings, k: +e.target.value })
                          }
                        >
                          {[5, 10, 20, 50, 100].map((n) => (
                            <option key={n}>{n}</option>
                          ))}
                        </select>
                      </label>
                      {["shape", "features"].includes(settings.mode) && (
                        <label>
                          <input
                            type="checkbox"
                            checked={settings.refine}
                            onChange={(e) =>
                              set({ ...settings, refine: e.target.checked })
                            }
                          />{" "}
                          Уточнить первые 20 по поверхности
                        </label>
                      )}
                      {query?.id && (
                        <label>
                          <input
                            type="checkbox"
                            checked={!!settings.exclude_source}
                            onChange={(e) =>
                              set({
                                ...settings,
                                exclude_source: e.target.checked,
                              })
                            }
                          />{" "}
                          Исключить исходную деталь
                        </label>
                      )}
                      {!["partial", "dimensions"].includes(settings.mode) && (
                        <label title="Род замкнутой поверхности. Центральное отверстие тоже учитывается.">
                          <input
                            type="checkbox"
                            checked={!!settings.same_genus}
                            onChange={(e) =>
                              set({ ...settings, same_genus: e.target.checked })
                            }
                          />
                          Столько же сквозных проходов
                          {info?.genus != null && " (" + info.genus + ")"}
                        </label>
                      )}
                      {settings.mode === "shape" &&
                        settings.embedder === "fused" && (
                          <WeightEditor
                            value={settings.weights}
                            onChange={(weights) =>
                              set({ ...settings, weights })
                            }
                          />
                        )}
                    </div>
                  )}
                  {settings.mode === "dimensions" && (
                    <p>Размеры загруженной сетки считаются заданными в мм.</p>
                  )}
                </div>
                {changed && (
                  <p role="status" className="pending-settings">
                    Показаны прежние результаты. Нажмите «Найти», чтобы
                    применить изменения.
                  </p>
                )}
                <div className="line resulthead">
                  <h2>Похожие детали {run && <em>{run.n_results}</em>}</h2>
                  {run && (
                    <div className="row">
                      <small title={JSON.stringify(run.timings_ms)}>
                        <Clock3 /> {Math.round(run.timings_ms.total)} мс
                      </small>
                      <SearchCsv run={run} />
                    </div>
                  )}
                </div>
                <div
                  className="list"
                  key={run?.timings_ms.total}
                  aria-live="polite"
                >
                  {busy ? (
                    <div className="empty">
                      <LoaderCircle className="spin" /> Сопоставляем геометрию…
                    </div>
                  ) : !run ? (
                    <div className="empty">
                      <FolderOpen />
                      Загрузите модель или выберите её в каталоге
                    </div>
                  ) : !run.results.length ? (
                    <div className="empty">
                      {run.same_genus
                        ? "Совпадений нет. Попробуйте отключить фильтр по проходам."
                        : "Совпадений нет. Попробуйте поиск по форме."}
                    </div>
                  ) : (
                    run.results.map((r, i) => (
                      <div key={r.model_id}>
                        {i === 20 && run.results[0].geometry && (
                          <p>Далее по дескрипторам</p>
                        )}
                        <ResultCard result={r} onClick={() => compare(r)} />
                      </div>
                    ))
                  )}
                </div>
                {run && (
                  <div className="resultfoot">
                    <ScanLine />
                    {modes[run.mode]} ·{" "}
                    {run.results[0]?.geometry
                      ? "FAISS + ICP"
                      : run.mode === "dimensions"
                        ? "мм"
                        : labels[run.embedder]}
                    <span>
                      {[
                        run.exclude_source && "Без оригинала",
                        run.same_genus && "По проходам",
                        run.weights && "Свои веса",
                      ]
                        .filter(Boolean)
                        .join(" · ") || "Оценка сходства"}
                    </span>
                  </div>
                )}
              </section>
            </div>
            <div className="footnote">
              <Box /> Перетащите файл в окно или выберите деталь в каталоге{" "}
              <span>STL · PLY · OBJ · STEP · IGES</span>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
