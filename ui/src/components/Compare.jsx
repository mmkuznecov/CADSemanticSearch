import { useEffect, useState, lazy, Suspense } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Download,
  Link2,
  ThumbsUp,
  ThumbsDown,
  Target,
  Search,
} from "lucide-react";
import { API_BASE, labels } from "../constants";
import { request } from "../utils/api";
import useMesh from "../hooks/useLocalMesh";
import useFeatureData from "../hooks/useFeatureData";
import SplitMeshViewer from "./SplitMeshViewer";
import MeshCanvas from "./MeshCanvas";
import SplitFeatureViewer from "./SplitFeatureViewer";
import FeatureControls from "./FeatureControls";

const SurfaceMap = lazy(() => import("./SurfaceMap"));

export default function Compare({
  item,
  query,
  geometry,
  back,
  choose,
  run,
  rank,
}) {
  const target = useMesh(API_BASE + item.mesh_url);
  const [tab, view] = useState("mesh"),
    [aligned, align] = useState(true),
    [sync, link] = useState(true);
  const [stats, setStats] = useState(),
    [error, fail] = useState(""),
    [tol, setTol] = useState(0.04);
  const [channel, setChannel] = useState("SA"),
    [resolution, setResolution] = useState(16);
  const [comment, write] = useState(""),
    [sent, send] = useState("");
  const features = tab === "features";
  const a = useFeatureData({ file: query.file, enabled: features, resolution });
  const b = useFeatureData({
    modelId: item.model_id,
    enabled: features,
    resolution,
  });
  useEffect(() => {
    const ctrl = new AbortController();
    request(
      "/align",
      {
        source_file: query.file,
        target_model_id: item.model_id,
        deviations: true,
        mirrored: run.mode === "mirror",
      },
      ctrl.signal,
    )
      .then(setStats)
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    return () => ctrl.abort();
  }, [item, query, run.mode]);
  const matrix = aligned ? stats?.matrix : null;
  async function feedback(rating) {
    send("Сохраняем…");
    try {
      await request("/feedback", {
        query_file: query.file,
        metadata: JSON.stringify({
          query: { title: query.title, model_id: query.id },
          comment,
          rating,
          comparison: {
            target_model_id: item.model_id,
            rank,
            score: item.score,
            components: item.components,
            weights: run.weights_used,
            same_genus: run.same_genus,
            exclude_source: run.exclude_source,
            mode: run.mode,
            embedder: run.embedder_used,
            rms_final: stats?.rms_final,
          },
        }),
      });
      send("Спасибо, оценка сохранена");
    } catch (e) {
      send(e.message);
    }
  }
  const coverage =
    stats &&
    (100 *
      (stats.distances.filter((d) => d <= tol).length +
        stats.target_distances.filter((d) => d <= tol).length)) /
      (stats.distances.length + stats.target_distances.length);
  return (
    <>
      <div className="title">
        <button className="subtle" onClick={back}>
          <ArrowLeft /> {run.mode === "duplicates" ? "К парам" : "К выдаче"}
        </button>
        <h1>Сравнение деталей</h1>
        <button className="primary" onClick={() => choose(item)}>
          <Search /> Искать по этой детали
        </button>
      </div>
      <div className="columns compare">
        <section className="panel model">
          <div className="line">
            <div className="tabs">
              {Object.entries({
                mesh: "Рядом",
                diff: "Отклонения",
                features: "Воксели",
              }).map(([id, text]) => (
                <button
                  key={id}
                  className={id === tab ? "on" : ""}
                  onClick={() => view(id)}
                >
                  {text}
                </button>
              ))}
            </div>
            {tab !== "diff" && (
              <button
                className={"subtle " + (sync ? "active" : "")}
                aria-pressed={sync}
                onClick={() => link(!sync)}
              >
                <Link2 /> Синхронно
              </button>
            )}
          </div>
          {features && (
            <FeatureControls
              {...{ channel, setChannel, resolution, setResolution }}
            />
          )}
          {(error || target.error || a.error || b.error) && (
            <p className="error">
              {error || target.error || a.error?.message || b.error?.message}
            </p>
          )}
          <div className="viewport">
            {features ? (
              <SplitFeatureViewer
                queryData={a.data}
                compareData={b.data}
                queryGeometry={geometry}
                compareGeometry={target.geometry}
                channel={channel}
                alignMatrix={matrix}
                queryLoading={a.loading}
                compareLoading={b.loading}
                syncEnabled={sync}
              />
            ) : tab === "diff" ? (
              stats && target.geometry && geometry ? (
                <MeshCanvas axis>
                  <Suspense fallback={null}>
                    <SurfaceMap
                      query={geometry}
                      target={target.geometry}
                      stats={stats}
                      tolerance={tol}
                    />
                  </Suspense>
                </MeshCanvas>
              ) : (
                <div className="empty">Совмещаем модели…</div>
              )
            ) : (
              <SplitMeshViewer
                queryGeometry={geometry}
                compareGeometry={target.geometry}
                alignMatrix={matrix}
                syncEnabled={sync}
                leftLabel={query.title}
                rightLabel={item.name}
              />
            )}
          </div>
          {tab === "diff" ? (
            <div className="diffControls">
              <div className="line">
                <label>
                  Допуск {tol.toFixed(3)}{" "}
                  <input
                    type="range"
                    min=".005"
                    max=".2"
                    step=".005"
                    value={tol}
                    onChange={(e) => setTol(Number(e.target.value))}
                  />
                </label>
                <strong>{coverage?.toFixed(1)}% точек в допуске</strong>
              </div>
              <div className="key">
                <span>В допуске</span>
                <span>До 2×</span>
                <span>Свыше 2×</span>
                <span>Только у аналога</span>
              </div>
            </div>
          ) : (
            <div className="line">
              <label>
                <input
                  type="checkbox"
                  checked={aligned}
                  onChange={() => align(!aligned)}
                />{" "}
                Совместить по PCA + ICP
              </label>
              <small>
                {!stats ? "Вычисляем…" : stats.iterations + " итераций ICP"}
              </small>
            </div>
          )}
        </section>
        <aside className="panel details">
          <div className="line">
            <div>
              <small>{item.model_id}</small>
              <h2>{item.name}</h2>
            </div>
            <a className="icon" href={API_BASE + item.mesh_url} title="Скачать">
              <Download />
            </a>
          </div>
          <div className="section">
            <h3>
              Сходство <span>{item.score.toFixed(3)}</span>
            </h3>
            {Object.entries(item.components).map(([name, v]) => (
              <div className="measure" key={name}>
                <span>
                  {labels[name]}
                  {run.weights_used?.[name] != null &&
                    Object.keys(item.components).length > 1 && (
                      <small>
                        {" "}
                        ·{" "}
                        {(
                          (100 * run.weights_used[name]) /
                          Object.values(run.weights_used).reduce(
                            (a, b) => a + b,
                            0,
                          )
                        ).toFixed(1)}
                        %
                      </small>
                    )}
                </span>
                <b>{v.toFixed(3)}</b>
              </div>
            ))}
            {item.dimensions_mm ? (
              <>
                <div className="measure">
                  Запрос, мм{" "}
                  <b>
                    {[...run.query.extents]
                      .sort((a, b) => b - a)
                      .map((x) => +x.toFixed(2))
                      .join(" × ")}
                  </b>
                </div>
                <div className="measure">
                  Деталь, мм{" "}
                  <b>
                    {item.dimensions_mm.map((x) => +x.toFixed(2)).join(" × ")}
                  </b>
                </div>
                <p>
                  Оценка учитывает только три габарита. Отверстия и внутренние
                  поверхности могут отличаться.
                </p>
              </>
            ) : item.geometry ? (
              <>
                <div className="measure">
                  По признакам · {Math.round(100 * (1 - item.geometry.weight))}%
                  <b>{item.retrieval_score.toFixed(3)}</b>
                </div>
                <div className="measure">
                  По поверхности · {Math.round(100 * item.geometry.weight)}%
                  <b>{item.geometry.similarity.toFixed(3)}</b>
                </div>
                <p>
                  При поиске по 512 точкам{" "}
                  {run.mode === "partial"
                    ? "расстояние от запроса до детали"
                    : "расстояние Chamfer"}{" "}
                  составило{" "}
                  {(run.mode === "partial"
                    ? item.geometry.directed
                    : item.geometry.chamfer
                  ).toFixed(4)}
                  . Для осмотра пары совмещение выполняется заново.
                </p>
              </>
            ) : (
              <p>Оценка учитывает только сходство признаков.</p>
            )}
          </div>
          {stats && (
            <div className="section">
              <h3>После совмещения</h3>
              <div className="measure">
                RMS{" "}
                <b>
                  {stats.rms_initial.toFixed(4)} <ArrowRight />{" "}
                  {stats.rms_pca.toFixed(4)} <ArrowRight />{" "}
                  {stats.rms_final.toFixed(4)}
                </b>
              </div>
              <div className="measure">
                Chamfer <b>{stats.chamfer.toFixed(4)}</b>
              </div>
              <div className="measure">
                Хаусдорф <b>{stats.hausdorff.toFixed(4)}</b>
              </div>
              <p>
                Расстояния по {stats.n_points} точкам каждой детали. Наибольший
                габарит принят за 1,8.
              </p>
            </div>
          )}
          <div className="section">
            <h3>Подходит ли деталь?</h3>
            <input
              className="comment"
              value={comment}
              onChange={(e) => write(e.target.value)}
              placeholder="Комментарий к сравнению"
            />
            <div className="row">
              {[
                [1, "Да", ThumbsUp],
                [0, "Нет", ThumbsDown],
                [2, "Копия", Target],
              ].map(([value, text, Icon]) => (
                <button
                  key={value}
                  className="subtle"
                  disabled={sent === "Сохраняем…" || sent.startsWith("Спасибо")}
                  onClick={() => feedback(value)}
                >
                  <Icon /> {text}
                </button>
              ))}
            </div>
            <p>
              {sent ? (
                <>
                  {sent.startsWith("Спасибо") && <Check />} {sent}
                </>
              ) : (
                "С оценкой сохраняется файл запроса."
              )}
            </p>
          </div>
        </aside>
      </div>
    </>
  );
}
