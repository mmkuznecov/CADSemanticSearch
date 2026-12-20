import { useEffect, useState } from "react";
import { Check, ChevronRight, LoaderCircle, X, Target } from "lucide-react";
import { modes } from "../constants";
import { catalogQuery, request } from "../utils/api";
import useMesh from "../hooks/useLocalMesh";
import { Preview } from "./ResultCard";
import Compare from "./Compare";
import { Csv } from "./Csv";

const ratings = ["Не подходит", "Подходит", "Копия"];
function History({ entries }) {
  const rows = entries.map((e) => {
    const c = e.comparison ?? {};
    return [
      e.timestamp,
      e.query?.title || e.query?.model_id || "Файл",
      c.target_model_id,
      ratings[e.rating] ?? "Без оценки",
      modes[c.mode] || (c.mode === "duplicates" ? "Проверка пары" : "—"),
      c.score,
      e.comment,
    ].map((v) => (["number", "string"].includes(typeof v) ? v : ""));
  });
  return (
    <>
      <div className="line">
        <p>Последние оценки этой коллекции. Отзывы сохраняются локально.</p>
        <Csv
          name="feedback"
          rows={[
            [
              "Время",
              "Запрос",
              "Деталь",
              "Оценка",
              "Режим",
              "Сходство",
              "Комментарий",
            ],
            ...rows,
          ]}
        />
      </div>
      {!entries.length && (
        <p>Откройте сравнение и оцените деталь, чтобы увидеть её здесь.</p>
      )}
      {rows.map(([ts, q, id, rating, mode, score, comment], i) => {
        const Icon = Number.isInteger(entries[i].rating)
          ? [X, Check, Target][entries[i].rating] || Target
          : Target;
        return (
          <div className="panel review-row" key={entries[i].feedback_id || i}>
            <span className={entries[i].rating === 0 ? "negative" : "positive"}>
              <Icon /> {rating}
            </span>
            <div>
              <strong>
                {q} → {id}
              </strong>
              <p>
                {mode}
                {typeof score === "number" && " · " + score.toFixed(3)}
              </p>
            </div>
            <p>{comment}</p>
            <small>{new Date(ts).toLocaleString("ru-RU")}</small>
          </div>
        );
      })}
    </>
  );
}

function PairCompare({ pair, back, choose }) {
  const [query, setQuery] = useState();
  const [error, fail] = useState("");
  const mesh = useMesh(query?.file);
  useEffect(() => {
    const ctrl = new AbortController();
    catalogQuery(pair.source, ctrl.signal)
      .then(setQuery)
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    return () => ctrl.abort();
  }, [pair]);
  if (error || mesh.error)
    return (
      <div className="line">
        <p className="error">{error || mesh.error}</p>
        <button onClick={back}>К парам</button>
      </div>
    );
  if (!query) return <p>Загружаем пару…</p>;
  return (
    <Compare
      item={pair.target}
      query={query}
      geometry={mesh.geometry}
      back={back}
      choose={choose}
      run={{ mode: "duplicates", embedder_used: "fused" }}
    />
  );
}

export default function Review({ history, choose, pair, open }) {
  const [offset, move] = useState(0);
  const [threshold, change] = useState(0.055);
  const [data, set] = useState();
  const [error, fail] = useState("");

  useEffect(() => {
    const ctrl = new AbortController();
    set(null);
    fail("");
    request(
      history ? "/feedback" : "/search/duplicates?offset=" + offset,
      null,
      ctrl.signal,
    )
      .then((d) => {
        if (!ctrl.signal.aborted) set(d);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    return () => ctrl.abort();
  }, [history, offset]);
  useEffect(() => {
    const esc = (e) => {
      if (e.key === "Escape") open(null);
    };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [open]);
  if (error) return <p className="error">{error}</p>;
  if (!data)
    return (
      <div className="empty">
        <LoaderCircle className="spin" />
        {history
          ? "Загружаем оценки…"
          : "Проверяем соседей и совмещаем поверхности…"}
      </div>
    );
  if (history) return <History entries={data.entries} />;
  if (pair)
    return <PairCompare pair={pair} back={() => open(null)} choose={choose} />;
  const pairs = data.pairs.filter((p) => p.chamfer <= threshold);
  return (
    <>
      <div className="line review-tools">
        <h2>
          Пары для проверки <em>{pairs.length}</em>
        </h2>
        <div className="row">
          <label>
            Chamfer ≤{" "}
            <select value={threshold} onChange={(e) => change(+e.target.value)}>
              {[0.025, 0.04, 0.055, 0.08].map((t) => (
                <option key={t} value={t}>
                  {t.toFixed(3)}
                </option>
              ))}
            </select>
          </label>
          <Csv
            name={"pairs-" + offset}
            rows={[
              ["ID 1", "ID 2", "Сходство признаков", "Chamfer", "Хаусдорф"],
              ...pairs.map((p) => [
                p.source.model_id,
                p.target.model_id,
                p.target.score,
                p.chamfer,
                p.hausdorff,
              ]),
            ]}
          />
        </div>
      </div>
      <p>
        Исходные модели {data.scanned ? offset + 1 : 0}–{offset + data.scanned}{" "}
        из {data.total}. Для каждой проверяем до 10 соседей во всём каталоге.
        Чем меньше Chamfer, тем ближе поверхности после нормализации масштаба.
        Откройте пару для проверки.
      </p>
      {!pairs.length && (
        <div className="panel line">При этом пороге подходящих пар нет.</div>
      )}
      {pairs.map((p) => (
        <button
          className="panel review-row pair"
          key={p.source.model_id + "|" + p.target.model_id}
          onClick={() => {
            open(p);
            window.scrollTo(0, 0);
          }}
        >
          {[p.source, p.target].map((m) => (
            <span className="row" key={m.model_id}>
              <Preview model={m} />
              <span className="result-copy">
                <strong>{m.name}</strong>
                <small>{m.model_id}</small>
              </span>
            </span>
          ))}
          <span>
            <small>Chamfer</small>
            <b>{p.chamfer.toFixed(4)}</b>
          </span>
          <span>
            <small>Хаусдорф</small>
            <b>{p.hausdorff.toFixed(4)}</b>
          </span>
          <ChevronRight />
        </button>
      ))}
      {data.total > 24 && (
        <div className="line">
          <button disabled={!offset} onClick={() => move(offset - 24)}>
            Назад
          </button>
          <button
            disabled={offset + data.scanned >= data.total}
            onClick={() => move(offset + 24)}
          >
            Дальше
          </button>
        </div>
      )}
    </>
  );
}
