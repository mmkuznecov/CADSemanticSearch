import { useEffect, useRef, useState } from "react";
import { SlidersHorizontal, X, RotateCcw } from "lucide-react";
import { request } from "../utils/api";
import { labels } from "../constants";

export default function WeightEditor({ value, onChange }) {
  const dialog = useRef(null);
  const [open, show] = useState(false);
  const [info, received] = useState();
  const [draft, set] = useState();
  const [error, fail] = useState("");
  useEffect(() => {
    if (!open) return;
    const ctrl = new AbortController();
    const el = dialog.current;
    el.showModal();
    received(null);
    fail("");
    request("/feedback/weights", null, ctrl.signal)
      .then((data) => {
        if (ctrl.signal.aborted) return;
        received(data);
        set(value || data.current);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) fail(e.message);
      });
    return () => {
      ctrl.abort();
      el.close();
    };
  }, [open, value]);

  const total = Object.values(draft || {}).reduce((a, b) => a + b, 0);
  return (
    <>
      <button className="subtle weights-button" onClick={() => show(true)}>
        <SlidersHorizontal />{" "}
        {value ? "Изменить свои веса" : "Настроить веса признаков"}
      </button>
      {open && (
        <dialog
          ref={dialog}
          className="weight-editor"
          aria-labelledby="weight-title"
          onCancel={() => show(false)}
        >
          <div className="line">
            <h2 id="weight-title">Веса признаков</h2>
            <button
              className="icon"
              aria-label="Закрыть"
              onClick={() => show(false)}
            >
              <X />
            </button>
          </div>
          {error ? (
            <p className="error">{error}</p>
          ) : !info ? (
            <p>Загружаем оценки…</p>
          ) : (
            <>
              <p>
                Доли в общей оценке по признакам. Вклад совмещения поверхностей
                задаётся отдельно.
              </p>
              <div className="weight-controls">
                {Object.entries(draft).map(([name, w]) => (
                  <label key={name}>
                    <span>{labels[name] || name}</span>
                    <input
                      type="range"
                      min={-3}
                      max={3}
                      step={0.01}
                      value={Math.log(w)}
                      aria-label={labels[name] || name}
                      aria-valuetext={((100 * w) / total).toFixed(1) + "%"}
                      onChange={(e) =>
                        set({
                          ...draft,
                          [name]: Math.min(
                            20,
                            Math.max(
                              0.05,
                              +Math.exp(+e.target.value).toFixed(4),
                            ),
                          ),
                        })
                      }
                    />
                    <b>{((100 * w) / total).toFixed(1)}%</b>
                  </label>
                ))}
              </div>
              <section>
                <h3>Подбор по оценкам каталога</h3>
                <p>
                  Учитываются отзывы о поиске по форме со всеми пятью основными
                  признаками.
                </p>
                <div className="ratings-counts">
                  <span>
                    Подходит или копия <b>{info.positive}</b>
                  </span>
                  <span>
                    Не подходит <b>{info.negative}</b>
                  </span>
                </div>
                {!info.available ? (
                  <p>Для подбора нужны пять активных индексов.</p>
                ) : info.suggested ? (
                  <button
                    className="subtle"
                    onClick={() => set({ ...info.current, ...info.suggested })}
                  >
                    Подставить веса по оценкам
                  </button>
                ) : (
                  <p>
                    Для подбора нужно минимум по {info.minimum} оценки каждого
                    типа.
                  </p>
                )}
              </section>
              <p>
                Нажмите «Применить», затем «Найти». Настройки каталога останутся
                прежними.
              </p>
              <div className="line">
                <button className="subtle" onClick={() => set(info.current)}>
                  <RotateCcw /> Сбросить
                </button>
                <button
                  className="primary"
                  onClick={() => {
                    onChange(draft === info.current ? undefined : draft);
                    show(false);
                  }}
                >
                  Применить
                </button>
              </div>
            </>
          )}
        </dialog>
      )}
    </>
  );
}
