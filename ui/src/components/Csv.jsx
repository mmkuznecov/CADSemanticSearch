import { Download } from "lucide-react";
import { labels, modes } from "../constants";

function csvCell(v) {
  const text = String(v ?? "");
  const safe =
    typeof v === "string" && /^\s*[=+@-]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

export function Csv({ name, rows }) {
  const download = () => {
    const csv = rows.map((row) => row.map(csvCell).join(";")).join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }),
    );
    a.download = name + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  return (
    <button
      className="subtle"
      onClick={download}
      disabled={rows.length < 2}
      aria-label="Скачать CSV"
    >
      <Download /> CSV
    </button>
  );
}

export function SearchCsv({ run }) {
  const names = Object.keys(run.results[0]?.components ?? {});
  return (
    <Csv
      name="cadfind"
      rows={[
        [
          "Место",
          "ID",
          "Название",
          "Режим",
          "Сходство",
          "До уточнения",
          "Сходство поверхности",
          "Вес поверхности",
          "Chamfer",
          "Хаусдорф",
          "Одностороннее расстояние",
          "Габариты, мм",
          ...names.map((n) => labels[n] || n),
        ],
        ...run.results.map((r, i) => [
          i + 1,
          r.model_id,
          r.name,
          modes[run.mode],
          r.score,
          r.retrieval_score,
          r.geometry?.similarity,
          r.geometry?.weight,
          r.geometry?.chamfer,
          r.geometry?.hausdorff,
          r.geometry?.directed,
          r.dimensions_mm?.join(" × "),
          ...names.map((n) => r.components[n]),
        ]),
      ]}
    />
  );
}
