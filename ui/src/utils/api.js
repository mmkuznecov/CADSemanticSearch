import { API_BASE } from "../constants";
export async function request(path, fields, signal) {
  const init = { signal };
  if (fields) {
    init.method = "POST";
    init.body = new FormData();
    for (const [k, v] of Object.entries(fields)) init.body.append(k, v);
  }
  const r = await fetch(API_BASE + path, init);
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw Error(
      typeof d.detail === "string" ? d.detail : "Ошибка запроса • " + r.status,
    );
  }
  return r.json();
}

export async function catalogQuery(model, signal) {
  const r = await fetch(API_BASE + model.mesh_url, { signal });
  if (!r.ok) throw Error("Не удалось получить модель из каталога");
  const ext = r.headers.get("X-Mesh-Format") || "ply";
  return {
    file: new File([await r.blob()], model.model_id + "." + ext),
    title: model.name,
    id: model.model_id,
  };
}
