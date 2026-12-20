export const API_BASE = import.meta.env.VITE_API_URL || "";
export const DISPLAY_MAX_DIM = 1.8;
export const CHANNEL_LABELS = {
  SA: "Площадь",
  EV0: "Рассеяние",
  EV1: "Изгиб",
  EV2: "Плоскостность",
  VAD: "Гауссова кривизна",
  EAD: "Средняя кривизна",
  VE: "Элемент объёма",
};
export const FEATURE_CHANNELS = Object.keys(CHANNEL_LABELS);
export const FEAT_RES_OPTIONS = [8, 16, 24, 32];
export const CHANNEL_HELP = {
  SA: "Площадь поверхности внутри каждой ячейки.",
  EV0: "Высокие значения на участках с разными направлениями нормалей.",
  EV1: "Показывает изменение направления нормалей вдоль изгиба.",
  EV2: "Высокие значения на плоских участках.",
  VAD: "Сумма угловых дефектов в вершинах сетки.",
  EAD: "Положительная на выпуклых гранях, отрицательная на вогнутых.",
  VE: "Вклад фрагмента в ориентированный объём.",
};
export const labels = {
  fused: "Все признаки",
  global_geom: "Геометрия",
  shape_dist: "Распределения формы",
  minkowski: "Функционалы Минковского",
  sph_harmonics: "Сферические гармоники",
  yarotsky: "Воксельные признаки",
  hunyuan3d: "Hunyuan3D",
};
export const modes = {
  shape: "По форме",
  exact: "Близкие копии",
  features: "По признакам",
  dimensions: "По габаритам, мм",
  partial: "По фрагменту",
  mirror: "Зеркальные",
};
