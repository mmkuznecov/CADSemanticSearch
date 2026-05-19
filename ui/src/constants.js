// API endpoint (left blank → uses Vite's /api/* proxy; set VITE_API_URL to override).
export const API_BASE = import.meta.env.VITE_API_URL || "";

// Embedder dropdown for the search panel.
export const EMBEDDERS = [
  { value: "fused",        label: "Fused (recommended)" },
  { value: "yarotsky",     label: "Yarotsky (voxel features)" },
  { value: "minkowski",    label: "Minkowski functionals" },
  { value: "shape_dist",   label: "Shape Distributions" },
  { value: "sph_harmonics", label: "Spherical Harmonics" },
  { value: "global_geom",  label: "Global Geometry" },
  { value: "hunyuan3d",    label: "Hunyuan3D-2 (neural)" },
];

// Per-voxel feature channels — must match VOXEL_CHANNEL_NAMES in embedders/physics.py.
export const FEATURE_CHANNELS = ["SA", "EV0", "EV1", "EV2", "VAD", "EAD", "VE"];

// Available resolution choices for the voxel-feature endpoint.
export const FEAT_RES_OPTIONS = [8, 16, 24, 32];

export const CHANNEL_LABELS = {
  SA:  "Surface Area",
  EV0: "EV₀ (scatter)",
  EV1: "EV₁ (middle)",
  EV2: "EV₂ (planar)",
  VAD: "Gaussian curv.",
  EAD: "Mean curv. (signed)",
  VE:  "Volume element",
};

export const CHANNEL_HELP = {
  SA:  "Per-voxel surface area — total area of triangle pieces clipped into this voxel.",
  EV0: "Smallest eigenvalue of the area-weighted normal quadform — high on planar/sheet-like voxels.",
  EV1: "Middle eigenvalue — high where the local surface bends in two directions equally.",
  EV2: "Largest eigenvalue — concentrates on scattered / corner-rich voxels.",
  VAD: "Aggregated vertex angle defect (Gaussian curvature proxy). Spikes on sharp corners and tips.",
  EAD: "Signed dihedral defect along edges crossing this voxel (mean curvature proxy). Positive = convex, negative = concave.",
  VE:  "Volume element — proxy for signed enclosed volume contributed by triangle pieces in this voxel.",
};

// Display-frame target dimension (must match common.normalize.for_display
// and the server's /align matrix frame).
export const DISPLAY_MAX_DIM = 1.8;
