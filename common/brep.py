"""Optional Open CASCADE adapter. Keep native imports off the normal mesh path."""

from collections import Counter
from pathlib import Path

import trimesh


def tessellate(path):
    try:
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepGProp import BRepGProp
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.GProp import GProp_GProps
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IGESControl import IGESControl_Reader
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS
    except ImportError as exc:
        raise ValueError("STEP/IGES requires uv sync --extra cad") from exc
    reader = (
        STEPControl_Reader if Path(path).suffix.lower() in (".step", ".stp") else IGESControl_Reader
    )()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("Invalid CAD document")
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.005, True, 0.22, False)
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    vertices, faces, radii = [], [], []
    counts = Counter()
    while exp.More():
        face = (TopoDS.Face_s if hasattr(TopoDS, "Face_s") else TopoDS.Face)(exp.Current())
        exp.Next()
        surface = BRepAdaptor_Surface(face)
        kind = surface.GetType().name.removeprefix("GeomAbs_")
        counts[kind] += 1
        if kind == "Cylinder":
            radii.append(surface.Cylinder().Radius())
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, location)
        if tri is None:
            raise ValueError("Could not tessellate all faces")
        base = len(vertices) - 1
        transform = location.Transformation()
        for i in range(1, tri.NbNodes() + 1):
            vertices.append(tri.Node(i).Transformed(transform).Coord())
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            faces.append((a + base, b + base, c + base))
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    area = props.Mass()
    BRepGProp.VolumeProperties_s(shape, props, True)
    m = trimesh.Trimesh(vertices, faces, process=False)
    m.metadata["brep"] = {
        "surfaces": dict(counts),
        "radii_mm": radii,
        "area_mm2": area,
        "volume_mm3": abs(props.Mass()),
    }
    return m
