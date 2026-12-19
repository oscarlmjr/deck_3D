import cv2
import numpy as np
import trimesh
from shapely.geometry import Polygon


def illustration_to_extruded_glb(input_path: str, output_path: str, extrude_height: float = 10.0):
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError("Imagem não encontrada.")

    # Usa canal alpha se existir; caso contrário, separa do fundo claro
    if img.shape[2] == 4:
        mask = img[:, :, 3] > 128
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
        mask = mask > 0

    mask_uint8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    meshes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 100:
            continue
        pts = cnt.squeeze()
        if pts.ndim != 2 or len(pts) < 3:
            continue

        # Inverte Y para alinhar com coordenadas 3D padrão
        pts_3d_xy = np.column_stack([pts[:, 0], -pts[:, 1]])
        poly = Polygon(pts_3d_xy).buffer(0)
        if poly.is_empty:
            continue

        if poly.geom_type == "MultiPolygon":
            polys = list(poly.geoms)
        else:
            polys = [poly]

        for p in polys:
            mesh = trimesh.creation.extrude_polygon(p, height=extrude_height)
            meshes.append(mesh)

    if not meshes:
        raise ValueError("Nenhum contorno válido encontrado na ilustração.")

    scene_mesh = trimesh.util.concatenate(meshes)
    scene_mesh.export(output_path)


if __name__ == "__main__":
    illustration_to_extruded_glb("ilustracao.png", "modelo.glb", extrude_height=12.0)
