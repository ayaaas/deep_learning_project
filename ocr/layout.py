"""
OCR Layout Analysis
Regroupement spatial des zones de texte détectées par EasyOCR.
"""

from copy import deepcopy


def get_box_geometry(line):
    """
    Extrait les coordonnées et dimensions d'une zone de texte.
    """
    bbox = line["bbox"]

    x_min = min(point[0] for point in bbox)
    y_min = min(point[1] for point in bbox)
    x_max = max(point[0] for point in bbox)
    y_max = max(point[1] for point in bbox)

    return {
        "x": x_min,
        "y": y_min,
        "width": x_max - x_min,
        "height": y_max - y_min,
        "center_y": (y_min + y_max) / 2
    }


def group_lines(lines, vertical_threshold=0.6):
    """
    Regroupe les zones de texte appartenant à une même ligne visuelle.

    vertical_threshold :
        Tolérance calculée à partir de la hauteur des zones de texte.
    """

    if not lines:
        return []

    items = []

    for line in lines:
        item = deepcopy(line)
        item["geometry"] = get_box_geometry(line)
        items.append(item)

    # Traiter les zones de haut en bas
    items.sort(key=lambda item: item["geometry"]["center_y"])

    rows = []

    for item in items:
        geometry = item["geometry"]
        best_row = None
        best_distance = float("inf")

        for row in rows:
            row_center = sum(
                element["geometry"]["center_y"] for element in row
            ) / len(row)

            row_height = sum(
                element["geometry"]["height"] for element in row
            ) / len(row)

            tolerance = max(
                row_height,
                geometry["height"]
            ) * vertical_threshold

            distance = abs(geometry["center_y"] - row_center)

            if distance <= tolerance and distance < best_distance:
                best_row = row
                best_distance = distance

        if best_row is None:
            rows.append([item])
        else:
            best_row.append(item)

    # Trier les zones de chaque ligne de gauche à droite
    for row in rows:
        row.sort(key=lambda item: item["geometry"]["x"])

    # Trier les lignes de haut en bas
    rows.sort(
        key=lambda row: min(
            item["geometry"]["center_y"] for item in row
        )
    )

    return rows


def reorder_lines(lines, direction="ltr"):
    """
    Reconstruit le texte selon sa disposition spatiale.

    direction:
        ltr : gauche vers droite
        rtl : droite vers gauche
    """

    if direction not in ("ltr", "rtl"):
        raise ValueError("direction doit être 'ltr' ou 'rtl'.")

    rows = group_lines(lines)

    ordered_lines = []

    for row in rows:
        if direction == "rtl":
            row.reverse()

        for item in row:
            item.pop("geometry")
            ordered_lines.append(item)

    return ordered_lines