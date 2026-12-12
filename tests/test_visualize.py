import numpy as np

from segtest.types import Detection
from segtest.visualize import (
    _draw_instance_table,
    _instance_color,
    _mask_polygons,
    _ordered_instances,
    annotate_image,
    build_visualization_frame,
)


def test_instance_palette_gives_distinct_colors():
    for palette in ("rainbow_unique", "high_contrast", "pastel_unique", "vivid_unique"):
        colors = [_instance_color(index, palette) for index in range(200)]
        assert len(set(colors)) == len(colors)


def test_instances_get_top_left_ids_and_unique_colors():
    detections = [
        Detection(0, "class", 0.9, (40, 20, 60, 40)),
        Detection(0, "class", 0.8, (5, 5, 20, 20)),
        Detection(1, "class", 0.7, (70, 10, 90, 30)),
    ]
    instances = _ordered_instances(detections)
    assert [item[1] for item in instances] == ["id_1", "id_2", "id_3"]
    assert len({item[2] for item in instances}) == 3


def test_mask_polygons_use_original_image_coordinates():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[3:12, 4:15] = 1
    polygons = _mask_polygons(mask, (40, 60))
    assert polygons
    xs = [point[0] for polygon in polygons for point in polygon]
    ys = [point[1] for polygon in polygons for point in polygon]
    assert min(xs) >= 7
    assert max(xs) <= 30
    assert min(ys) >= 6
    assert max(ys) <= 24


def test_visualization_frame_contains_real_boxes_and_mask_contours():
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[8:25, 10:34] = 1
    detection = Detection(0, "unused-class-name", 0.91, (9, 7, 35, 26), mask)
    frame = build_visualization_frame(
        "frame-01.jpg",
        (40, 60, 3),
        [detection],
        confidence_threshold=0.25,
    )
    assert frame["image"] == "frame-01.jpg"
    assert frame["width"] == 60
    assert frame["height"] == 40
    assert frame["detections"][0]["id"] == "id_1"
    assert frame["detections"][0]["bbox_xyxy"] == [9, 7, 35, 26]
    assert frame["detections"][0]["mask_polygons"]


def test_annotation_has_top_id_table_and_keeps_mask_under_image():
    image = np.full((96, 128, 3), 90, dtype=np.uint8)
    first_mask = np.zeros((96, 128), dtype=np.uint8)
    second_mask = np.zeros((96, 128), dtype=np.uint8)
    first_mask[18:48, 18:48] = 1
    second_mask[18:48, 70:100] = 1
    detections = [
        Detection(0, "first", 0.95, (5, 5, 60, 60), first_mask),
        Detection(1, "second", 0.90, (60, 5, 115, 60), second_mask),
    ]
    rendered = annotate_image(
        image,
        detections,
        confidence_threshold=0.25,
        style={
            "palette": "rainbow_unique",
            "outline": "both",
            "border_width_px": 2,
            "mask_fill": True,
            "mask_opacity": 0.4,
            "labels": {
                "format": "id_{index}",
                "placement": "top_legend",
                "style": "color_swatch",
                "size": "small",
            },
        },
    )
    image_offset = rendered.shape[0] - image.shape[0]
    rendered_image = rendered[image_offset:]
    assert image_offset > 0
    assert rendered_image[5, 5].tolist() != image[5, 5].tolist()
    assert rendered_image[25, 25].tolist() != image[25, 25].tolist()
    assert rendered_image[25, 80].tolist() != image[25, 80].tolist()


def test_instance_table_uses_ids_without_class_or_confidence():
    drawn_text = []

    def capture_text(_image, text, *_args, **_kwargs):
        drawn_text.append(text)
        return _image

    from segtest import visualize

    original = visualize.cv2.putText
    visualize.cv2.putText = capture_text
    try:
        detection = Detection(0, "not-shown-class", 0.91234, (8, 8, 35, 35))
        _draw_instance_table(640, [(detection, "id_1", _instance_color(0))])
    finally:
        visualize.cv2.putText = original

    assert drawn_text == ["id_1"]
