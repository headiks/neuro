import base64
from typing import Tuple, Dict, List
import cv2
import numpy as np
from ultralytics.models import YOLO

# Допуска
RANGES = {
    'a': (0.5425, 0.655),
    'b': (1.89, 2.02),
    'c': (1.69, 1.82),
    'd': (1.0025, 1.115),
    'f': (1.0025, 1.115),
    'h': (4.2375, 4.44),
    'i': (0.5245, 0.655),
    'k': (0.705, 0.8125),
    'l': (4.65, 4.825)
}

# Поправки для допусков
SIZE_OFFSETS = {
    'a':  0.0036 - 0.0775 + 0.02 + 0.035 + 0.01,
    'b': -0.1185 - 0.08 + 0.008 + 0.02,
    'c': -0.11   - 0.08 + 0.015,
    'd': -0.0994 - 0.085 + 0.0385 + 0.0025,
    'f': -0.113 + 0.005,
    'j':  0.026  + 0.00 - 0.04,
    'k':  0.0044 - 0.115 + 0.0705 - 0.014,
    'l': -0.3336 - 0.10 + 0.05 + 0.07,
    'i':  0.0036 - 0.045 + 0.035 - 0.03,
    'h': -0.259  - 0.20 + 0.09 + 0.055
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
FONT_THICKNESS = 2


def base64_to_cv2(base64_string: str) -> np.ndarray:
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]

    img_data = base64.b64decode(base64_string)
    img_array = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img


def cv2_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')


def get_contour_edge_at_y(contour: np.ndarray, y_pos: int) -> Tuple[int, int]:
    """
    Находит левую и правую границы контура на заданной y-координате.
    """

    # Создание маски для контура
    mask = np.zeros((1000, 1000), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    x_coords = np.where(mask[y_pos, :] == 255)[0]

    if len(x_coords) == 0:
        return 0, 0

    left_x = int(np.min(x_coords))
    right_x = int(np.max(x_coords))

    return left_x, right_x


def get_contour_edge_at_x(contour: np.ndarray, x_pos: int) -> Tuple[int, int]:
    """
    Находит верхнюю и нижнюю границы контура на заданной x-координате.
    """

    # Создание маски для контура
    mask = np.zeros((1000, 1000), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    # Поиск всех y-координат, где маска имеет значение 255 на заданной x-координате
    y_coords = np.where(mask[:, x_pos] == 255)[0]

    if len(y_coords) == 0:
        return 0, 0

    top_y = int(np.min(y_coords))
    bottom_y = int(np.max(y_coords))

    return top_y, bottom_y


def get_contours_by_area(contours_data: List[Dict]) -> Dict[str, Dict]:
    """
    Группирует контуры по площади: внешний (самый большой), левый (средний), правый (самый маленький).
    """
    if len(contours_data) < 3:
        return {}

    sorted_contours = sorted(contours_data, key=lambda x: x['area'], reverse=True)
    contours_by_area = {
        'external': sorted_contours[0],  # Самый большой
        'left': sorted_contours[1],      # Средний
        'right': sorted_contours[2]      # Самый маленький
    }

    return contours_by_area


def get_contour_center_at_y(contour: np.ndarray, y_pos: int) -> int:
    """
    Находит центр контура на заданной y-координате.
    """
    left_x, right_x = get_contour_edge_at_y(contour, y_pos)
    if left_x == 0 and right_x == 0:
        return 0
    return int((left_x + right_x) / 2)


def apply_offset(label: str, value_mm: float) -> float:
    if label in SIZE_OFFSETS:
        return round(value_mm + SIZE_OFFSETS[label], 3)
    return value_mm


def get_color_by_range(label: str, value_mm: float) -> Tuple[int, int, int]:
    if (
            (label in ("a", "i") and (
                    value_mm > 0.8 or value_mm < 0.4))
            or (label == "k" and value_mm < 0.5)
            or (label == "h" and 4.5 < value_mm < 4.1)
            or (label == "f" and (-0.5 < value_mm < 0.75))
            or (label == "l" and (value_mm > 5))
            or (label in ("b", "c") and (-0.5 < value_mm < 1.5))
    ):
        return (30, 247, 250)  # Жёлтый

    if label in RANGES:
        min_val, max_val = RANGES[label]
        if min_val <= value_mm <= max_val:
            return (0, 255, 0)  # Зеленый
        else:
            return (0, 0, 255)  # Красный

    return (0, 0, 0)  # Черный


def draw_measurement_line(img: np.ndarray, start_point: Tuple[int, int],
                          end_point: Tuple[int, int], label: str, value_mm: float,
                          line_color: Tuple[int, int, int], text_offset: Tuple[int, int] = (0, 0)):
    cv2.line(img, start_point, end_point, line_color, 2)

    tick_length = 10
    # Для горизонтальной линии
    if abs(start_point[1] - end_point[1]) < 5:
        cv2.line(img, (start_point[0], start_point[1] - tick_length),
                 (start_point[0], start_point[1] + tick_length), line_color, 2)
        cv2.line(img, (end_point[0], end_point[1] - tick_length),
                 (end_point[0], end_point[1] + tick_length), line_color, 2)
    # Для вертикальной линии
    elif abs(start_point[0] - end_point[0]) < 5:
        cv2.line(img, (start_point[0] - tick_length, start_point[1]),
                 (start_point[0] + tick_length, start_point[1]), line_color, 2)
        cv2.line(img, (end_point[0] - tick_length, end_point[1]),
                 (end_point[0] + tick_length, end_point[1]), line_color, 2)

    text = f"{value_mm:.3f} {label}"
    text_x = (start_point[0] + end_point[0]) // 2 + text_offset[0]
    text_y = (start_point[1] + end_point[1]) // 2 + text_offset[1]
    cv2.putText(img, text, (text_x, text_y), FONT, FONT_SCALE, line_color, FONT_THICKNESS)


def _collect_all_measurements(results: Dict):
    measurements = []

    # Собираем все измерения в правильном порядке a-l
    measurement_order = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l']

    # Создаем карту соответствия меток и данных
    measurement_map = {}

    # Левое расстояние
    if results["left_distance"]:
        ld = results["left_distance"]
        measurement_map[ld["label"]] = {
            "value_mm": ld["distance_mm"],
            "value_px": ld["distance_px"],
            "value_mm_raw": ld["distance_mm_raw"],
            "type": "left_distance"
        }

        # Ширина левого прямоугольника
        wqt = ld["width_at_quarter_top"]
        measurement_map[wqt["label"]] = {
            "value_mm": wqt["distance_mm"],
            "value_px": wqt["distance_px"],
            "value_mm_raw": wqt["distance_mm_raw"],
            "type": "left_width"
        }

        # Top to purple
        ttp = ld["top_to_purple"]
        measurement_map[ttp["label"]] = {
            "value_mm": ttp["distance_mm"],
            "value_px": ttp["distance_px"],
            "value_mm_raw": ttp["distance_mm_raw"],
            "type": "left_top_to_purple"
        }

    # Правые расстояния
    if results["right_distances"]:
        rd = results["right_distances"]

        measurement_map[rd["width"]["label"]] = {
            "value_mm": rd["width"]["distance_mm"],
            "value_px": rd["width"]["distance_px"],
            "value_mm_raw": rd["width"]["distance_mm_raw"],
            "type": "right_width"
        }

        measurement_map[rd["left_to_black"]["label"]] = {
            "value_mm": rd["left_to_black"]["distance_mm"],
            "value_px": rd["left_to_black"]["distance_px"],
            "value_mm_raw": rd["left_to_black"]["distance_mm_raw"],
            "type": "left_to_black"
        }

        measurement_map[rd["black_to_purple"]["label"]] = {
            "value_mm": rd["black_to_purple"]["distance_mm"],
            "value_px": rd["black_to_purple"]["distance_px"],
            "value_mm_raw": rd["black_to_purple"]["distance_mm_raw"],
            "type": "black_to_purple"
        }

        measurement_map[rd["right_distance"]["label"]] = {
            "value_mm": rd["right_distance"]["distance_mm"],
            "value_px": rd["right_distance"]["distance_px"],
            "value_mm_raw": rd["right_distance"]["distance_mm_raw"],
            "type": "right_distance"
        }

        # Дополнительные расстояния
        for add_dist in rd["additional_distances"]:
            measurement_map[add_dist["label"]] = {
                "value_mm": add_dist["distance_mm"],
                "value_px": add_dist["distance_px"],
                "value_mm_raw": add_dist["distance_mm_raw"],
                "type": add_dist["type"]
            }

    # Верхнее расстояние
    if results["top_distance"]:
        td = results["top_distance"]
        measurement_map[td["label"]] = {
            "value_mm": td["distance_mm"],
            "value_px": td["distance_px"],
            "value_mm_raw": td["distance_mm_raw"],
            "type": "top_distance"
        }

    # Расстояния между прямоугольниками
    if results["distances"]:
        for dist in results["distances"]:
            measurement_map[dist["label"]] = {
                "value_mm": dist["distance_mm"],
                "value_px": dist["distance_px"],
                "value_mm_raw": dist["distance_mm_raw"],
                "type": "between_rectangles"
            }

    # Общее расстояние
    if results["total_distance"]:
        total_d = results["total_distance"]
        measurement_map[total_d["label"]] = {
            "value_mm": total_d["distance_mm"],
            "value_px": total_d["distance_px"],
            "value_mm_raw": total_d["distance_mm_raw"],
            "type": "total_distance"
        }

    # Создаем измерения в правильном порядке
    for label in measurement_order:
        if label in measurement_map:
            data = measurement_map[label]
            measurements.append({
                "label": label,
                "value_mm": data["value_mm"],
                "value_px": data["value_px"],
                "value_mm_raw": data["value_mm_raw"],
                "min_value": None,
                "max_value": None,
                "type": data["type"]
            })

    results["measurements"] = measurements


def _check_tolerances(results: Dict):
    defect_reasons = []
    fault = False

    for measurement in results["measurements"]:
        label = measurement["label"]
        value_mm = measurement["value_mm"]

        if (
            (label in ("a", "i") and (
                value_mm > 0.8 or value_mm < 0.4))
            or (label == "k" and value_mm < 0.5)
            or (label == "h" and 4.5 < value_mm < 4.1)
            or (label == "f" and (-0.5 < value_mm < 0.75))
            or (label == "l" and (value_mm > 5))
            or (label in ("b", "c") and (-0.5 < value_mm < 1.5))
        ):
            fault = True

        if label in RANGES:
            min_val, max_val = RANGES[label]
            if not (min_val <= value_mm <= max_val):
                defect_reasons.append(f"{label}: {value_mm:.3f}({min_val:.3f}-{max_val:.3f}")

    results["defect_reasons"] = defect_reasons
    results["state"] = len(defect_reasons) == 0
    results["fault"] = fault


class ContourAnalyzer:
    def __init__(self, yolo_model_path: str = "models/best.pt", contour_thickness: int = 3):
        self.model = YOLO(yolo_model_path)
        self.contour_thickness = contour_thickness
        self.contours_by_area = {}
        self.high_precision_args = {
            'conf': 0.7,   # было 0.6
            'iou': 0.7,
            'imgsz': 1280,
            'device': None,
            'max_det': 100,
            'half': False,
            'verbose': False
        }

    def detect_and_draw_precise_contours(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        frame_with_contours = frame.copy()
        all_detected_contours = []

        # Словари для хранения результатов трех прогонов
        all_best_contours = []  # список из 3 словарей best_contours_by_class

        # Три детектирования
        for _ in range(3):
            best_contours_by_class = {}
            results = self.model.predict(frame, **self.high_precision_args)

            for result in results:
                if hasattr(result, 'masks') and result.masks is not None:
                    masks = result.masks.data.cpu().numpy()

                    for i, mask in enumerate(masks):
                        cls = 0
                        if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > i:
                            cls = int(result.boxes.cls[i].cpu().numpy())
                            conf = float(result.boxes.conf[i].cpu().numpy())

                            if conf < 0.7:
                                continue

                        mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                                                  interpolation=cv2.INTER_CUBIC)
                        mask_binary = (mask_resized > 0.7).astype(np.uint8) * 255
                        mask_binary = cv2.medianBlur(mask_binary, 3)

                        contours, _ = cv2.findContours(
                            mask_binary,
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_TC89_L1
                        )

                        largest_contour = None
                        largest_area = 0

                        for contour in contours:
                            area = cv2.contourArea(contour)
                            if area > 100 and area > largest_area:
                                largest_contour = contour
                                largest_area = area

                        if largest_contour is not None:
                            # Если для этого класса уже есть контур, выбирается лучший
                            if cls in best_contours_by_class:
                                existing_area = best_contours_by_class[cls]['area']
                                if largest_area > existing_area:
                                    best_contours_by_class[cls] = {
                                        'contour': largest_contour,
                                        'area': largest_area,
                                        'mask_idx': i
                                    }
                            else:
                                best_contours_by_class[cls] = {
                                    'contour': largest_contour,
                                    'area': largest_area,
                                    'mask_idx': i
                                }

            all_best_contours.append(best_contours_by_class)

        # Объединяем результаты трех детектирований
        final_contours_by_class = {}

        # Собираем все контуры по классам
        for best_contours_by_class in all_best_contours:
            for cls, contour_data in best_contours_by_class.items():
                if cls not in final_contours_by_class:
                    final_contours_by_class[cls] = []
                final_contours_by_class[cls].append(contour_data)

        # Для каждого класса выбираем наилучший контур
        for cls, contour_list in final_contours_by_class.items():
            if not contour_list:
                continue

            # Если есть несколько контуров, выбираем по медианной площади
            if len(contour_list) > 1:
                # Сортируем по площади
                sorted_contours = sorted(contour_list, key=lambda x: x['area'])
                # Берем медианный
                median_idx = len(sorted_contours) // 2
                contour_data = sorted_contours[median_idx]
            else:
                contour_data = contour_list[0]

            contour = contour_data['contour']
            area = contour_data['area']

            # Аппроксимация контура (как в оригинале)
            epsilon = 0.0005 * cv2.arcLength(contour, True)
            precise_contour = cv2.approxPolyDP(contour, epsilon, True)

            # Отрисовка
            color = (0, 255, 0)
            cv2.drawContours(frame_with_contours, [precise_contour], -1, color, self.contour_thickness)

            x, y, w, h = cv2.boundingRect(precise_contour)

            # Сохраняем в оригинальной структуре
            all_detected_contours.append({
                'bounding_box': {
                    'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h),
                    'center_x': int(x + w // 2), 'center_y': int(y + h // 2)
                },
                'area': float(area),
                'class': int(cls),
                'contour': precise_contour
            })

        return frame_with_contours, all_detected_contours

    def create_measurement_visualization(self, img_with_contours: np.ndarray) -> str:
        """Создает визуализацию с линиями измерений"""
        vis_img = img_with_contours.copy()
        height, width = vis_img.shape[:2]

        # Используем контуры из класса
        contours_by_area = self.contours_by_area

        external_contour = contours_by_area.get('external')
        left_contour = contours_by_area.get('left')
        right_contour = contours_by_area.get('right')

        if not external_contour or not left_contour or not right_contour:
            print("Не найдены все три контура для визуализации")
            return cv2_to_base64(vis_img)

        external_bbox = external_contour['bounding_box']
        left_bbox = left_contour['bounding_box']
        right_bbox = right_contour['bounding_box']

        # Получаем контуры для точных измерений
        external_contour_points = external_contour.get('contour')
        left_contour_points = left_contour.get('contour')
        right_contour_points = right_contour.get('contour')

        print(f"External bbox: {external_bbox}")
        print(f"Left bbox: {left_bbox}")
        print(f"Right bbox: {right_bbox}")

        # Генерируем временные измерения для визуализации
        px_to_mm = 0.011535 # было 0.01161

        # Размер a: по центру от левого края внешнего контура до левого контура
        a_dist_px = left_bbox['x'] - external_bbox['x']
        a_dist_mm = apply_offset('a', round(a_dist_px * px_to_mm, 4))
        color = get_color_by_range('a', a_dist_mm)
        y_pos = left_bbox["center_y"]
        start_x = external_bbox["x"]
        end_x = left_bbox["x"]
        draw_measurement_line(vis_img, (start_x, y_pos), (end_x, y_pos),
                                   'a', a_dist_mm, color, (0, -20))

        # Размер b: от левого края левого контура до правого края левого контура на уровне 0.3 от верха
        b_dist_px = left_bbox['width']  # Используем ширину bounding box как приближение
        b_dist_mm = apply_offset('b', round(b_dist_px * px_to_mm, 4))
        color = get_color_by_range('b', b_dist_mm)
        y_pos_b = left_bbox["y"] + int(0.3 * left_bbox["height"])

        # Находим реальные границы левого контура на этой высоте
        if left_contour_points is not None:
            left_edge_b, right_edge_b = get_contour_edge_at_y(left_contour_points, y_pos_b)
            if left_edge_b > 0 and right_edge_b > 0:
                start_x = left_edge_b
                end_x = right_edge_b
            else:
                start_x = left_bbox["x"]
                end_x = left_bbox["x"] + left_bbox["width"]
        else:
            start_x = left_bbox["x"]
            end_x = left_bbox["x"] + left_bbox["width"]

        draw_measurement_line(vis_img, (start_x, y_pos_b), (end_x, y_pos_b),
                                   'b', b_dist_mm, color, (-20, 20))

        # Размер c: высота левого контура на 3/4 от ширины
        left_top_y, left_bottom_y = get_contour_edge_at_x(
            left_contour_points, left_bbox["x"] + int(0.75 * left_bbox["width"])
        )
        c_dist_px = left_bottom_y - left_top_y
        c_dist_mm = apply_offset('c', round(c_dist_px * px_to_mm, 4))
        color = get_color_by_range('c', c_dist_mm)
        x_pos_c = left_bbox["x"] + int(0.75 * left_bbox["width"])  # 3/4 от ширины
        start_y = left_bbox["y"]
        end_y = left_bottom_y
        draw_measurement_line(vis_img, (x_pos_c, start_y), (x_pos_c, end_y),
                                   'c', c_dist_mm, color, (-20, 0))

        # Уровень для размеров d, e, f: 0.25 от высоты левого контура снизу
        level_y_de = left_bbox["y"] + left_bbox["height"] - int(0.25 * left_bbox["height"])

        # Размер d: ширина правого контура
        d_dist_px = right_bbox['width']
        d_dist_mm = apply_offset('d', round(d_dist_px * px_to_mm, 4))
        color = get_color_by_range('d', d_dist_mm)
        start_x = right_bbox["x"]
        end_x = right_bbox["x"] + right_bbox["width"]
        draw_measurement_line(vis_img, (start_x, level_y_de), (end_x, level_y_de),
                                   'd', d_dist_mm, color, (0, 30))

        # Размер e: расстояние между контурами (от правого края левого контура до левого края правого контура)
        if left_contour_points is not None:
            # Находим правый край левого контура на заданном уровне
            _, right_edge_left_contour = get_contour_edge_at_y(left_contour_points, level_y_de)
            if right_edge_left_contour > 0:
                start_x = right_edge_left_contour
                end_x = right_bbox["x"]
                e_dist_px = end_x - start_x
                e_dist_mm = apply_offset('e', round(e_dist_px * px_to_mm, 4))
                color = get_color_by_range('e', e_dist_mm)
                draw_measurement_line(vis_img, (start_x, level_y_de), (end_x, level_y_de),
                                           'e', e_dist_mm, color, (0, -20))

        # Размер f: ширина левого контура на уровне 0.25 снизу (реальные границы)
        if left_contour_points is not None:
            left_edge_f, right_edge_f = get_contour_edge_at_y(left_contour_points, level_y_de)
            if left_edge_f > 0 and right_edge_f > 0:
                f_dist_px = right_edge_f - left_edge_f
                f_dist_mm = apply_offset('f', round(f_dist_px * px_to_mm, 4))
                color = get_color_by_range('f', f_dist_mm)
                start_x = left_edge_f
                end_x = right_edge_f
                draw_measurement_line(vis_img, (start_x, level_y_de), (end_x, level_y_de),
                                           'f', f_dist_mm, color, (0, -20))

        # Размер g: расстояние между центрами на уровне 0.15 от высоты контуров снизу
        y_pos_g = left_bbox["y"] + left_bbox["height"] - int(0.15 * left_bbox["height"])  # 0.15 снизу

        if left_contour_points is not None:
            # Находим центр левого контура на заданной высоте
            left_center_x = get_contour_center_at_y(left_contour_points, y_pos_g)
            if left_center_x > 0:
                start_x = left_center_x
                end_x = right_bbox["center_x"]
                g_dist_px = abs(end_x - start_x)
                g_dist_mm = apply_offset('g', round(g_dist_px * px_to_mm, 4))
                color = get_color_by_range('g', g_dist_mm)
                draw_measurement_line(vis_img, (start_x, y_pos_g), (end_x, y_pos_g),
                                           'g', g_dist_mm, color, (0, 10))

        # Размер h: высота внешнего контура на расстоянии 0.05 ширины от правого края
        if external_contour_points is not None:
            # Находим точку на расстоянии 0.05 ширины от правого края внешнего контура
            h_x_pos = external_bbox["x"] + external_bbox["width"] - int(0.05 * external_bbox["width"])

            # Находим верхнюю и нижнюю границы внешнего контура в этой точке
            h_top_y = external_bbox["y"]
            h_bottom_y = external_bbox["y"] + external_bbox["height"]

            # Уточняем границы по реальному контуру
            for y_coord in range(external_bbox["y"], external_bbox["y"] + external_bbox["height"]):
                left_edge, right_edge = get_contour_edge_at_y(external_contour_points, y_coord)
                if left_edge <= h_x_pos <= right_edge:
                    h_top_y = y_coord
                    break

            for y_coord in range(external_bbox["y"] + external_bbox["height"] - 1, external_bbox["y"], -1):
                left_edge, right_edge = get_contour_edge_at_y(external_contour_points, y_coord)
                if left_edge <= h_x_pos <= right_edge:
                    h_bottom_y = y_coord
                    break

            h_dist_px = h_bottom_y - h_top_y
            h_dist_mm = apply_offset('h', round(h_dist_px * px_to_mm, 4))
            color = get_color_by_range('h', h_dist_mm)
            draw_measurement_line(vis_img, (h_x_pos, h_top_y), (h_x_pos, h_bottom_y),
                                       'h', h_dist_mm, color, (20, 0))

        # Размер i: от правого контура до правого края внешнего контура
        i_dist_px = (external_bbox['x'] + external_bbox['width']) - (right_bbox['x'] + right_bbox['width'])
        i_dist_mm = apply_offset('i', round(i_dist_px * px_to_mm, 4))
        color = get_color_by_range('i', i_dist_mm)
        y_pos = left_bbox["center_y"]
        start_x = right_bbox["x"] + right_bbox["width"]
        end_x = external_bbox["x"] + external_bbox["width"]
        draw_measurement_line(vis_img, (start_x, y_pos), (end_x, y_pos),
                                   'i', i_dist_mm, color, (0, -20))

        # Размер j: расстояние между контурами на уровне b
        j_dist_px = right_bbox['x'] - (left_bbox['x'] + left_bbox['width'])
        j_dist_mm = apply_offset('j', round(j_dist_px * px_to_mm, 4))
        color = get_color_by_range('j', j_dist_mm)
        y_pos = left_bbox["y"] + int(0.3 * left_bbox["height"])
        start_x = left_bbox["x"] + left_bbox["width"]
        end_x = right_bbox["x"]
        draw_measurement_line(vis_img, (start_x, y_pos), (end_x, y_pos),
                                   'j', j_dist_mm, color, (-10, -30))

        # Размер k: от верха внешнего контура до верха левого контура
        k_dist_px = left_bbox['y'] - external_bbox['y']
        k_dist_mm = apply_offset('k', round(k_dist_px * px_to_mm, 4))
        color = get_color_by_range('k', k_dist_mm)
        x_pos = left_bbox["x"] + left_bbox["width"] // 2
        start_y = external_bbox["y"]
        end_y = left_bbox["y"]
        draw_measurement_line(vis_img, (x_pos, start_y), (x_pos, end_y),
                                   'k', k_dist_mm, color, (20, 0))

        # Размер l: полная ширина внешнего контура на уровне 0.025 от высоты снизу
        l_dist_px = external_bbox['width']
        l_dist_mm = apply_offset('l', round(l_dist_px * px_to_mm, 4))
        color = get_color_by_range('l', l_dist_mm)
        y_pos_l = external_bbox["y"] + external_bbox["height"] - int(0.025 * external_bbox["height"])  # 0.025 снизу
        start_x = external_bbox["x"]
        end_x = external_bbox["x"] + external_bbox["width"]
        draw_measurement_line(vis_img, (start_x, y_pos_l), (end_x, y_pos_l),
                                   'l', l_dist_mm, color, (-10, 32))

        return cv2_to_base64(vis_img)

    def generate_measurements_structure(self, contours_data: List[Dict], px_to_mm: float) -> Dict:
        """Генерация структуры измерений (только JSON-сериализуемые данные)"""
        results = {
            "rectangles": [],
            "distances": [],
            "top_distance": None,
            "left_distance": None,
            "right_distances": None,
            "total_distance": None,
            "px_to_mm": float(px_to_mm),
            "measurements": [],
            "state": True,
            "fault": False,
            "defect_reasons": []
        }

        # Сохраняем контуры в классе для визуализации
        self.contours_by_area = get_contours_by_area(contours_data)

        # Проверка на наличие всех трех контуров
        if not self.contours_by_area or len(self.contours_by_area) < 3:
            results["fault"] = True
            results["defect_reasons"].append("Не найдены все три контура для анализа")
            return results

        external_contour = self.contours_by_area['external']
        left_contour = self.contours_by_area['left']
        right_contour = self.contours_by_area['right']

        external_bbox = external_contour['bounding_box']
        left_bbox = left_contour['bounding_box']
        right_bbox = right_contour['bounding_box']

        # Получаем контуры для точных измерений
        external_contour_points = external_contour.get('contour')
        left_contour_points = left_contour.get('contour')
        right_contour_points = right_contour.get('contour')

        # Заполняем rectangles (только JSON-сериализуемые данные)
        for contour in [external_contour, left_contour, right_contour]:
            bbox = contour['bounding_box']
            results["rectangles"].append({
                "x": bbox['x'],
                "y": bbox['y'],
                "width": bbox['width'],
                "height": bbox['height'],
                "center_x": bbox['center_x'],
                "center_y": bbox['center_y']
            })

        # Размер a: от левого края внешнего контура до левого контура
        a_dist_px = left_bbox['x'] - external_bbox['x']
        a_dist_mm_raw = round(a_dist_px * px_to_mm, 4)
        a_dist_mm = apply_offset('a', a_dist_mm_raw)

        # Размер b: ширина левого контура
        b_dist_px = left_bbox['width']
        b_dist_mm_raw = round(b_dist_px * px_to_mm, 4)
        b_dist_mm = apply_offset('b', b_dist_mm_raw)

        # Размер c: высота левого контура
        left_top_y, left_bottom_y = get_contour_edge_at_x(
            left_contour_points, left_bbox["x"] + int(0.75 * left_bbox["width"])
        )
        c_dist_px = left_bottom_y - left_top_y
        c_dist_mm_raw = round(c_dist_px * px_to_mm, 4)
        c_dist_mm = apply_offset('c', c_dist_mm_raw)

        # Размер d: ширина правого контура
        d_dist_px = right_bbox['width']
        d_dist_mm_raw = round(d_dist_px * px_to_mm, 4)
        d_dist_mm = apply_offset('d', d_dist_mm_raw)

        # Размер e: расстояние между контурами (от правого края левого контура до левого края правого контура)
        e_dist_px = right_bbox['x'] - (left_bbox['x'] + left_bbox['width'])
        if left_contour_points is not None:
            level_y_de = left_bbox["y"] + left_bbox["height"] - int(0.25 * left_bbox["height"])
            _, right_edge_left_contour = get_contour_edge_at_y(left_contour_points, level_y_de)
            if right_edge_left_contour > 0:
                e_dist_px = right_bbox['x'] - right_edge_left_contour
        e_dist_mm_raw = round(e_dist_px * px_to_mm, 4)
        e_dist_mm = apply_offset('e', e_dist_mm_raw)

        # Размер f: ширина левого контура (на уровне 0.25 снизу)
        f_dist_px = left_bbox['width']
        if left_contour_points is not None:
            level_y_de = left_bbox["y"] + left_bbox["height"] - int(0.25 * left_bbox["height"])
            left_edge_f, right_edge_f = get_contour_edge_at_y(left_contour_points, level_y_de)
            if left_edge_f > 0 and right_edge_f > 0:
                f_dist_px = right_edge_f - left_edge_f
        f_dist_mm_raw = round(f_dist_px * px_to_mm, 4)
        f_dist_mm = apply_offset('f', f_dist_mm_raw)

        # Размер g: расстояние между центрами на уровне 0.15 снизу
        g_dist_px = abs(right_bbox['center_x'] - left_bbox['center_x'])
        if left_contour_points is not None:
            y_pos_g = left_bbox["y"] + left_bbox["height"] - int(0.15 * left_bbox["height"])
            left_center_x = get_contour_center_at_y(left_contour_points, y_pos_g)
            if left_center_x > 0:
                g_dist_px = abs(right_bbox['center_x'] - left_center_x)
        g_dist_mm_raw = round(g_dist_px * px_to_mm, 4)
        g_dist_mm = apply_offset('g', g_dist_mm_raw)

        # Размер h: высота внешнего контура на расстоянии 0.05 ширины от правого края
        h_dist_px = external_bbox['height']
        if external_contour_points is not None:
            h_x_pos = external_bbox["x"] + external_bbox["width"] - int(0.05 * external_bbox["width"])
            h_top_y = external_bbox["y"]
            h_bottom_y = external_bbox["y"] + external_bbox["height"]

            # Уточняем границы по реальному контуру
            for y_coord in range(external_bbox["y"], external_bbox["y"] + external_bbox["height"]):
                left_edge, right_edge = get_contour_edge_at_y(external_contour_points, y_coord)
                if left_edge <= h_x_pos <= right_edge:
                    h_top_y = y_coord
                    break

            for y_coord in range(external_bbox["y"] + external_bbox["height"] - 1, external_bbox["y"], -1):
                left_edge, right_edge = get_contour_edge_at_y(external_contour_points, y_coord)
                if left_edge <= h_x_pos <= right_edge:
                    h_bottom_y = y_coord
                    break

            h_dist_px = h_bottom_y - h_top_y
        h_dist_mm_raw = round(h_dist_px * px_to_mm, 4)
        h_dist_mm = apply_offset('h', h_dist_mm_raw)

        # Размер i: от правого контура до правого края
        i_dist_px = (external_bbox['x'] + external_bbox['width']) - (right_bbox['x'] + right_bbox['width'])
        i_dist_mm_raw = round(i_dist_px * px_to_mm, 4)
        i_dist_mm = apply_offset('i', i_dist_mm_raw)

        # Размер j: расстояние между контурами (дублирует e для структуры)
        j_dist_px = right_bbox['x'] - (left_bbox['x'] + left_bbox['width'])
        j_dist_mm_raw = round(j_dist_px * px_to_mm, 4)
        j_dist_mm = apply_offset('j', j_dist_mm_raw)

        # Размер k: от верха внешнего контура до верха левого контура
        k_dist_px = left_bbox['y'] - external_bbox['y']
        k_dist_mm_raw = round(k_dist_px * px_to_mm, 4)
        k_dist_mm = apply_offset('k', k_dist_mm_raw)

        # Размер l: полная ширина внешнего контура
        l_dist_px = external_bbox['width']
        l_dist_mm_raw = round(l_dist_px * px_to_mm, 4)
        l_dist_mm = apply_offset('l', l_dist_mm_raw)

        # Заполняем структуру результатов (только JSON-сериализуемые данные)
        results["left_distance"] = {
            "distance_px": int(a_dist_px),
            "distance_mm": float(a_dist_mm),
            "distance_mm_raw": float(a_dist_mm_raw),
            "label": 'a',
            "width_at_quarter_top": {
                "distance_px": int(f_dist_px),
                "distance_mm": float(f_dist_mm),
                "distance_mm_raw": float(f_dist_mm_raw),
                "label": 'f'
            },
            "top_to_purple": {
                "distance_px": int(c_dist_px),
                "distance_mm": float(c_dist_mm),
                "distance_mm_raw": float(c_dist_mm_raw),
                "label": 'c'
            }
        }

        results["right_distances"] = {
            "width": {
                "distance_px": int(d_dist_px),
                "distance_mm": float(d_dist_mm),
                "distance_mm_raw": float(d_dist_mm_raw),
                "label": 'd'
            },
            "left_to_black": {
                "distance_px": int(e_dist_px),
                "distance_mm": float(e_dist_mm),
                "distance_mm_raw": float(e_dist_mm_raw),
                "label": 'e'
            },
            "black_to_purple": {
                "distance_px": int(b_dist_px),
                "distance_mm": float(b_dist_mm),
                "distance_mm_raw": float(b_dist_mm_raw),
                "label": 'b'
            },
            "right_distance": {
                "distance_px": int(i_dist_px),
                "distance_mm": float(i_dist_mm),
                "distance_mm_raw": float(i_dist_mm_raw),
                "label": 'i'
            },
            "additional_distances": [
                {
                    "type": "line_center_to_rect_center",
                    "distance_px": int(g_dist_px),
                    "distance_mm": float(g_dist_mm),
                    "distance_mm_raw": float(g_dist_mm_raw),
                    "label": 'g'
                },
                {
                    "type": "total_height",
                    "distance_px": int(h_dist_px),
                    "distance_mm": float(h_dist_mm),
                    "distance_mm_raw": float(h_dist_mm_raw),
                    "label": 'h',
                    "components": {
                        "rect_height": {
                            "distance_px": int(external_bbox['height']),
                            "distance_mm": float(round(external_bbox['height'] * px_to_mm, 3))
                        },
                        "top_to_boundary": {
                            "distance_px": int(k_dist_px),
                            "distance_mm": float(k_dist_mm)
                        }
                    }
                }
            ]
        }

        results["top_distance"] = {
            "contour_index": 0,
            "distance_px": int(k_dist_px),
            "distance_mm": float(k_dist_mm),
            "distance_mm_raw": float(k_dist_mm_raw),
            "label": 'k'
        }

        results["distances"] = [{
            "from": 0,
            "to": 1,
            "distance_px": int(j_dist_px),
            "distance_mm": float(j_dist_mm),
            "distance_mm_raw": float(j_dist_mm_raw),
            "label": 'j'
        }]

        results["total_distance"] = {
            "distance_px": int(l_dist_px),
            "distance_mm": float(l_dist_mm),
            "distance_mm_raw": float(l_dist_mm_raw),
            "components": [
                {
                    "name": "left_boundary_to_left_rect",
                    "distance_px": int(a_dist_px),
                    "distance_mm": float(a_dist_mm),
                    "distance_mm_raw": float(a_dist_mm_raw),
                    "label":'a'
                },
                {
                    "name": "left_rect_width",
                    "distance_px": int(f_dist_px),
                    "distance_mm": float(f_dist_mm),
                    "distance_mm_raw": float(f_dist_mm_raw),
                    "label": 'f'
                },
                {
                    "name": "between_rectangles",
                    "distance_px": int(e_dist_px),
                    "distance_mm": float(e_dist_mm),
                    "distance_mm_raw": float(e_dist_mm_raw),
                    "label": 'e'
                },
                {
                    "name": "right_rect_width",
                    "distance_px": int(d_dist_px),
                    "distance_mm": float(d_dist_mm),
                    "distance_mm_raw": float(d_dist_mm_raw),
                    "label": 'd'
                },
                {
                    "name": "right_rect_to_right_boundary",
                    "distance_px": int(i_dist_px),
                    "distance_mm": float(i_dist_mm),
                    "distance_mm_raw": float(i_dist_mm_raw),
                    "label": 'i'
                }
            ],
            "label": 'l'
        }

        # Собираем все измерения
        _collect_all_measurements(results)
        _check_tolerances(results)

        return results

    def comprehensive_analysis(self, base64_frame: str, px_to_mm: float = 0.011535) -> Dict: # было 0.01161
        try:
            original_img = base64_to_cv2(base64_frame)
            if original_img is None:
                return {
                    "rectangles": [],
                    "distances": [],
                    "top_distance": None,
                    "left_distance": None,
                    "right_distances": None,
                    "total_distance": None,
                    "px_to_mm": float(px_to_mm),
                    "measurements": [],
                    "state": False,
                    "fault": True,
                    "defect_reasons": ["Не удалось декодировать изображение"],
                    "visualization": base64_frame
                }

            img_with_contours, contours_data = self.detect_and_draw_precise_contours(original_img)

            if len(contours_data) < 3:
                return {
                    "rectangles": [],
                    "distances": [],
                    "top_distance": None,
                    "left_distance": None,
                    "right_distances": None,
                    "total_distance": None,
                    "px_to_mm": float(px_to_mm),
                    "measurements": [],
                    "state": False,
                    "fault": True,  # Техническая ошибка
                    "defect_reasons": [f"Найдено только {len(contours_data)} контуров, нужно 3"],
                    "visualization": cv2_to_base64(img_with_contours)
                }

            # Создаем визуализацию с использованием контуров из класса
            results = self.generate_measurements_structure(contours_data, px_to_mm)
            results['visualization'] = self.create_measurement_visualization(img_with_contours)

            return results

        except Exception as e:
            print(f"Ошибка анализа: {e}")
            return {
                "rectangles": [],
                "distances": [],
                "top_distance": None,
                "left_distance": None,
                "right_distances": None,
                "total_distance": None,
                "px_to_mm": float(px_to_mm),
                "measurements": [],
                "state": False,
                "fault": True,
                "defect_reasons": [f"Error: {e}"],
                "visualization": base64_frame
            }

def draw_contour_model(
        frame_base64: str,
        px_to_mm: float = 0.011535, # было 0.01161
) -> Tuple[str, Dict]:
    analyzer = ContourAnalyzer()

    results = analyzer.comprehensive_analysis(frame_base64, px_to_mm=px_to_mm)
    visualization = results.pop('visualization', frame_base64)

    return visualization, results
