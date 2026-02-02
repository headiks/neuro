import base64
import math
from typing import Tuple, Dict
import cv2
import numpy as np
from sklearn.cluster import KMeans

# Допуска
RANGES = {
    'a': (0.53, 0.625),     # было (0.5475; 0.6525)
    'b': (1.89, 2.02),
    'c': (1.69, 1.82),
    'd': (1.01, 1.115),
    'f': (1.01, 1.115),
    'h': (4.21, 4.44),
    'i': (0.53, 0.62),     # было (0.5475; 0.6525)
    'k': (0.705, 0.815),    # повышен низ до 0.715 с 0.685
    'l': (4.62, 4.85)       # 4.65
}

# Поправки для допусков
SIZE_OFFSETS = {
    'a': 0.625 - 0.657 + 0.021 + 0.0140 - 0.04,  # -0.032
    'b': 1.945 - 2.090 + 0.030 - 0.0035 + 0.02,  # -0.145
    'c': 1.740 - 1.836 - 0.000 - 0.0140,  # -0.106
    'd': 1.067 - 1.161 + 0.010 - 0.0154,  # -0.094
    'f': 1.067 - 1.068 - 0.045 - 0.0140,  # -0.001
    'j': 0.466 - 0.430 - 0.010 + 0.0000,  # +0.036
    'k': 0.800 - 0.813 + 0.010 + 0.0074,  # -0.013
    'l': 4.790 - 4.730 - 0.400 + 0.0064,  # -0.3336
    'i': 0.660 - 4.551 + 3.920 - 0.0254 + 0.07,  # +0.239
    'h': 4.306 - 4.551 - 0.000 - 0.0140   # -0.245
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
FONT_THICKNESS = 2


def draw_contour(
        frame_base64: str,
        color_range: int = 65,
        min_contour_area: int = 16000,
        contour_offset: int = 2,
        px_to_mm: float = 0.011, # было 0.01161
        ignore_edge_pixels: int = 10,
) -> Tuple[str, Dict]:
    """
    Обрабатывает изображение, находит контуры и измеряет расстояния между объектами.

    Args:
        frame_base64: Изображение в формате base64
        color_range: Диапазон цвета для маски
        min_contour_area: Минимальная площадь контура
        contour_offset: Отступ от границ контура
        px_to_mm: Коэффициент перевода пикселей в миллиметры
        ignore_edge_pixels: Игнорировать пиксели по краям

    Returns:
        Кортеж из (изображение base64, результаты измерений)
    """
    # Флаг, указывающий, содержит ли измерение ошибки
    fault = False

    def apply_offset(this_label: str, this_value_mm: float) -> float:
        """Применяет смещение к измерению и возвращает скорректированное значение"""
        if this_label in SIZE_OFFSETS:
            this_value_mm += SIZE_OFFSETS[this_label]

        return round(this_value_mm, 3)

    def get_color(this_label: str, this_value_mm: float) -> Tuple[int, int, int]:
        """Возвращает цвет в зависимости от соответствия диапазону"""
        nonlocal fault

        # Применение смещения для проверки диапазона
        value_with_offset = apply_offset(this_label, this_value_mm)

        if (
                (this_label in ("a", "i") and (
                        value_with_offset > 0.8 or value_with_offset < 0.4))
                or (this_label == "k" and value_with_offset < 0.5)
                or (this_label == "h" and 4.5 < value_with_offset < 4.1)
                or (this_label == "f" and (-0.5 < value_with_offset < 0.75))
                or (this_label == "l" and (value_with_offset > 5))
                or (this_label in ("b", "c") and (-0.5 < value_with_offset < 1.5))
        ):
            fault = True
            return (30, 247, 250)  # Жёлтый

        if this_label in RANGES:
            min_val, max_val = RANGES[this_label]
            if min_val <= value_with_offset <= max_val:
                return (0, 255, 0)  # Зеленый

            return (0, 0, 255)  # Красный

        return (0, 0, 0)  # Черный

    # Инициализация генератора буквенных меток
    letters = 'abcdefghijklmnopqrstuvwxyz'
    label_counter = 0
    measurements = []

    def next_label() -> str:
        """Генерирует следующую буквенную метку."""
        nonlocal label_counter

        if label_counter < len(letters):
            result_label = letters[label_counter]
            label_counter += 1
            return result_label

        return f"z{label_counter - len(letters)}"

    # Декодируем изображение
    try:
        frame_bytes = base64.b64decode(frame_base64)
        np_array = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

        if frame is None:
            raise ValueError("Не удалось декодировать изображение")

    except Exception as e:
        print(f"Ошибка декодирования изображения: {e}")
        return frame_base64, {
            'rectangles': [],
            'distances': [],
            'top_distances': [],
            'left_distance': None,
            'right_distances': None,
            'px_to_mm': px_to_mm,
            'measurements': [],
            'error': str(e),
            'state': False,
            'fault': True,
            'defect_reasons': [f'Error: {e}']
        }

    # Обработка изображения
    try:
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_dark = np.array([
            max(0, 135 - color_range),
            max(0, 75 - color_range),
            0
        ])

        upper_dark = np.array([
            min(179, 155 + color_range),
            min(255, 100 + color_range),
            min(255, 120 + color_range)
        ])

        mask_dark = cv2.inRange(hsv_frame, lower_dark, upper_dark)
        frame[mask_dark > 0] = [255, 0, 0]

        pixels = hsv_frame.reshape(-1, 3)
        kmeans = KMeans(n_clusters=4)
        kmeans.fit(pixels)
        dominant_colors = kmeans.cluster_centers_.astype(int)

        # Сортируем по частоте встречаемости
        _, counts = np.unique(kmeans.labels_, return_counts=True)
        sorted_indices = np.argsort(-counts)
        dominant_colors = dominant_colors[sorted_indices]

        lower = np.array([
            max(0, dominant_colors[1][0] - color_range),
            max(0, dominant_colors[1][1] - color_range),
            max(0, dominant_colors[1][2] - color_range)
        ])

        upper = np.array([
            min(179, dominant_colors[1][0] + color_range),
            min(255, dominant_colors[1][1] + color_range),
            min(255, dominant_colors[1][2] + color_range)
        ])

        # Создаём маску
        mask = cv2.inRange(hsv_frame, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Закрашиваем маску цветом центроида
        hsv_frame[mask > 0] = dominant_colors[1]
        hsv_frame[mask <= 0] = [0, 0, 0]

        noise_level = cv2.countNonZero(mask) / (mask.shape[0] * mask.shape[1])
        print("Доля тёмных областей на изображении: ", noise_level)

        # Находим контуры
        edges = cv2.Canny(hsv_frame, 100, 200)
        edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    except Exception as e:
        print(f"Ошибка обработки изображения: {e}")
        return frame_base64, {
            'rectangles': [],
            'distances': [],
            'top_distances': [],
            'left_distance': None,
            'right_distances': None,
            'px_to_mm': px_to_mm,
            'measurements': [],
            'error': str(e),
            'state': False,
            'fault': True,
            'defect_reasons': [f'Error: {e}']
        }

    # Фильтруем контуры
    filtered_contours = []
    for cnt in contours:
        try:
            area = cv2.contourArea(cnt)
            if area > min_contour_area:
                perimeter = cv2.arcLength(cnt, True)
                if perimeter > 0 and 4 * np.pi * area / (perimeter ** 2) > 0.1:
                    filtered_contours.append(cnt)
        except Exception as e:
            print(f"Ошибка фильтрации контуров: {e}")
            continue

    # Подготовка результатов
    result = frame.copy()
    rectangles = []

    for cnt in filtered_contours:
        try:
            x, y, w, h = cv2.boundingRect(cnt)
            x, y = x + contour_offset, y + contour_offset
            w, h = max(1, w - 2 * contour_offset), max(1, h - 2 * contour_offset)

            rectangles.append({
                'left': x, 'right': x + w, 'top': y, 'bottom': y + h,
                'width': w, 'height': h,
                'center_x': x + w // 2,
                'center_y': y + h // 2
            })

        except Exception as e:
            print(f"Ошибка подготовки результатов: {e}")
            continue

    if not rectangles:
        try:
            _, buffer = cv2.imencode(".jpg", result)
            result_base64 = base64.b64encode(buffer).decode('utf-8')

        except Exception as e:
            print(f"Ошибка обнаружения прямоугольника {e}")
            result_base64 = frame_base64

        return result_base64, {
            'rectangles': [],
            'distances': [],
            'top_distances': [],
            'left_distance': None,
            'right_distances': None,
            'px_to_mm': px_to_mm,
            'measurements': [],
            'state': False,
            'fault': True,
            'defect_reasons': ['Error: no rectangles']
        }

    # Находим самый левый и самый правый прямоугольники
    try:
        leftmost_rect = min(rectangles, key=lambda r: r['left'])
        rightmost_rect = max(rectangles, key=lambda r: r['right'])

    except Exception as e:
        print(
            f"Наиболее левый и правый прямоугольники не обнаружены,"
            f" устанавливаю значения по умолчанию: {e}"
        )
        leftmost_rect = rectangles[0]
        rightmost_rect = rectangles[-1] if len(rectangles) > 1 else rectangles[0]

    def find_boundary(
            current_start_x: int,
            current_start_y: int,
            direction: int,
            axis: int,
            find_purple: bool = False,
            find_dark: bool = False,
    ) -> int:
        """
        Находит границу в указанном направлении.


        Args:
            current_start_x: Начальная x-координата
            current_start_y: Начальная y-координата
            direction: Направление поиска (1 или -1)
            axis: Ось поиска (0 - x, 1 - y)
            find_purple: Искать фиолетовый цвет
            find_dark: Искать темные пиксели

        Returns:
            Координата границы
        """
        current = current_start_x if axis == 0 else current_start_y
        current_boundary = current
        limit = frame.shape[1] if axis == 0 else frame.shape[0]
        limit = limit if direction == 1 else -1
        search_radius = 10
        ignore_pixels = 0

        # Пропускаем игнорируемые пиксели
        for _ in range(ignore_pixels):
            current += direction
            if (direction > 0 and current >= limit) or (direction < 0 and current <= limit):
                return current_boundary

        # Ищем границу
        while (direction > 0 and current < limit) or (direction < 0 and current > limit):
            condition = False

            try:
                if axis == 0:
                    # Горизонтальная линия
                    y_start = max(0, current_start_y - search_radius)
                    y_end = min(frame.shape[0], current_start_y + search_radius)

                    if find_purple:
                        roi = frame[y_start:y_end, current:current + 1]
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

                        purple_pixels = (
                                (hsv_roi[:, :, 0] >= max(
                                    0, dominant_colors[0][0] - color_range // 2)) &
                                (hsv_roi[:, :, 0] <= min(
                                    179, dominant_colors[0][0] + color_range // 2)) &
                                (hsv_roi[:, :, 1] >= max(
                                    0, dominant_colors[0][1] - color_range // 2)) &
                                (hsv_roi[:, :, 1] <= min(
                                    255, dominant_colors[0][1] + color_range // 2)) &
                                (hsv_roi[:, :, 2] >= max(
                                    0, dominant_colors[0][2] - color_range // 2)) &
                                (hsv_roi[:, :, 2] <= min(
                                    255, dominant_colors[0][2] + color_range // 2))
                        )

                        condition = np.sum(purple_pixels) > (purple_pixels.size * 0.05)
                    elif find_dark:
                        roi_mask = mask_dark[y_start:y_end, current:current + 1]
                        condition = np.mean(roi_mask) > 0.05
                    else:
                        condition = np.any(mask[y_start:y_end, current] <= 0)
                else:
                    # Вертикальная линия
                    current_x_start = max(0, current_start_x - search_radius)
                    current_x_end = min(frame.shape[1], current_start_x + search_radius)

                    if find_purple:
                        roi = frame[current:current + 1, current_x_start:current_x_end]
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

                        purple_pixels = (
                                (hsv_roi[:, :, 0] >= max(
                                    0, dominant_colors[0][0] - color_range // 2)) &
                                (hsv_roi[:, :, 0] <= min(
                                    179, dominant_colors[0][0] + color_range // 2)) &
                                (hsv_roi[:, :, 1] >= max(
                                    0, dominant_colors[0][1] - color_range // 2)) &
                                (hsv_roi[:, :, 1] <= min(
                                    255, dominant_colors[0][1] + color_range // 2)) &
                                (hsv_roi[:, :, 2] >= max(
                                    0, dominant_colors[0][2] - color_range // 2)) &
                                (hsv_roi[:, :, 2] <= min(
                                    255, dominant_colors[0][2] + color_range // 2))
                        )

                        condition = np.sum(purple_pixels) > (purple_pixels.size * 0.05)
                    elif find_dark:
                        roi_mask = mask_dark[current:current + 1, current_x_start:current_x_end]
                        condition = np.mean(roi_mask) > 0.75
                    else:
                        condition = np.any(mask[current, current_x_start:current_x_end] <= 0)

            except Exception as e:
                print(f"Ошибка определения границы: {e}")
                condition = False

            if condition:
                return current
            current += direction

        return current_boundary

    # Обработка левого прямоугольника
    left_distances = {}
    if rectangles:
        try:
            center_y = (leftmost_rect['top'] + leftmost_rect['bottom']) // 2
            x_start = leftmost_rect['left']

            y_offsets = [0, -32, 32, -64, 64]
            left_boundaries = [
                find_boundary(
                    x_start - ignore_edge_pixels * 4, center_y + offset, -1,
                    0, find_dark=True) + ignore_edge_pixels // 5
                for offset in y_offsets
            ]

            left_boundary = left_boundaries[0]
            dist_px = x_start - left_boundaries[0]
            dist_px = max(0, dist_px)
            dist_mm = round(dist_px * px_to_mm, 3)

            for boundary in left_boundaries:
                dist = x_start - boundary
                dist = max(0, dist)
                dist_translated = round(dist * px_to_mm, 3)
                if 1 > dist_translated > 0.52:
                    dist_px = dist
                    dist_mm = dist_translated
                    left_boundary = boundary

            # Применяем смещение к измерению
            label = next_label()
            dist_mm_with_offset = apply_offset(label, dist_mm)
            measurements.append({
                'label': label,
                'value_mm': dist_mm_with_offset,
                'value_px': dist_px,
                'value_mm_raw': dist_mm,
                'min_value': None,
                'max_value': None,
                'type': 'left_distance'
            })
            color = get_color(label, dist_mm)

            # Визуализация (буква a)
            cv2.line(result, (x_start, center_y), (left_boundary, center_y), color, 2)
            tick_length = 10
            cv2.line(
                result, (x_start, center_y - tick_length),
                (x_start, center_y + tick_length), color, 2
            )
            cv2.line(
                result, (left_boundary, center_y - tick_length),
                (left_boundary, center_y + tick_length), color, 2
            )

            text = f"{dist_mm_with_offset:.2f} {label}"
            text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            text_x = (x_start + left_boundary - text_size[0]) // 2
            text_y = center_y - 15

            cv2.putText(result, text, (text_x, text_y), FONT, FONT_SCALE, color, FONT_THICKNESS)

            left_distances = {
                'distance_px': dist_px,
                'distance_mm': dist_mm_with_offset,
                'distance_mm_raw': dist_mm,
                'label': label
            }

            # Ширина левого прямоугольника (буква b)
            y_position = leftmost_rect['top'] + (leftmost_rect['height'] // 4)
            x_start_rect = leftmost_rect['left']
            x_end_rect = leftmost_rect['right']

            width_px = (x_end_rect - x_start_rect) + ignore_edge_pixels // 3 + int(noise_level * 15)
            width_mm = round(width_px * px_to_mm, 3)

            width_label = next_label()
            width_mm_with_offset = apply_offset(width_label, width_mm)
            measurements.append({
                'label': width_label,
                'value_mm': width_mm_with_offset,
                'value_px': width_px,
                'value_mm_raw': width_mm,
                'min_value': None,
                'max_value': None,
                'type': 'left_width'
            })
            width_color = get_color(width_label, width_mm)

            cv2.line(result, (x_start_rect, y_position), (x_end_rect, y_position), width_color, 2)
            cv2.line(result, (x_start_rect, y_position - tick_length),
                     (x_start_rect, y_position + tick_length), width_color, 2)
            cv2.line(result, (x_end_rect, y_position - tick_length),
                     (x_end_rect, y_position + tick_length), width_color, 2)

            width_text = (f"{width_mm_with_offset:.2f} "
                          f"{width_label}")  # Отображаем значение со смещением
            width_text_size = cv2.getTextSize(width_text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            width_text_x = (x_start_rect + x_end_rect - width_text_size[0]) // 2
            width_text_y = y_position - 15

            cv2.putText(result, width_text, (width_text_x, width_text_y),
                        FONT, FONT_SCALE, width_color, FONT_THICKNESS)

            left_distances['width_at_quarter_top'] = {
                'distance_px': width_px,
                'distance_mm': width_mm_with_offset,  # Сохраняем значение со смещением
                'distance_mm_raw': width_mm,  # Сохраняем исходное значение
                'label': width_label
            }

            # Линия от верхней стороны левого прямоугольника вниз до тёмного контура (буква с)
            try:
                start_x = leftmost_rect['right'] - leftmost_rect['width'] // 4
                start_y = leftmost_rect['top']
                boundary = find_boundary(
                    start_x, start_y + ignore_edge_pixels * 2,
                    1, 1, find_purple=True
                )

                # Рассчитываем расстояние
                dist_px_vertical = (
                        (boundary - start_y) -
                        ignore_edge_pixels // 3 + int(noise_level * 15)
                )
                dist_px_vertical = max(0, dist_px_vertical)
                dist_mm_vertical = round(dist_px_vertical * px_to_mm, 3)

                # Генерируем метку
                m_label = next_label()
                dist_mm_vertical_with_offset = apply_offset(m_label, dist_mm_vertical)
                measurements.append({
                    'label': m_label,
                    'value_mm': dist_mm_vertical_with_offset,
                    'value_px': dist_px_vertical,
                    'value_mm_raw': dist_mm_vertical,
                    'min_value': None,
                    'max_value': None,
                    'type': 'left_top_to_purple'
                })
                m_color = get_color(m_label, dist_mm_vertical)

                # Рисуем линию
                cv2.line(result, (start_x, start_y), (start_x, boundary), m_color, 2)

                # Рисуем метки на концах линии
                tick_length = 10
                cv2.line(result, (start_x - tick_length, start_y),
                         (start_x + tick_length, start_y), m_color, 2)
                cv2.line(result, (start_x - tick_length, boundary),
                         (start_x + tick_length, boundary), m_color, 2)

                # Добавляем текст с измерением (со смещением)
                text = f"{dist_mm_vertical_with_offset:.2f} {m_label}"
                text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
                text_x = start_x + 15
                text_y = (start_y + boundary) // 2 + 32

                cv2.putText(result, text, (text_x, text_y),
                            FONT, FONT_SCALE, m_color, FONT_THICKNESS)

                # Сохраняем данные измерения
                left_distances['top_to_purple'] = {
                    'distance_px': dist_px_vertical,
                    'distance_mm': dist_mm_vertical_with_offset,  # Сохраняем значение со смещением
                    'distance_mm_raw': dist_mm_vertical,  # Сохраняем исходное значение
                    'label': m_label
                }
            except Exception as e:
                print(f"Ошибка при обработке линии в левом прямоугольнике: {e}")
        except Exception as e:
            print(f"Ошибка обработки левого прямоугольника: {e}")

    # Обработка правого прямоугольника
    right_distances = {}
    if rectangles:
        try:
            # Позиция 1/4 снизу прямоугольника
            y_position = rightmost_rect['bottom'] - rightmost_rect['height'] // 4
            x_start = rightmost_rect['left']
            x_end = rightmost_rect['right']

            width_px = x_end - x_start + ignore_edge_pixels // 6 + int(noise_level * 8)
            width_mm = round(width_px * px_to_mm, 3)
            width_label = next_label()
            width_mm_with_offset = apply_offset(width_label, width_mm)
            measurements.append({
                'label': width_label,
                'value_mm': width_mm_with_offset,
                'value_px': width_px,
                'value_mm_raw': width_mm,
                'min_value': None,
                'max_value': None,
                'type': 'right_width'
            })
            width_color = get_color(width_label, width_mm)

            # Ширина прямоугольника (буква d)
            cv2.line(result, (x_start, y_position), (x_end, y_position), width_color, 2)
            tick_length = 10
            cv2.line(result, (x_start, y_position - tick_length),
                     (x_start, y_position + tick_length), width_color, 2)
            cv2.line(result, (x_end, y_position - tick_length),
                     (x_end, y_position + tick_length), width_color, 2)

            width_text = f"{width_mm_with_offset:.2f} {width_label}"
            width_text_size = cv2.getTextSize(width_text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            width_text_x = (x_start + x_end - width_text_size[0]) // 2
            width_text_y = y_position - 15

            cv2.putText(result, width_text, (width_text_x, width_text_y),
                        FONT, FONT_SCALE, width_color, FONT_THICKNESS)

            # Линия от левой стороны до черной границы (буква e)
            black_boundary = find_boundary(leftmost_rect["center_x"], y_position,
                                           1, 0, find_purple=True) - ignore_edge_pixels // 3
            dist_to_black_px = x_start - black_boundary
            dist_to_black_px = max(0, dist_to_black_px)
            dist_to_black_mm = round(dist_to_black_px * px_to_mm, 3)
            to_black_label = next_label()
            dist_to_black_mm_with_offset = apply_offset(to_black_label, dist_to_black_mm)
            measurements.append({
                'label': to_black_label,
                'value_mm': dist_to_black_mm_with_offset,
                'value_px': dist_to_black_px,
                'value_mm_raw': dist_to_black_mm,
                'min_value': None,
                'max_value': None,
                'type': 'left_to_black'
            })
            to_black_color = get_color(to_black_label, dist_to_black_mm)

            # Линия от черной границы до фиолетового (буква f)
            purple_boundary = find_boundary(black_boundary, y_position, -1, 0, find_purple=True)
            dist_black_to_purple_px = (
                    (black_boundary - purple_boundary)
                    + ignore_edge_pixels // 5 - int(noise_level * 6)
            )
            dist_black_to_purple_px = max(0, int(dist_black_to_purple_px))
            dist_black_to_purple_mm = round(dist_black_to_purple_px * px_to_mm, 3)
            to_purple_label = next_label()
            dist_black_to_purple_mm_with_offset = apply_offset(
                to_purple_label, dist_black_to_purple_mm
            )
            measurements.append({
                'label': to_purple_label,
                'value_mm': dist_black_to_purple_mm_with_offset,
                'value_px': dist_black_to_purple_px,
                'value_mm_raw': dist_black_to_purple_mm,
                'min_value': None,
                'max_value': None,
                'type': 'black_to_purple'
            })
            to_purple_color = get_color(to_purple_label, dist_black_to_purple_mm)

            # Рисуем линии разными цветами
            cv2.line(
                result, (x_start, y_position),
                (black_boundary, y_position), to_black_color, 2
            )
            cv2.line(
                result, (black_boundary, y_position),
                (purple_boundary, y_position), to_purple_color, 2
            )

            for x, y, color in [(black_boundary, y_position, to_black_color),
                                (purple_boundary, y_position, to_purple_color)]:
                cv2.line(result, (x, y - tick_length), (x, y + tick_length), color, 2)

            # Первое расстояние (со смещением)
            text1 = f"{dist_to_black_mm_with_offset:.2f} {to_black_label}"
            text_size1 = cv2.getTextSize(text1, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            text_x1 = (x_start + black_boundary - text_size1[0]) // 2
            text_y1 = y_position - 35

            cv2.putText(result, text1, (text_x1, text_y1),
                        FONT, FONT_SCALE, to_black_color, FONT_THICKNESS)

            # Второе расстояние (со смещением)
            text2 = f"{dist_black_to_purple_mm_with_offset:.2f} {to_purple_label}"
            text_size2 = cv2.getTextSize(text2, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            text_x2 = (black_boundary + purple_boundary - text_size2[0]) // 2
            text_y2 = y_position + 25

            cv2.putText(result, text2, (text_x2, text_y2),
                        FONT, FONT_SCALE, to_purple_color, FONT_THICKNESS)

            # Линия от центра линии до центра прямоугольника (буква g)
            line_center_x = (black_boundary + purple_boundary) // 2
            rect_center_x = rightmost_rect['center_x']

            new_y_position = y_position + 50

            new_dist_px = abs(rect_center_x - line_center_x)
            new_dist_mm = round(new_dist_px * px_to_mm, 3)
            center_label = next_label()
            new_dist_mm_with_offset = apply_offset(center_label, new_dist_mm)
            measurements.append({
                'label': center_label,
                'value_mm': new_dist_mm_with_offset,
                'value_px': new_dist_px,
                'value_mm_raw': new_dist_mm,
                'min_value': None,
                'max_value': None,
                'type': 'center_distance'
            })
            center_color = get_color(center_label, new_dist_mm)

            cv2.line(
                result, (line_center_x, new_y_position),
                (rect_center_x, new_y_position), center_color, 2
            )
            cv2.line(
                result, (line_center_x, new_y_position - tick_length),
                (line_center_x, new_y_position + tick_length), center_color, 2
            )
            cv2.line(
                result, (rect_center_x, new_y_position - tick_length),
                (rect_center_x, new_y_position + tick_length), center_color, 2
            )

            new_text = f"{new_dist_mm_with_offset:.2f} {center_label}"
            new_text_size = cv2.getTextSize(new_text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            new_text_x = (line_center_x + rect_center_x - new_text_size[0]) // 2
            new_text_y = new_y_position - 15

            cv2.putText(result, new_text, (new_text_x, new_text_y),
                        FONT, FONT_SCALE, center_color, FONT_THICKNESS)

            # Высота прямоугольника + расстояние от верха до границы (буква h)
            top_y = rightmost_rect['top']
            x_offsets = [0, -32, 32]
            top_boundaries = [
                find_boundary(
                    rightmost_rect['center_x'] + offset,
                    top_y - ignore_edge_pixels * 4, -1, 1, find_dark=True
                )
                for offset in x_offsets
            ]

            top_boundary = top_boundaries[0]
            top_dist_px = top_y - top_boundary + int(noise_level * 5)
            top_dist_px = max(0, top_dist_px)
            top_dist_mm = round(top_dist_px * px_to_mm, 3)

            for boundary in top_boundaries:
                dist = top_y - boundary + int(noise_level * 5)
                dist = max(0, dist)
                dist_translated = round(dist * px_to_mm, 3)
                if (dist_translated > top_dist_mm) and (4.5 > (dist_translated +
                        round(rightmost_rect['height'] + ignore_edge_pixels
                            + int(noise_level * 17) * px_to_mm, 3))):
                    top_boundary = boundary
                    top_dist_px = dist
                    top_dist_mm = dist_translated

            rect_height_px = rightmost_rect['height'] + ignore_edge_pixels + int(noise_level * 17)
            rect_height_mm = round(rect_height_px * px_to_mm, 3)

            total_height_px = rect_height_px + top_dist_px
            total_height_mm = round(total_height_px * px_to_mm, 3)
            height_label = next_label()
            total_height_mm_with_offset = apply_offset(height_label, total_height_mm)
            measurements.append({
                'label': height_label,
                'value_mm': total_height_mm_with_offset,
                'value_px': total_height_px,
                'value_mm_raw': total_height_mm,
                'min_value': None,
                'max_value': None,
                'type': 'total_height'
            })
            height_color = get_color(height_label, total_height_mm)

            line_x = rightmost_rect['right'] + 50
            bottom_y = rightmost_rect['bottom']

            cv2.line(result, (line_x, top_boundary), (line_x, bottom_y), height_color, 2)
            cv2.line(result, (line_x - tick_length, top_boundary),
                     (line_x + tick_length, top_boundary), height_color, 2)
            cv2.line(result, (line_x - tick_length, bottom_y),
                     (line_x + tick_length, bottom_y), height_color, 2)

            total_text = f"{total_height_mm_with_offset:.2f} {height_label}"
            total_text_x = line_x + 20
            total_text_y = (top_boundary + bottom_y) // 2

            cv2.putText(result, total_text, (total_text_x, total_text_y),
                        FONT, FONT_SCALE, height_color, FONT_THICKNESS)

            # Линия вправо от правой стороны (буква i)
            y_position_right = (rightmost_rect['top'] + rightmost_rect['bottom']) // 2
            x_start_right = rightmost_rect['right']
            y_offsets = [0, -32, 32, -64, 64]
            right_boundaries = [
                find_boundary(
                    x_start_right + ignore_edge_pixels * 4,
                    y_position_right + offset,
                    1, 0, find_dark=True
                )
                for offset in y_offsets
            ]

            right_boundary = right_boundaries[0]
            dist_px_right = right_boundary - x_start_right
            dist_px_right = max(0, dist_px_right)
            dist_mm_right = round(dist_px_right * px_to_mm, 3)

            for boundary in right_boundaries:
                dist = boundary - x_start_right
                dist = max(0, dist)
                dist_translated = round(dist * px_to_mm, 3)
                if 0.8 > dist_translated > 0.52:
                    right_boundary = boundary
                    dist_px_right = dist
                    dist_mm_right = dist_translated

            right_label = next_label()
            dist_mm_right_with_offset = apply_offset(right_label, dist_mm_right)
            measurements.append({
                'label': right_label,
                'value_mm': dist_mm_right_with_offset,
                'value_px': dist_px_right,
                'value_mm_raw': dist_mm_right,
                'min_value': None,
                'max_value': None,
                'type': 'right_distance'
            })
            right_color = get_color(right_label, dist_mm_right)

            cv2.line(
                result, (x_start_right, y_position_right),
                (right_boundary, y_position_right), right_color, 2
            )
            cv2.line(
                result, (x_start_right, y_position_right - tick_length),
                (x_start_right, y_position_right + tick_length), right_color, 2
            )
            cv2.line(
                result, (right_boundary, y_position_right - tick_length),
                (right_boundary, y_position_right + tick_length), right_color, 2
            )

            text_right = f"{dist_mm_right_with_offset:.2f} {right_label}"
            text_size_right = cv2.getTextSize(text_right, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            text_x_right = (x_start_right + right_boundary - text_size_right[0]) // 2
            text_y_right = y_position_right - 15

            cv2.putText(result, text_right, (text_x_right, text_y_right),
                        FONT, FONT_SCALE, right_color, FONT_THICKNESS)

            # Сохраняем все расстояния
            right_distances = {
                'width': {
                    'distance_px': width_px,
                    'distance_mm': width_mm_with_offset,
                    'distance_mm_raw': width_mm,
                    'label': width_label
                },
                'left_to_black': {
                    'distance_px': dist_to_black_px,
                    'distance_mm': dist_to_black_mm_with_offset,
                    'distance_mm_raw': dist_to_black_mm,
                    'label': to_black_label
                },
                'black_to_purple': {
                    'distance_px': dist_black_to_purple_px,
                    'distance_mm': dist_black_to_purple_mm_with_offset,
                    'distance_mm_raw': dist_black_to_purple_mm,
                    'label': to_purple_label
                },
                'right_distance': {
                    'distance_px': dist_px_right,
                    'distance_mm': dist_mm_right_with_offset,
                    'distance_mm_raw': dist_mm_right,
                    'label': right_label
                },
                'additional_distances': [
                    {
                        'type': 'line_center_to_rect_center',
                        'distance_px': new_dist_px,
                        'distance_mm': new_dist_mm_with_offset,
                        'distance_mm_raw': new_dist_mm,
                        'label': center_label
                    },
                    {
                        'type': 'total_height',
                        'distance_px': total_height_px,
                        'distance_mm': total_height_mm_with_offset,
                        'distance_mm_raw': total_height_mm,
                        'label': height_label,
                        'components': {
                            'rect_height': {
                                'distance_px': rect_height_px,
                                'distance_mm': rect_height_mm
                            },
                            'top_to_boundary': {
                                'distance_px': top_dist_px,
                                'distance_mm': top_dist_mm
                            }
                        }
                    }
                ]
            }
        except Exception as e:
            print(f"Ошибка обработки правого прямоугольника: {e}")

    # Расстояния между прямоугольниками
    distances = []
    for i in range(len(rectangles)):
        for j in range(i + 1, len(rectangles)):
            try:
                r1, r2 = rectangles[i], rectangles[j]

                dx = max(0, max(r1['left'], r2['left']) - min(r1['right'], r2['right']))
                dy = max(0, max(r1['top'], r2['top']) - min(r1['bottom'], r2['bottom']))
                dist_px = math.sqrt(dx ** 2 + dy ** 2)
                dist_mm = round(dist_px * px_to_mm, 3)

                label = next_label()
                dist_mm_with_offset = apply_offset(label, dist_mm)
                measurements.append({
                    'label': label,
                    'value_mm': dist_mm_with_offset,
                    'value_px': dist_px,
                    'value_mm_raw': dist_mm,
                    'min_value': None,
                    'max_value': None,
                    'type': 'between_rectangles'
                })

                if r1['right'] < r2['left']:
                    x1, x2 = r1['right'], r2['left']
                    y1 = y2 = r1['top'] + (r1['height'] // 4)
                elif r2['right'] < r1['left']:
                    x1, x2 = r2['right'], r1['left']
                    y1 = y2 = r2['top'] + (r2['height'] // 4)
                elif r1['bottom'] < r2['top']:
                    y1, y2 = r1['bottom'], r2['top']
                    x1 = (r1['left'] + r1['right']) // 2
                    x2 = (r2['left'] + r2['right']) // 2
                else:
                    y1, y2 = r2['bottom'], r1['top']
                    x1 = (r2['left'] + r2['right']) // 2
                    x2 = (r1['left'] + r1['right']) // 2

                # Определяем цвет с учетом смещения
                dist_color = get_color(label, dist_mm)

                # Рисуем линию (буква j)
                cv2.line(result, (x1, y1), (x2, y2), dist_color, 2)

                tick_length = 10
                cv2.line(result, (x1, y1 - tick_length), (x1, y1 + tick_length), dist_color, 2)
                cv2.line(result, (x2, y2 - tick_length), (x2, y2 + tick_length), dist_color, 2)

                text = f"{dist_mm_with_offset:.2f} {label}"  # Отображаем значение со смещением
                text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]

                if abs(x2 - x1) > abs(y2 - y1):
                    text_x = (x1 + x2 - text_size[0]) // 2
                    text_y = (y1 + y2) // 2 - 15
                else:
                    text_x = (x1 + x2) // 2 - 30
                    text_y = (y1 + y2 + text_size[1]) // 2

                cv2.putText(result, text, (text_x, text_y),
                            FONT, FONT_SCALE, dist_color, FONT_THICKNESS)

                distances.append({
                    'from': i, 'to': j,
                    'distance_px': dist_px,
                    'distance_mm': dist_mm_with_offset,
                    'distance_mm_raw': dist_mm,
                    'label': label
                })
            except Exception as e:
                print(f"Ошибка определения расстояний между прямоугольниками: {e}")
                continue

    # Расстояния от верхних границ (буква k)
    try:
        center_x = leftmost_rect['left'] + int(
            (leftmost_rect['right'] - leftmost_rect['left']) / 1.25)
        y_start = leftmost_rect['top']

        left_measure = leftmost_rect['left'] + int(2 * leftmost_rect['width'] / 3)
        x_offsets = [0, -48, 48, -96, 96]
        top_boundaries = [
            find_boundary(
                left_measure + offset,
                y_start - ignore_edge_pixels * 4,
                -1, 1, find_dark=True
            )
            for offset in x_offsets
        ]

        top_boundary = top_boundaries[0]
        dist_px_vertical = (y_start - top_boundary) - int(noise_level * 5)
        dist_px_vertical = max(0, dist_px_vertical)
        dist_mm_vertical = round(dist_px_vertical * px_to_mm, 3)

        for boundary in top_boundaries:
            dist = (y_start - boundary) - int(noise_level * 5)
            dist = max(0, dist)
            dist_translated = round(dist * px_to_mm, 3)
            if 0.81 > dist_translated > 0.6975:
                top_boundary = boundary
                dist_px_vertical = dist
                dist_mm_vertical = dist_translated

        label = next_label()
        dist_mm_vertical_with_offset = apply_offset(label, dist_mm_vertical)
        measurements.append({
            'label': label,
            'value_mm': dist_mm_vertical_with_offset,
            'value_px': dist_px_vertical,
            'value_mm_raw': dist_mm_vertical,
            'min_value': None,
            'max_value': None,
            'type': 'top_distance'
        })
        top_color = get_color(label, dist_mm_vertical)

        cv2.line(result, (center_x, y_start), (center_x, top_boundary), top_color, 2)
        tick_length = 10
        cv2.line(result, (center_x - tick_length, y_start),
                 (center_x + tick_length, y_start), top_color, 2)
        cv2.line(result, (center_x - tick_length, top_boundary),
                 (center_x + tick_length, top_boundary), top_color, 2)

        text = f"{dist_mm_vertical_with_offset:.2f} {label}"
        text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
        text_x = center_x - text_size[0] - 15
        text_y = (y_start + top_boundary) // 2 + text_size[1] // 2

        cv2.putText(result, text, (text_x, text_y),
                    FONT, FONT_SCALE, top_color, FONT_THICKNESS)

        top_distance = {
            'contour_index': 0,
            'distance_px': dist_px_vertical,
            'distance_mm': dist_mm_vertical_with_offset,
            'distance_mm_raw': dist_mm_vertical,
            'label': label
        }
    except Exception as e:
        print(f"Ошибка определения расстояния от верхней границы: {e}")

    # Вычисляем суммарный размер (буква l)
    total_distance = {
        'distance_px': 0,
        'distance_mm': 0,
        'distance_mm_raw': 0,
        'components': []
    }

    # 1. От левого контура до левой стенки левого прямоугольника
    if left_distances and 'distance_px' in left_distances:
        left_to_left_rect = left_distances['distance_px']
        total_distance['distance_px'] += left_to_left_rect
        total_distance['components'].append({
            'name': 'left_boundary_to_left_rect',
            'distance_px': left_to_left_rect,
            'distance_mm': left_distances['distance_mm'],
            'distance_mm_raw': left_distances.get('distance_mm_raw', left_distances['distance_mm']),
            'label': left_distances.get('label', '')
        })

    # 2. Ширина левого прямоугольника
    if left_distances and 'width_at_quarter_top' in left_distances:
        left_rect_width = left_distances['width_at_quarter_top']['distance_px']
        total_distance['distance_px'] += left_rect_width
        total_distance['components'].append({
            'name': 'left_rect_width',
            'distance_px': left_rect_width,
            'distance_mm': left_distances['width_at_quarter_top']['distance_mm'],
            'distance_mm_raw': left_distances['width_at_quarter_top'].get(
                'distance_mm_raw',
                left_distances['width_at_quarter_top']['distance_mm']),
            'label': left_distances['width_at_quarter_top'].get('label', '')
        })

    # 3. Расстояние между прямоугольниками
    if distances and len(distances) > 0:
        between_rects = distances[0]['distance_px']
        total_distance['distance_px'] += between_rects
        total_distance['components'].append({
            'name': 'between_rectangles',
            'distance_px': between_rects,
            'distance_mm': distances[0]['distance_mm'],
            'distance_mm_raw': distances[0].get('distance_mm_raw', distances[0]['distance_mm']),
            'label': distances[0].get('label', '')
        })

    # 4. Ширина правого прямоугольника
    if right_distances and 'width' in right_distances:
        right_rect_width = right_distances['width']['distance_px']
        total_distance['distance_px'] += right_rect_width
        total_distance['components'].append({
            'name': 'right_rect_width',
            'distance_px': right_rect_width,
            'distance_mm': right_distances['width']['distance_mm'],
            'distance_mm_raw': right_distances['width'].get(
                'distance_mm_raw', right_distances['width']['distance_mm']),
            'label': right_distances['width'].get('label', '')
        })

    # 5. От правой стенки правого прямоугольника до правой границы
    if right_distances and 'right_distance' in right_distances:
        right_to_right_boundary = right_distances['right_distance']['distance_px']
        total_distance['distance_px'] += right_to_right_boundary
        total_distance['components'].append({
            'name': 'right_rect_to_right_boundary',
            'distance_px': right_to_right_boundary,
            'distance_mm': right_distances['right_distance']['distance_mm'],
            'distance_mm_raw': right_distances['right_distance'].get(
                'distance_mm_raw',
                right_distances['right_distance']['distance_mm']),
            'label': right_distances['right_distance'].get('label', '')
        })

    # Конвертируем суммарное расстояние в мм
    total_distance_raw = round((total_distance['distance_px'] + ignore_edge_pixels
                                + int(noise_level * 9)) * px_to_mm, 3)

    # Применяем смещение к суммарному расстоянию
    total_label = next_label()
    total_distance_mm = apply_offset(total_label, total_distance_raw)
    total_distance['distance_mm'] = total_distance_mm
    total_distance['distance_mm_raw'] = total_distance_raw

    measurements.append({
        'label': total_label,
        'value_mm': total_distance_mm,
        'value_px': total_distance['distance_px'],
        'value_mm_raw': total_distance_raw,
        'min_value': None,
        'max_value': None,
        'type': 'total_distance'
    })
    total_distance['label'] = total_label
    total_color = get_color(total_label, total_distance_raw)

    # Визуализация суммарного размера
    if len(rectangles) >= 2:
        try:
            left_bound = left_boundary
            right_bound = right_boundary
            y_pos = rectangles[0]['bottom']

            cv2.line(result, (left_bound, y_pos), (right_bound, y_pos), total_color, 2)

            tick_length = 15
            cv2.line(result, (left_bound, y_pos - tick_length),
                     (left_bound, y_pos + tick_length), total_color, 2)
            cv2.line(result, (right_bound, y_pos - tick_length),
                     (right_bound, y_pos + tick_length), total_color, 2)

            text = f"{total_distance_mm:.2f} {total_label}"
            text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
            text_x = (left_bound + right_bound - text_size[0]) // 2
            text_y = y_pos - 10

            cv2.putText(result, text, (text_x, text_y),
                        FONT, FONT_SCALE, total_color, FONT_THICKNESS)
        except Exception as e:
            print(f"Ошибка визуализации суммарного размера: {e}")

    # Проверка на брак
    defect_reasons = []
    for m in measurements:
        label = m['label']
        value_mm = m['value_mm']
        if label in RANGES:
            min_val, max_val = RANGES[label]
            if not (min_val <= value_mm <= max_val):
                defect_reasons.append(
                    f"{label}: {value_mm:.2f}({min_val:.2f}-{max_val:.2f}"
                )

    state = len(defect_reasons) == 0

    # Кодируем результат
    try:
        _, buffer = cv2.imencode(".jpg", result)
        result_base64 = base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        print(f"Ошибка кодирования выходного изображения: {e}")
        result_base64 = frame_base64

    print("\nMeasurement values in pixels:")
    for m in measurements:
        print(
            f"{m['label']}: {m['value_px']} px (raw: {m.get(
                'value_mm_raw', m['value_mm']):.3f} mm, "
            f"with offset: {m['value_mm']:.3f} mm)")

    if 'total_distance' in locals():
        print("\nTotal distance components in pixels:")
        for comp in total_distance.get('components', []):
            print(
                f"{comp['name']}: {comp['distance_px']} px (raw: {comp.get(
                    'distance_mm_raw', comp['distance_mm']):.3f} mm, "
                f"with offset: {comp['distance_mm']:.3f} mm)")
        print(
            f"Total: {total_distance['distance_px']} px (raw: "
            f"{total_distance['distance_mm_raw']:.3f} mm, "
            f"with offset: {total_distance['distance_mm']:.3f} mm)")

    return result_base64, {
        'rectangles': [{'x': r['left'], 'y': r['top'],
                        'width': r['width'], 'height': r['height'],
                        'center_x': r['center_x'], 'center_y': r['center_y']}
                       for r in rectangles],
        'distances': distances,
        'top_distance': top_distance,
        'left_distance': left_distances,
        'right_distances': right_distances,
        'total_distance': total_distance,
        'px_to_mm': px_to_mm,
        'measurements': measurements,
        'state': state,
        'fault': fault,
        'defect_reasons': defect_reasons
    }
