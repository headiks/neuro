import cv2
import numpy as np


# Функция для выбора цвета по клику мыши
def select_color(event, x, y, flags, param):
    global target_color, lower_bound, upper_bound

    if event == cv2.EVENT_LBUTTONDOWN:
        # Получаем цвет выбранного пикселя в формате BGR
        target_color = frame[y, x]

        # Преобразуем в HSV для лучшего выделения похожих цветов
        hsv_color = cv2.cvtColor(np.uint8([[target_color]]), cv2.COLOR_BGR2HSV)[0][0]

        # Определяем диапазон похожих цветов
        hue_range = 10
        saturation_range = 40
        value_range = 40

        lower_bound = np.array([hsv_color[0] - hue_range,
                                hsv_color[1] - saturation_range,
                                hsv_color[2] - value_range])
        upper_bound = np.array([hsv_color[0] + hue_range,
                                hsv_color[1] + saturation_range,
                                hsv_color[2] + value_range])

        # Ограничиваем значения в допустимых пределах
        lower_bound = np.clip(lower_bound, 0, 179)
        upper_bound = np.clip(upper_bound, 0, 179)

        print(f"Selected color (BGR): {target_color}")


# Инициализация камеры
cap = cv2.VideoCapture(0)
cv2.namedWindow('Camera')
cv2.setMouseCallback('Camera', select_color)

target_color = None
lower_bound = None
upper_bound = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if target_color is not None:
        # Преобразуем кадр в HSV
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Создаем маску для выбранного цвета
        mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)

        # Находим контуры
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Рисуем контуры зеленым цветом
        for contour in contours:
            if cv2.contourArea(contour) > 100:  # Игнорируем маленькие области
                cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

    # Показываем кадр
    cv2.imshow('Camera', frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()