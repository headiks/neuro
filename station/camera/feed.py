import json
import os
from datetime import datetime
import time
import base64
from json import JSONDecodeError
import threading
import cv2

from project.alghorithms.contour import draw_contour
from project.alghorithms.contour_model import draw_contour_model
from project.station.camera.connection import connect_to_cameras
from project.configuration.worker import read_from_json, write_to_json
from project.station.camera.frame_settings import apply_settings_to_frame


def update_camera_feed(left_image, right_image):
    """
    Запускает поток обновления изображения в контейнере Flet.

    Args:
        left_image (ft.Image): Объект изображения, который нужно обновлять.
        right_image (ft.Image): Дополнительный объект изображения,
                                который обновляется только при смене состояния.
    """
    cameras = connect_to_cameras()

    if not cameras:
        print("Камеры не найдены.")
        return

    def capture_frame(camera):
        """
        Читает кадр с камеры и конвертирует его в base64 для отображения в Flet.

        Args:
            camera (cv2.VideoCapture): Объект видеопотока камеры.

        Returns:
            str: Base64-кодированное изображение или None, если не удалось получить кадр.
        """
        success, frame = camera.read()
        if success:
            frame = apply_settings_to_frame(frame)
            # frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # focus_level = cv2.Laplacian(frame_gray, cv2.CV_64F).var()
            # print(f"Уровень фокуса: {focus_level}")

            # while focus_level < 500:
            #     if read_from_json("project/station/statuses.json", "moving_completed") == 0:
            #         print(f"Уровень фокуса критически мал: {focus_level}. Выполняю докалибровку")
            #         write_to_json("project/station/statuses.json", "paused", 1)
            #         write_to_json("project/station/statuses.json", "need_moving", 1)
            #
            #     elif read_from_json("project/station/statuses.json", "moving_completed") == 2:
            #         print(
            #             f"Уровень фокуса критически мал, несмотря на смещение: {
            #             focus_level}. Выполняю докалибровку"
            #         )
            #         write_to_json("project/station/statuses.json", "moving_completed", 0)
            #         write_to_json("project/station/statuses.json", "need_moving", 1)
            #
            #     time.sleep(0.35)
            #     _, frame = camera.read()
            #     frame = apply_settings_to_frame(frame)
            #     frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            #     focus_level = cv2.Laplacian(frame_gray, cv2.CV_64F).var()
            #     print(f"Уровень фокуса: {focus_level}")
            #
            # print(f"Уровень фокуса нормализован: {focus_level}. Продолжаю проверку.")
            # write_to_json(
            #     "project/station/statuses.json",
            #     "paused", 0
            # )
            # new_z = read_from_json(
            #     "project/configuration/coordinates.json",
            #     "current_coordinate_of_the_station_by_z")
            # write_to_json(
            #     "project/configuration/coordinates.json",
            #     "z_coordinate_of_the_first_cell", new_z)
            # write_to_json("project/station/statuses.json", "moving_completed", 0)
            # write_to_json("project/station/statuses.json", "need_moving", 0)

            _, buffer = cv2.imencode(".jpg", frame)
            encoded_image = base64.b64encode(buffer.tobytes()).decode('utf-8')
            return encoded_image, frame
        return None, None

    def save_left_image(frame):
        """
        Сохраняет изображение из левой камеры в папку project/data/ с текущим временем в названии.

        Args:
            frame: Кадр изображения для сохранения
        """
        try:
            # Создаем папку data, если она не существует
            data_dir = "project/data"
            os.makedirs(data_dir, exist_ok=True)

            # Генерируем имя файла с текущим временем в цифровом формате
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{timestamp}.jpg"
            filepath = os.path.join(data_dir, filename)

            # Сохраняем изображение
            cv2.imwrite(filepath, frame)
            print(f"Изображение сохранено: {filepath}")

        except Exception as e:
            print(f"Ошибка при сохранении изображения: {e}")

    def update_loop(cameras_list):
        while True:
            try:
                if read_from_json(
                        "project/station/statuses.json",
                        "moved_to_home") == 1:
                    if not cameras_list[0].isOpened():
                        cameras_list = []
                        cameras_list = connect_to_cameras()
                    encoded_frame, original_frame = capture_frame(cameras_list[0])
                    if encoded_frame:
                        left_image.src_base64 = encoded_frame
                        left_image.update()

                        # Сохраняем изображение из левой камеры
                        # if original_frame is not None:
                            # save_left_image(original_frame)

                        if read_from_json(
                            "project/station/statuses.json",
                            "right_view_waiting") == 1:
                            if read_from_json(
                                "project/configuration/launch.json",
                                "use_model") == "true":
                                right_image.src_base64, analysis = draw_contour_model(encoded_frame)
                            elif read_from_json(
                                "project/configuration/launch.json",
                                "use_model") == "false":
                                right_image.src_base64, analysis = draw_contour(encoded_frame)
                            right_image.update()
                            write_to_json("project/station/statuses.json",
                                          "right_view_waiting", 0)
                            # Сохранение результатов в JSON файл
                            with open(
                                    "project/configuration/analysis_results.json",
                                    "w", encoding="UTF-8") as f:
                                json.dump(analysis, f, indent=4, ensure_ascii=False)

                            print(f"Состояние изделия: {'Годен' if analysis['state'] else 'Брак'}")
                            if not analysis['state']:
                                print("Причины брака:")
                                for reason in analysis['defect_reasons']:
                                    print(f" - {reason}")
                    else:
                        left_image.src_base64 = ""
                        left_image.update()
                        cameras_list[0].release()
                    time.sleep(0.1)
                elif read_from_json(
                        "project/station/statuses.json",
                        "moved_to_cell") == 1:
                    if not cameras_list[0].isOpened():
                        cameras_list = []
                        cameras_list = connect_to_cameras()
                    encoded_frame, original_frame = capture_frame(cameras_list[0])
                    if encoded_frame:
                        left_image.src_base64 = encoded_frame
                        left_image.update()

                        # Сохраняем изображение из левой камеры
                        # if original_frame is not None:
                        #     save_left_image(original_frame)

                        if read_from_json("project/station/statuses.json",
                                          "right_view_waiting") == 1:
                            if read_from_json(
                                    "project/configuration/launch.json",
                                    "use_model") == "true":
                                right_image.src_base64, analysis = draw_contour_model(encoded_frame)
                            elif read_from_json(
                                    "project/configuration/launch.json",
                                    "use_model") == "false":
                                right_image.src_base64, analysis = draw_contour(encoded_frame)
                            right_image.update()
                            write_to_json("project/station/statuses.json",
                                          "right_view_waiting", 0)
                            # Сохранение результатов в JSON файл
                            with open(
                                    "project/configuration/analysis_results.json",
                                    "w", encoding="UTF-8") as f:
                                json.dump(analysis, f, indent=4, ensure_ascii=False)

                            print(f"Состояние изделия: {'Годен' if analysis['state'] else 'Брак'}")
                            if not analysis['state']:
                                print("Причины брака:")
                                for reason in analysis['defect_reasons']:
                                    print(f" - {reason}")
                    else:
                        left_image.src_base64 = ""
                        left_image.update()
                        cameras_list[0].release()
                    time.sleep(0.1)
            except JSONDecodeError:
                continue

    write_to_json("project/station/statuses.json",
                  "moved_to_home",
                  0)
    thread = threading.Thread(target=update_loop, args=[cameras], daemon=True)
    thread.start()
