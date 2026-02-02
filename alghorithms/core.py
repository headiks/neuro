import json
import time

from project.alghorithms.rectification import rectification_algorithm
from project.application.addition.colors import color_mode
from project.station.requests import move_to_home, move_to_coordinates
from project.configuration.worker import write_to_json, read_from_json, read_json_to_list
from project.station.connection import establish_connection, close_connection
from project.application.addition.snake_buttons import change_snake_button_color
from project.application.layers.statistics import count_stats
from project.application.layers.quality_map import refresh_snake_buttons


def main_algorithm(app_page, snake_buttons):
    """
    Главный алгоритм проверки палеты. Последовательно продвигается по всем
    ячейкам палеты, измеряет их и делает заключение о годности каждой ячейки.

    :param app_page: Страница приложения для обновления цветов ячеек в зависимости от их годности
    :param snake_buttons: Массив кнопок, содержащий индексы и порядок следования ячеек
    :return: None
    """

    def wait_for_processing(first_cell = False):
        """
        Вспомогательная функция, разрешающая захват изображения
        с камеры для дальнейшего обнаружения дефектов.
        :return: None
        """
        if first_cell:
            time.sleep(1)
        write_to_json("project/station/statuses.json",
                      "moved_to_cell",
                      1)
        time.sleep(.5)
        write_to_json("project/station/statuses.json",
                      "right_view_waiting",
                      1)
        time.sleep(2.0)
        write_to_json("project/station/statuses.json",
                      "moved_to_cell",
                      0)
        time.sleep(.75)

    # Текстовые поля во вкладке "Статистика", содержащие
    # информацию о количестве проверенных/годных/бракованных деталей
    text_fields = [app_page.controls[0].tabs[6].content.controls[0].
                   content.controls[0].controls[2].controls[0],
                   app_page.controls[0].tabs[6].content.controls[0].
                   content.controls[0].controls[2].controls[1],
                   app_page.controls[0].tabs[6].content.controls[0].
                   content.controls[0].controls[3].controls[0],
                   app_page.controls[0].tabs[6].content.controls[0].
                   content.controls[0].controls[3].controls[1]]

    if read_from_json("project/configuration/launch.json", "certain_start") == "true":
        certain_flag = True
    else:
        certain_flag = False
    certain_vert = min(4, read_from_json("project/configuration/launch.json", "certain_vert") - 1)
    certain_hor = min(4, read_from_json("project/configuration/launch.json", "certain_hor") - 1)
    if certain_vert % 2 == 1:
        certain_hor = 4 - certain_hor

    # Файл, в который будет записываться статистика
    with open("project/configuration/statistics.json", "w", encoding="utf-8") as file:
        json.dump([], file, ensure_ascii=False, indent=4)

    # Установка соединения со станцией на время выполнения алгоритма.
    connection = establish_connection(app_page)

    if connection is not None:
        # В начале алгоритма годность всех ячеек обнуляется
        application_colors = color_mode()
        for button in snake_buttons:
            change_snake_button_color(button, application_colors["inactive"])

        if certain_flag is False:
            quality_data = [[[[2 for _ in range(6)] for _ in range(5)]
                             for _ in range(5)] for _ in range(5)]
            with open('project/configuration/quality_map.json', 'w', encoding="UTF-8") as f:
                json.dump(quality_data, f, indent=2)
            for i in range(5):
                for j in range(5):
                    refresh_snake_buttons(i, j)

        # Но в случае, если выполняется неполный алгоритм,
        # обнуляются только те ячейки, которые будут им затронуты
        elif certain_flag is True:
            with open('project/configuration/quality_map.json', 'r', encoding="UTF-8") as f:
                quality_data = json.load(f)

            for i in range(5):
                for j in range(5):
                    if (i > certain_vert) or (i == certain_vert and j >= certain_hor):
                        quality_data[i][j] = [[2 for _ in range(6)] for _ in range(5)]

            with open('project/configuration/quality_map.json', 'w', encoding="UTF-8") as f:
                json.dump(quality_data, f, indent=2)

            for i in range(5):
                for j in range(5):
                    if (i > certain_vert) or (i == certain_vert and j >= certain_hor):
                        refresh_snake_buttons(i, j)

        write_to_json("project/configuration/position.json", "condition", 0)

        # # Калибровка и перемещение станции на координаты первой ячейки
        move_to_home(connection)
        move_to_coordinates(connection,
            read_from_json("project/configuration/coordinates.json",
            "x_coordinate_of_the_first_cell"),
            read_from_json("project/configuration/coordinates.json",
            "y_coordinate_of_the_first_cell"),
            read_from_json("project/configuration/coordinates.json",
            "z_coordinate_of_the_first_cell"))

        write_to_json("project/station/statuses.json", "moved_to_home", 1)
        time.sleep(.5)
        write_to_json("project/station/statuses.json", "right_view_waiting", 1)
        time.sleep(1)
        write_to_json("project/station/statuses.json", "moved_to_home", 0)

        button_number = 0
        with open('project/configuration/quality_map.json', 'r', encoding="UTF-8") as f:
            quality_data = json.load(f)

        # Прохождение по всем ячейкам:
        for t in range(5):
        # for t in range(1):
            # Если активен режим неполного алгоритма
            if certain_flag is True:
                # Если целевая деталь по вертикали ещё не достигнута, пропускаем и едем вниз
                if t < certain_vert:
                    move_to_coordinates(
                        connection,
                        read_from_json(
                            "project/configuration/coordinates.json",
                            "current_coordinate_of_the_station_by_x"),
                        read_from_json(
                            "project/configuration/coordinates.json",
                            "current_coordinate_of_the_station_by_y") -
                        read_from_json(
                            "project/configuration/launch.json",
                            "distance_between_vertical_centers") * 5 - 3.2,
                        read_from_json(
                            "project/configuration/coordinates.json",
                            "current_coordinate_of_the_station_by_z"))
                    continue

            for k in range(5):
                # Если активен режим неполного алгоритма
                if certain_flag is True:
                    # Если целевая деталь достигнута по вертикали,
                    # но ещё не достигнута по горизонтали, едем дальше
                    if t == certain_vert:
                        # Если строка чётная
                        if (t % 2 == 0) and (k < certain_hor):
                            move_to_coordinates(
                                connection,
                                read_from_json(
                                    "project/configuration/coordinates.json",
                                    "current_coordinate_of_the_station_by_x") +
                                read_from_json(
                                    "project/configuration/launch.json",
                                    "distance_between_horizontal_centers") * 6 + 3.2,
                                read_from_json(
                                    "project/configuration/coordinates.json",
                                    "current_coordinate_of_the_station_by_y"),
                                read_from_json(
                                    "project/configuration/coordinates.json",
                                    "current_coordinate_of_the_station_by_z"))
                            continue
                        # Если строка нечётная
                        elif t % 2 == 1:
                            if k == 0:
                                move_to_coordinates(
                                    connection,
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_x") +
                                    read_from_json(
                                        "project/configuration/launch.json",
                                        "distance_between_horizontal_centers") * 6 * 4 + 3.2 * 4,
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_y"),
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_z"))
                            if k < certain_hor:
                                move_to_coordinates(
                                    connection,
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_x") -
                                    read_from_json(
                                        "project/configuration/launch.json",
                                        "distance_between_horizontal_centers") * 6 - 3.2,
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_y"),
                                    read_from_json(
                                        "project/configuration/coordinates.json",
                                        "current_coordinate_of_the_station_by_z"))
                                continue

                button_number = 0
                with open('project/configuration/quality_map.json', 'r', encoding="UTF-8") as f:
                    quality_data = json.load(f)
                for l in range(30):
                    change_snake_button_color(snake_buttons[l], application_colors["inactive"])

                for i in range(5):
                    for j in range(6):
                        if read_from_json("project/station/statuses.json", "stopped") == 0:
                            mode = "down"
                            trials_number = 0
                            while read_from_json("project/station/statuses.json", "paused") != 0:
                                current_z = read_from_json("project/configuration/coordinates.json",
                                                           "current_coordinate_of_the_station_by_z")

                                while read_from_json(
                                        "project/station/statuses.json", "need_moving") == 1:
                                    if read_from_json("project/station/statuses.json",
                                                      "moving_completed") == 0:
                                        print("Обнаружена необходимость докалибровки.")
                                        write_to_json("project/station/statuses.json",
                                                      "moving_completed", 1)
                                        write_to_json(
                                            "project/station/statuses.json",
                                            "paused", 0
                                        )
                                        if mode == "down":
                                            if current_z > 4.0:
                                                if trials_number < 50:
                                                    print(
                                                        f"Смещаюсь вниз на 0.1 мм с позиции {
                                                        current_z}."
                                                    )
                                                    move_to_coordinates(
                                                        connection,
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_x"),
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_y"),
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_z") - 0.1
                                                    )
                                                    trials_number += 1
                                                elif trials_number >= 5:
                                                    mode = "up"
                                                    trials_number = 0
                                            elif current_z <= 4.0:
                                                mode = "up"
                                                trials_number = 0
                                        elif mode == "up":
                                            if current_z < 20.0:
                                                if trials_number < 50:
                                                    print(
                                                        f"Смещаюсь вверх на 0.1 мм с позиции {
                                                        current_z}."
                                                    )
                                                    move_to_coordinates(
                                                        connection,
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_x"),
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_y"),
                                                        read_from_json(
                                                            "project/configuration/coordinates.json",
                                                            "current_coordinate_of_the_station_by_z") + 0.1
                                                    )
                                                    trials_number += 1
                                                elif trials_number >= 5:
                                                    mode = "down"
                                                    trials_number = 0
                                            elif current_z >= 20.0:
                                                mode = "up"
                                                trials_number = 0

                                    elif read_from_json(
                                            "project/station/statuses.json",
                                            "moving_completed") == 1:
                                        print(
                                            "Движение завершено, закрываю запрос на перемещение."
                                        )
                                        write_to_json(
                                            "project/station/statuses.json",
                                            "moving_completed", 2
                                        )
                                        write_to_json(
                                            "project/station/statuses.json",
                                            "need_moving", 0
                                        )
                                        write_to_json(
                                            "project/station/statuses.json",
                                            "paused", 0
                                        )

                                time.sleep(0.1)

                            text_fields[1].value = str(int(text_fields[1].value) + 1)
                            text_fields[1].update()

                            def process_analysis_results(file_path):
                                try:
                                    # Открываем и читаем JSON файл
                                    with open(file_path, 'r', encoding='utf-8') as f:
                                        analysis = json.load(f)

                                    # Проверяем состояние изделия
                                    if analysis.get('state'):
                                        print("Изделие годно")
                                        # Действие для годного изделия
                                        change_snake_button_color(
                                            snake_buttons[button_number],
                                            application_colors["green"])
                                        if t % 2 == 0:
                                            quality_data[t][k][i][j] = 1
                                        elif t % 2 == 1:
                                            quality_data[t][4 - k][i][j] = 1
                                    else:
                                        if analysis.get('fault'):
                                            print("Изделие требует перепроверки")
                                            # Действие при необходимости перепроверки
                                            change_snake_button_color(
                                                snake_buttons[button_number],
                                                application_colors["yellow"])
                                            if t % 2 == 0:
                                                quality_data[t][k][i][j] = 3
                                            elif t % 2 == 1:
                                                quality_data[t][4 - k][i][j] = 3
                                        else:
                                            print("Изделие браковано")
                                            defect_reasons = analysis.get('defect_reasons', [])

                                            if defect_reasons:
                                                print("Причины брака:")
                                                for reason in defect_reasons:
                                                    print(f" - {reason}")
                                                # Действие при наличии причин брака
                                                change_snake_button_color(
                                                    snake_buttons[button_number],
                                                    application_colors["red"])
                                                if t % 2 == 0:
                                                    quality_data[t][k][i][j] = 0
                                                elif t % 2 == 1:
                                                    quality_data[t][4 - k][i][j] = 0

                                except FileNotFoundError:
                                    print(f"Ошибка: файл {file_path} не найден")
                                except json.JSONDecodeError:
                                    print(f"Ошибка: файл {file_path} содержит некорректный JSON")
                                except Exception as e:
                                    print(f"Произошла ошибка: {str(e)}")

                            process_analysis_results("project/configuration/analysis_results.json")

                            if j < 5:
                                if i % 2 == 0:
                                    move_to_coordinates(
                                        connection,
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_x") +
                                        read_from_json(
                                            "project/configuration/launch.json",
                                            "distance_between_horizontal_centers"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_y"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_z"))
                                    if i == 0 and j == 0:
                                        wait_for_processing(first_cell=True)
                                    else:
                                        wait_for_processing()
                                elif i % 2 == 1:
                                    move_to_coordinates(
                                        connection,
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_x") -
                                        read_from_json(
                                            "project/configuration/launch.json",
                                            "distance_between_horizontal_centers"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_y"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_z"))
                                    wait_for_processing()
                            elif j == 5:
                                if i < 4:
                                    move_to_coordinates(
                                        connection,
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_x"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_y") -
                                        read_from_json(
                                            "project/configuration/launch.json",
                                            "distance_between_vertical_centers"),
                                        read_from_json(
                                            "project/configuration/coordinates.json",
                                            "current_coordinate_of_the_station_by_z"))
                                    wait_for_processing()
                                else:
                                    wait_for_processing()
                        else:
                            break

                        write_to_json("project/configuration/position.json", "condition", 1)


                        button_number += 1

                if read_from_json("project/station/statuses.json", "stopped") == 1:
                    write_to_json(
                        "project/station/statuses.json",
                        "right_view_waiting",
                        0)
                    close_connection(connection)
                    break

                if k < 4:
                    if t % 2 == 0:
                        move_to_coordinates(
                            connection,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_x") +
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_horizontal_centers") + 3.2,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_y") +
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_vertical_centers") * 4,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_z"))
                        wait_for_processing()
                    elif t % 2 == 1:
                        move_to_coordinates(
                            connection,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_x") -
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_horizontal_centers") * 11 - 3.2,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_y") +
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_vertical_centers") * 4,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_z"))
                        wait_for_processing()
                elif k == 4:
                    if t == 4:
                    # if t == 0:
                        wait_for_processing()
                    elif t < 4:
                        move_to_coordinates(
                            connection,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_x") -
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_horizontal_centers") * 5,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_y") -
                            read_from_json(
                                "project/configuration/launch.json",
                                "distance_between_vertical_centers") - 3.2 ,
                            read_from_json(
                                "project/configuration/coordinates.json",
                                "current_coordinate_of_the_station_by_z"))
                        wait_for_processing()

                with open('project/configuration/quality_map.json', 'w', encoding="UTF-8") as f:
                    json.dump(quality_data, f, indent=2)

                if t % 2 == 0:
                    refresh_snake_buttons(t, k)
                    print(f"Обновляю столбец {k}, строку {t}")
                elif t % 2 == 1:
                    refresh_snake_buttons(t, 4 - k)
                    print(f"Обновляю столбец {4 - k}, строку {t}")
                app_page.update()

        # Разрыв соединения со станцией после выполнения алгоритма.
        write_to_json(
            "project/station/statuses.json",
            "right_view_waiting",
            0)
        close_connection(connection)
    elif connection is None:
        return None

    # Расчёт статистики по итогам проверки палеты и
    # последующее обновление графиков во вкладке "Статистика"
    write_to_json("project/configuration/graph.json", "total_schemes", int(text_fields[0].value))
    write_to_json("project/configuration/graph.json", "checked_schemes", int(text_fields[1].value))
    write_to_json("project/configuration/graph.json", "good_schemes", int(text_fields[2].value))
    write_to_json("project/configuration/graph.json", "bad_schemes", int(text_fields[3].value))
    y_vals = read_json_to_list("project/configuration/statistics.json")
    controls = count_stats(y_vals)
    app_page.controls[0].tabs[6].content.controls[0].\
        content.controls[2].controls[0] = controls[0]
    app_page.controls[0].tabs[6].content.controls[0].\
        content.controls[2].controls[1] = controls[1]
    app_page.update()

    # Проверка на необходимость запуска алгоритма перепроверки
    with open('project/configuration/quality_map.json', 'r', encoding="UTF-8") as f:
        quality_data = json.load(f)

    fault_flag = any(
        quality_data[a][b][c][d] == 3
        for a in range(5)
        for b in range(5)
        for c in range(5)
        for d in range(6)
    )

    if fault_flag is True:
        if read_from_json("project/station/statuses.json", "stopped") == 0:
            rectification_algorithm(app_page, snake_buttons)

    write_to_json(
        "project/station/statuses.json",
        "stopped",
        0)

    return None
