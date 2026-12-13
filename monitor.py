"""Учебный прототип анализа кадров фотоловушек."""
from pathlib import Path
import csv
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def analyze_photos(photo_folder='photos', output_folder='results'):
    # Загружаем готовый обученный каскад для поиска лиц.
    # Переобучать его на своих данных не требуется.
    model_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    model = cv2.CascadeClassifier(model_path)
    if model.empty():
        raise RuntimeError('Не удалось загрузить модель OpenCV')

    photo_folder = Path(photo_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    if not photo_folder.is_dir():
        raise FileNotFoundError(f'Нет папки {photo_folder}')

    results = []
    # Сортировка нужна, чтобы порядок кадров был одинаковым при повторном запуске.
    for path in sorted(photo_folder.iterdir()):
        if path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue
        # imdecode позволяет открыть и файлы с русскими именами.
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print('Не удалось прочитать:', path.name)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = model.detectMultiScale(gray, scaleFactor=1.1,
                                       minNeighbors=5, minSize=(30, 30))
        # Если найдено хотя бы одно лицо, кадр нужно проверить вручную.
        alert = len(faces) > 0
        status = 'review' if alert else 'not_detected'
        results.append([path.name, len(faces), status])

        for x, y, w, h in faces:
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 180, 0), 2)
        cv2.imencode('.png', image)[1].tofile(output_folder / (path.stem + '_result.png'))
        if alert:
            print('ВНИМАНИЕ: проверить кадр', path.name)

    # Записываем журнал и строим сводный график.
    with open(output_folder / 'report.csv', 'w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'faces_detected', 'status'])
        writer.writerows(results)

    review_count = sum(row[2] == 'review' for row in results)
    no_count = len(results) - review_count
    plt.figure(figsize=(7, 4))
    plt.bar(['Требуют проверки', 'Лица не обнаружены'], [review_count, no_count])
    plt.title('Результаты анализа фотографий')
    plt.ylabel('Количество кадров')
    plt.xlabel('Результат модели')
    plt.tight_layout()
    plt.savefig(output_folder / 'summary.png', dpi=120)
    plt.close()
    print(f'Обработано: {len(results)}. Кадров для проверки: {review_count}.')
    return results


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else 'photos'
    analyze_photos(folder)
