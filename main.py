import torch
import cv2

# Завантаження попередньо натренованої моделі YOLOv5 (наприклад, yolov5s)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # Використовуємо 'yolov5s' для швидкої детекції

# Використовуємо камеру (0 — стандартна камера)
cap = cv2.VideoCapture(0)  # 0 для стандартної вебкамери

if not cap.isOpened():
    print("Не вдалося підключити камеру.")
    exit()

while True:
    # Захоплення кадру з камери
    ret, frame = cap.read()
    if not ret:
        print("Не вдалося зчитати кадр.")
        break

    # Виконання детекції об'єктів за допомогою YOLOv5
    results = model(frame)

    # Рендеринг результатів на кадрі
    results.render()  # Наносить розпізнані об'єкти на кадр
    output_frame = results.ims[0].copy()  # Отримуємо оброблений кадр

    # Відображення результату через OpenCV
    cv2.imshow('YOLOv5 Object Detection', output_frame)

    # Вихід з програми при натисканні 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Вихід при натисканні 'q'
        break

cap.release()
cv2.destroyAllWindows()
