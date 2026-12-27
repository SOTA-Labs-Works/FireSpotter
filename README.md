# FireSpotter · Детекция огня и дыма на CPU

[Илья Трофимов](https://github.com/ilu-shaa) · [S.O.T.A. Labs / ACACIA](https://github.com/SOTA-Labs-Works#tracks)

[Код обработки видео](./hybrid_inference.py) · [Модели ONNX](./onnx_models/) · [Зависимости](./requirements.txt)

[![Python 3.10.11](https://img.shields.io/badge/python-3.10.11-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-green.svg)](https://onnxruntime.ai/)


Гибридная система компьютерного зрения для обнаружения пожара и дыма в реальном времени, использующая двухэтапную архитектуру для оптимального баланса между скоростью и точностью.

## ✨ Особенности

- **🚀 Двухэтапная архитектура**: Быстрый фильтр + точный детектор
- **⚡ Оптимизировано для CPU**: Работает на устройствах с ограниченными ресурсами
- **🎯 Высокая точность**: Подтвержденные метрики на тестовых данных
- **🔧 Готовность к развертыванию**: Модели в формате ONNX
- **📦 Простота использования**: Минимальные зависимости и скрипты для быстрого старта

## 🏗️ Архитектура

Система использует каскадный подход для эффективной обработки видеопотока:

1. **EfficientNet-B0** - быстрый классификатор-фильтр
   - Анализирует каждый кадр в реальном времени
   - Обнаруживает потенциальные угрозы (подозрительные объекты)
   - Фильтрует 95-99% "спокойных" кадров

2. **YOLOv5** - точный детектор объектов
   - Активируется только при срабатывании фильтра
   - Выполняет точную локализацию и классификацию
   - Определяет: "огонь", "дым" или "ложное срабатывание"

```
Видеопоток → EfficientNet-B0 → [Угроза?] → Нет → Следующий кадр
                                  ↓ Да
                                  YOLOv5 → Детекция → Результат + Тревога
```

## 🎥 Видео-демонстрация

<div align="center">

### 📹 Видео-демонстрация
[![Видео-демонстрация FireSpotter](https://img.shields.io/badge/▶_Воспроизвести_видео-FF0000?style=for-the-badge&logo=googledrive&logoColor=white&labelColor=1a1a1a)](https://drive.google.com/file/d/1tdJS1v9JeYlAQ4Rx_n0rNTatNMFhE6ZP/view?usp=sharing)

<img src="https://via.placeholder.com/800x20/FF6B6B/FFFFFF?text=_______________________________" style="width: 800px; max-width: 100%; height: 3px; margin: 10px 0;">

</div>

## 📊 Метрики производительности

### Общая точность YOLOv5
- **mAP@0.5**: 0.788

### Детекция по классам

| Класс | Точность (Precision) | Полнота (Recall) | mAP@0.5 |
|-------|----------------------|------------------|---------|
| **Дым** | 0.839 | 0.786 | **0.834** |
| **Огонь** | 0.721 | 0.710 | **0.742** |

*Система демонстрирует особенно высокую эффективность в обнаружении дыма, что критически важно для раннего предупреждения о пожаре.*

## 🚀 Быстрый старт

### Предварительные требования
- Python 3.10.11
- 4 ГБ ОЗУ (рекомендуется 8 ГБ)
- Веб-камера или видеофайл для тестирования

### Установка

1. Клонируйте репозиторий:
```bash
git clone https://github.com/ilu-shaa/FireSpotter.git
cd FireSpotter
```

2. Установите зависимости:
```bash
pip install -r requirements.txt
```

3. (Опционально) Убедитесь, что ONNX-модели находятся в папке `onnx_models/`
   - Модели уже включены в репозиторий

### Запуск системы

#### Вариант 1: Использование веб-камеры
```bash
python hybrid_inference.py --video 0
```

#### Вариант 2: Использование видеофайла
```bash
python hybrid_inference.py --video path/to/your/video.mp4
```

#### Вариант 3: Использование готового скрипта (Windows)
```bash
run.bat
```

<img width="1278" height="457" alt="image" src="https://github.com/user-attachments/assets/5bac8f16-9964-423d-ae66-ebc3780fb9a6" />

#### Параметры запуска:
- `--video`: источник видео (0 для веб-камеры, путь к файлу)
- `--conf-threshold`: порог уверенности для детекции (по умолчанию: 0.5)
- `--show-fps`: отображение FPS (кадров в секунду)
- `--save-output`: сохранение результата в видеофайл

## 🗂️ Структура проекта

```
FireSpotter/
├── onnx_models/           # Оптимизированные ONNX модели
│   ├── efficientnet_b0.onnx
│   └── yolov5s_fire.onnx
├── yolov5/               # Конфигурация и веса YOLOv5
├── efficientnet/         # Конфигурация EfficientNet
├── hybrid_inference.py   # Основной скрипт для запуска системы
├── test_both_models.py   # Скрипт для тестирования моделей
├── prepare_eff_dataset.py # Скрипт подготовки датасета
├── fire_dataset.yaml     # Конфигурация датасета
├── requirements.txt      # Зависимости Python
├── run.bat              # Скрипт запуска для Windows
└── README.md            # Эта документация
```

## 📝 Использование в своих проектах

### Базовый пример
```python
import cv2
from fire_detector import FireDetector

# Инициализация детектора
detector = FireDetector(
    eff_model_path="onnx_models/efficientnet_b0.onnx",
    yolo_model_path="onnx_models/yolov5s_fire.onnx"
)

# Обработка видеопотока
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Детекция
    result, detections = detector.detect(frame)
    
    # Визуализация результатов
    if detections:
        for det in detections:
            label = f"{det['class']}: {det['confidence']:.2f}"
            cv2.rectangle(result, det['bbox'][:2], det['bbox'][2:], (0, 0, 255), 2)
            cv2.putText(result, label, (det['bbox'][0], det['bbox'][1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    cv2.imshow('Fire Detection', result)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## 🎯 Применение

- **Мониторинг лесов и заповедников** с помощью дронов
- **Промышленная безопасность** на предприятиях
- **Системы видеонаблюдения** в умных городах
- **Раннее предупреждение** о пожарах в жилых зданиях

## 🤝 Вклад в проект

Мы приветствуем вклады в развитие проекта! 

1. Форкните репозиторий
2. Создайте ветку для вашей функции (`git checkout -b feature/AmazingFeature`)
3. Зафиксируйте изменения (`git commit -m 'Add some AmazingFeature'`)
4. Запушьте в ветку (`git push origin feature/AmazingFeature`)
5. Откройте Pull Request



## 🙏 Благодарности

- Разработчикам [YOLOv5](https://github.com/ultralytics/yolov5) и [EfficientNet](https://github.com/lukemelas/EfficientNet-PyTorch)
- Создателям публичных датасетов для детекции пожара и дыма
- Всем контрибьюторам и тестерам проекта

---

⭐ **Если этот проект был полезен, поставьте звезду на GitHub!** ⭐
