@echo off
echo Запуск гибридной системы детекции огня и дыма...
echo.

REM Проверка наличия моделей
if not exist onnx_models\effnet_b0.onnx (
    echo Ошибка: EfficientNet модель не найдена!
    echo Запустите: python efficientnet/export_onnx.py
    pause
    exit /b 1
)

if not exist onnx_models\best.onnx (
    echo Ошибка: YOLOv5 модель не найдена!
    echo Скопируйте модель: copy yolov5\runs\train\exp2\weights\best.onnx onnx_models\
    pause
    exit /b 1
)

echo Доступные команды:
echo 1. Веб-камера: python hybrid_inference.py --video 0
echo 2. Тестовое видео: python hybrid_inference.py --video test.mp4
echo 3. Сохранение видео: python hybrid_inference.py --video 0 --save
echo.

REM Запуск с веб-камерой
python hybrid_inference.py --video 0 --save --show_fps
pause