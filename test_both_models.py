# test_both_models.py
import onnxruntime as ort
import numpy as np
import cv2
import os

def test_both_models():
    print("🧪 Тестирование обеих ONNX моделей...")
    
    # Пути к моделям
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EFFNET_PATH = os.path.join(BASE_DIR, 'onnx_models', 'effnet_b0.onnx')
    YOLO_PATH = os.path.join(BASE_DIR, 'onnx_models', 'best.onnx')
    
    print(f"📁 Текущая директория: {BASE_DIR}")
    print(f"📂 EfficientNet: {EFFNET_PATH}")
    print(f"📂 YOLOv5: {YOLO_PATH}")
    
    # Проверка существования файлов
    for path, name in [(EFFNET_PATH, "EfficientNet"), (YOLO_PATH, "YOLOv5")]:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024*1024)
            print(f"✅ {name}: найден ({size_mb:.1f} MB)")
        else:
            print(f"❌ {name}: файл не найден")
            return False
    
    print("\n🚀 Загрузка моделей в ONNX Runtime...")
    
    # Настройки сессии
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    try:
        # Загрузка EfficientNet
        print("\n📦 EfficientNet:")
        sess_eff = ort.InferenceSession(EFFNET_PATH, 
                                       providers=['CPUExecutionProvider'],
                                       sess_options=session_options)
        
        # Проверка входов/выходов EfficientNet
        eff_input = sess_eff.get_inputs()[0]
        eff_output = sess_eff.get_outputs()[0]
        print(f"   Вход: {eff_input.name}, форма: {eff_input.shape}")
        print(f"   Выход: {eff_output.name}, форма: {eff_output.shape}")
        
        # Тестовый инференс EfficientNet
        dummy_eff = np.random.randn(1, 3, 224, 224).astype(np.float32)
        out_eff = sess_eff.run(None, {eff_input.name: dummy_eff})
        print(f"   ✅ Тест пройден. Выход: {out_eff[0].shape}, значения: {out_eff[0][0, :3]}")
        
    except Exception as e:
        print(f"❌ Ошибка EfficientNet: {e}")
        return False
    
    try:
        # Загрузка YOLOv5
        print("\n📦 YOLOv5:")
        sess_yolo = ort.InferenceSession(YOLO_PATH,
                                        providers=['CPUExecutionProvider'],
                                        sess_options=session_options)
        
        # Проверка входов/выходов YOLOv5
        yolo_input = sess_yolo.get_inputs()[0]
        yolo_output = sess_yolo.get_outputs()[0]
        print(f"   Вход: {yolo_input.name}, форма: {yolo_input.shape}")
        print(f"   Выход: {yolo_output.name}, форма: {yolo_output.shape}")
        
        # Тестовый инференс YOLOv5
        dummy_yolo = np.random.randn(1, 3, 640, 640).astype(np.float32)
        out_yolo = sess_yolo.run(None, {yolo_input.name: dummy_yolo})
        print(f"   ✅ Тест пройден. Выход: {out_yolo[0].shape}")
        
        # Проверка структуры вывода YOLO
        # Формат: [batch, num_predictions, 7] где 7 = [x, y, w, h, conf, class1_score, class2_score]
        predictions = out_yolo[0].shape[1]
        print(f"   Количество предсказаний: {predictions}")
        
    except Exception as e:
        print(f"❌ Ошибка YOLOv5: {e}")
        return False
    
    print("\n" + "="*50)
    print("🎉 Обе модели успешно загружены и работают!")
    print("="*50)
    
    return True

if __name__ == "__main__":
    success = test_both_models()
    if not success:
        print("\n❌ Проверьте пути к файлам:")
        print("   1. onnx_models/effnet_b0.onnx")
        print("   2. onnx_models/best.onnx")
        print("\nЕсли файлы не найдены, выполните:")
        print("   copy yolov5\\runs\\train\\exp2\\weights\\best.onnx onnx_models\\")