import onnxruntime as ort
import cv2
import numpy as np
import argparse
import time
import os

CLASSES = ['smoke', 'fire']  
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

EFF_THRES = 0.3     
CONF_THRES = 0.25   
IOU_THRES = 0.45    
TEMP_FRAMES = 3     
TEMP_CONF = 0.6     

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EFFNET_PATH = os.path.join(BASE_DIR, 'onnx_models', 'effnet_b0.onnx')
YOLO_PATH = os.path.join(BASE_DIR, 'onnx_models', 'best.onnx')

def load_models():
    """Загрузка ONNX моделей с проверкой"""
    print("=" * 50)
    print(" Загрузка гибридной системы детекции")
    print("=" * 50)
    
    print(" Проверка файлов моделей...")
    for path, name in [(EFFNET_PATH, "EfficientNet"), (YOLO_PATH, "YOLOv5")]:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024*1024)
            print(f"    {name}: {path} ({size_mb:.1f} MB)")
        else:
            print(f"    {name}: файл не найден!")
            return None, None
    
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.enable_cpu_mem_arena = True
    
    try:
        print("\n Загрузка моделей в ONNX Runtime...")
        
        ort_sess_eff = ort.InferenceSession(
            EFFNET_PATH, 
            providers=['CPUExecutionProvider'],
            sess_options=session_options
        )
        print(f"    EfficientNet загружен")
        print(f"      Вход: {ort_sess_eff.get_inputs()[0].shape}")
        print(f"      Выход: {ort_sess_eff.get_outputs()[0].shape}")
        
        ort_sess_yolo = ort.InferenceSession(
            YOLO_PATH,
            providers=['CPUExecutionProvider'],
            sess_options=session_options
        )
        print(f"    YOLOv5 загружена")
        print(f"      Вход: {ort_sess_yolo.get_inputs()[0].shape}")
        print(f"      Выход: {ort_sess_yolo.get_outputs()[0].shape}")
        
        print("\n Все модели успешно загружены!")
        return ort_sess_eff, ort_sess_yolo
        
    except Exception as e:
        print(f"\n Ошибка загрузки моделей: {e}")
        return None, None

def preprocess_eff(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224)).astype(np.float32)
    
    img = img / 255.0
    
    img = (img - MEAN) / STD
    
    img = img.transpose(2, 0, 1)  
    img = np.expand_dims(img, axis=0)  
    
    return img.astype(np.float32)

def preprocess_yolo(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (640, 640)).astype(np.float32)
    
    img = img / 255.0
    
    img = img.transpose(2, 0, 1) 
    img = np.expand_dims(img, axis=0) 
    
    return img.astype(np.float32)

def postprocess_yolo(outputs, img_shape):

    pred = outputs[0][0]  
    
    boxes = pred[:, :4]  
    
    conf = pred[:, 4] * np.max(pred[:, 5:], axis=1)
    
    cls_ids = np.argmax(pred[:, 5:], axis=1)
    
    mask = conf > CONF_THRES
    if not np.any(mask):
        return [], [], []
    
    boxes = boxes[mask]
    conf = conf[mask]
    cls_ids = cls_ids[mask]
    
    h, w = img_shape[:2]
    
    boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * w  
    boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * h  
    boxes[:, 2] = boxes[:, 0] + boxes[:, 2] * w       
    boxes[:, 3] = boxes[:, 1] + boxes[:, 3] * h        
    
    boxes[:, 0] = np.clip(boxes[:, 0], 0, w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, h)
    
    if len(boxes) > 0:
        boxes_list = boxes.tolist()
        conf_list = conf.tolist()
        
        indices = cv2.dnn.NMSBoxes(boxes_list, conf_list, CONF_THRES, IOU_THRES)
        
        if len(indices) > 0:
            indices = indices.flatten()
            return boxes[indices], conf[indices], cls_ids[indices]
    
    return [], [], []

def draw_detections(frame, boxes, confs, classes, alert=False):
    h, w = frame.shape[:2]
    
    if len(boxes) > 0:
        for i, (box, conf, cls_id) in enumerate(zip(boxes, confs, classes)):
            x1, y1, x2, y2 = box.astype(int)
            
            if cls_id == 0:  
                color = (0, 255, 0)  
                label = f"Smoke: {conf:.2f}"
            else:  
                color = (0, 0, 255)  
                label = f"Fire: {conf:.2f}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    if alert:
        cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 255), -1)
        
        if int(time.time() * 2) % 2 == 0:  
            cv2.putText(frame, " ПОЖАРНАЯ ТРЕВОГА! ", (w//2 - 250, 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        
        print(f"\a", end='', flush=True)  
    return frame

def main():
    parser = argparse.ArgumentParser(description='Гибридная система детекции огня и дыма')
    parser.add_argument('--video', default='test.mp4', 
                       help='Путь к видеофайлу или номер камеры (0, 1, ...)')
    parser.add_argument('--save', action='store_true', 
                       help='Сохранить выходное видео')
    parser.add_argument('--fps', type=int, default=15, 
                       help='Частота кадров для сохранения видео')
    parser.add_argument('--show_fps', action='store_true', 
                       help='Показывать FPS на кадре')
    parser.add_argument('--no_filter', action='store_true', 
                       help='Отключить EfficientNet фильтр (всегда запускать YOLO)')
    parser.add_argument('--threshold', type=float, default=0.3,
                       help='Порог для EfficientNet фильтра (по умолчанию: 0.3)')
    args = parser.parse_args()
    
    ort_sess_eff, ort_sess_yolo = load_models()
    if ort_sess_eff is None or ort_sess_yolo is None:
        print("\n Не удалось загрузить модели. Проверьте пути:")
        print(f"   EfficientNet: {EFFNET_PATH}")
        print(f"   YOLOv5: {YOLO_PATH}")
        return
    
    if args.threshold != 0.3:
        global EFF_THRES
        EFF_THRES = args.threshold
        print(f"\n Установлен порог EfficientNet: {EFF_THRES}")
    
    print(f"\n Открытие видео источника: {args.video}")
    
    if args.video.isdigit():
        video_source = int(args.video)
    else:
        video_source = args.video
        if not os.path.exists(video_source):
            print(f"Видеофайл не найден: {video_source}")
            print("   Создайте test.mp4 или используйте --video 0 для веб-камеры")
            return
    
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Не удалось открыть видео источник: {args.video}")
        return
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = int(cap.get(cv2.CAP_PROP_FPS))
    if video_fps <= 0:
        video_fps = args.fps
    
    print(f"   Разрешение: {frame_width}x{frame_height}")
    print(f"   FPS видео: {video_fps}")
    
    if args.save:
        output_path = 'output_detection.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, args.fps, 
                            (frame_width, frame_height))
        print(f"   Сохранение в: {output_path}")
    
    buffer = []
    
    frame_count = 0
    filtered_count = 0  
    detection_count = 0  
    alert_count = 0 
    
    start_time = time.time()
    fps_counter = 0
    
    print("\nНачало обработки видео (нажмите 'q' для выхода, 'p' для паузы)...")
    
    paused = False
    
    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\nКонец видео потока")
                break
            
            frame_count += 1
            fps_counter += 1
            
            run_yolo = True
            
            if not args.no_filter:
                eff_inp = preprocess_eff(frame)
                eff_probs = ort_sess_eff.run(None, {'input': eff_inp})[0][0]
                
                max_prob = max(eff_probs[0], eff_probs[1])  
                
                if max_prob < EFF_THRES:
                    filtered_count += 1
                    run_yolo = False
                else:
                    cv2.putText(frame, f"Filter: ON ({max_prob:.2f})", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            boxes, confs, classes = [], [], []
            alert = False
            
            if run_yolo:
                yolo_inp = preprocess_yolo(frame)
                yolo_out = ort_sess_yolo.run(None, {'images': yolo_inp})
                boxes, confs, classes = postprocess_yolo(yolo_out, frame.shape)
                
                if len(boxes) > 0:
                    detection_count += 1
                    
                    buffer.append({
                        'boxes': boxes, 
                        'confs': confs.mean(), 
                        'classes': classes,
                        'frame': frame_count
                    })
                    
                    if len(buffer) > TEMP_FRAMES:
                        buffer.pop(0)
                    
                    if len(buffer) == TEMP_FRAMES:
                        avg_conf = np.mean([item['confs'] for item in buffer])
                        if avg_conf > TEMP_CONF:
                            alert = True
                            alert_count += 1
                            print(f"ALERT Frame {frame_count}: {avg_conf:.3f} | "
                                  f"Smoke: {sum(c==0 for c in classes)}, "
                                  f"Fire: {sum(c==1 for c in classes)}")
            
            frame = draw_detections(frame, boxes, confs, classes, alert)
            
            stats_y = frame_height - 10
            stats_text = f"Frame: {frame_count} | "
            stats_text += f"Filtered: {filtered_count} | "
            stats_text += f"Detected: {detection_count} | "
            stats_text += f"Alerts: {alert_count}"
            
            cv2.putText(frame, stats_text, (10, stats_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if args.show_fps:
                elapsed_time = time.time() - start_time
                if elapsed_time > 0:
                    current_fps = fps_counter / elapsed_time
                    cv2.putText(frame, f"FPS: {current_fps:.1f}", 
                               (frame_width - 120, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Гибридная система детекции огня и дыма', frame)
        
        if args.save and not paused:
            out.write(frame)
        
        key = cv2.waitKey(1 if not paused else 0) & 0xFF
        
        if key == ord('q'):  
            break
        elif key == ord('p'):  
            paused = not paused
            print(f"⏸Пауза: {paused}")
        elif key == ord('f'): 
            args.show_fps = not args.show_fps
        elif key == ord('+'):  
            EFF_THRES = min(1.0, EFF_THRES + 0.05)
            print(f"Порог увеличен до: {EFF_THRES:.2f}")
        elif key == ord('-'):  
            EFF_THRES = max(0.0, EFF_THRES - 0.05)
            print(f"Порог уменьшен до: {EFF_THRES:.2f}")
    
    total_time = time.time() - start_time
    
    print("СТАТИСТИКА ОБРАБОТКИ")
    print(f"Всего кадров: {frame_count}")
    print(f"Отфильтровано EfficientNet: {filtered_count} ({filtered_count/max(frame_count,1)*100:.1f}%)")
    print(f"Кадров с детекциями: {detection_count} ({detection_count/max(frame_count,1)*100:.1f}%)")
    print(f"Алертов: {alert_count}")
    print(f"Общее время: {total_time:.1f} сек")
    print(f"Средний FPS: {frame_count/max(total_time, 0.001):.1f}")
    
    cap.release()
    if args.save:
        out.release()
        print(f"Видео сохранено: output_detection.mp4")
    
    cv2.destroyAllWindows()
    print("\nОбработка завершена!")

if __name__ == '__main__':
    main()