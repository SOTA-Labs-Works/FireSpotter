import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
import os

def export():
    device = torch.device('cpu')
    
    model = efficientnet_b0(pretrained=False)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(1280, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 3),
        nn.Sigmoid()
    )
    
    if os.path.exists('efficientnet_b0_best.pt'):
        model.load_state_dict(torch.load('efficientnet_b0_best.pt', map_location='cpu'))
        print("Загружена лучшая модель")
    else:
        print("efficientnet_b0_best.pt не найден!")
        return
    
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_path = r'..\onnx_models\effnet_b0.onnx'
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['probs'],
        dynamic_axes={'input': {0: 'batch'}, 'probs': {0: 'batch'}}
    )
    
    print(f"Экспорт в {onnx_path} завершен!")
    print(f"Размер: {os.path.getsize(onnx_path) / (1024*1024):.2f} MB")

if __name__ == '__main__':
    export()
