import torch
from torchvision import models, transforms
from PIL import Image
import os

# 以相對路徑為基準
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model_efficientnet.pth')
test_image_path = os.path.join(base_dir, 'test_image.jpg')  # 測試圖片

# 載入模型
checkpoint = torch.load(model_path, map_location='cpu')
class_names = checkpoint['class_names']

model = models.efficientnet_b0(weights=None)
num_features = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(num_features, len(class_names))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 圖片前處理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

img = Image.open(test_image_path).convert('RGB')
input_tensor = transform(img).unsqueeze(0)

# 推論
with torch.no_grad():
    outputs = model(input_tensor)
    _, predicted = torch.max(outputs, 1)

print(f"🖼️ 這張圖片的分類結果是：{class_names[predicted.item()]}")
