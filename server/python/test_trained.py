import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.efficientnet_b0(pretrained=False)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
checkpoint = torch.load('checkpoints/best_efficientnet_b0.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
model.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

base = 'datasets/kaggle_deepfake_real/Dataset/Test'
test_real = sorted([f for f in os.listdir(os.path.join(base, 'Real')) if f.endswith('.jpg')])[:5]
test_fake = sorted([f for f in os.listdir(os.path.join(base, 'Fake')) if f.endswith('.jpg')])[:5]

print(f'Real: {len(test_real)}, Fake: {len(test_fake)}')

results = {'real_correct': 0, 'fake_correct': 0, 'total_real': 0, 'total_fake': 0}

for f in test_real:
    img = Image.open(os.path.join(base, 'Real', f)).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = outputs.max(1)
    print(f'Real {f}: pred={predicted.item()}')
    if predicted.item() == 0:
        results['real_correct'] += 1
    results['total_real'] += 1

for f in test_fake:
    img = Image.open(os.path.join(base, 'Fake', f)).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = outputs.max(1)
    print(f'Fake {f}: pred={predicted.item()}')
    if predicted.item() == 1:
        results['fake_correct'] += 1
    results['total_fake'] += 1

acc = (results['real_correct'] + results['fake_correct']) / (results['total_real'] + results['total_fake'])
print(f'Real: {results["real_correct"]}/{results["total_real"]} = {results["real_correct"]/results["total_real"]:.1%}')
print(f'Fake: {results["fake_correct"]}/{results["total_fake"]} = {results["fake_correct"]/results["total_fake"]:.1%}')
print(f'Overall: {acc:.1%}')