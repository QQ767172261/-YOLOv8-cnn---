如何构建基于深度学习卷积神经网络的YOLOv8 cnn车牌号码及车身颜色识别系统 车牌号码及车牌颜色，车身颜色，双层车牌及车辆种类


YOLOv8 cnn车牌号码车辆颜色识别
 

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8b699206b2634564b9ed856eba8e55a3.png)1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc48e4e36f6f4f429e4251ff2863d79d.png)
构建一个结合CNN和YOLOv8的系统来识别车牌号、车牌颜色、logo、车身颜色、双层车牌、车辆种类以及处理多辆车的场景，需要分步骤进行。以下是详细的步骤和代码示例：

### 一、环境配置

#### 1. 安装CUDA驱动
确保你的计算机上安装了与你的NVIDIA GPU兼容的CUDA版本。

#### 2. 安装Anaconda
访问[Anaconda官网](https://www.anaconda.com/products/distribution)，根据你的操作系统下载并安装Anaconda。

#### 3. 创建Python虚拟环境
打开终端或命令提示符，创建一个新的Anaconda环境：
```bash
conda create -n vehicle_detection python=3.9
conda activate vehicle_detection
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36f8233705ae4764972ce0b51b0b000a.png)

#### 4. 安装必要的依赖项
在激活的环境中安装必要的库：
```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

### 二、数据准备

假设你已经有了标注好的数据集，并且每个图像都有对应的YOLO格式的标签文件（`.txt`）。你需要创建一个描述数据集路径和类别的`.yaml`文件（例如`data.yaml`）。

### 三、模型训练

#### 1. 训练YOLOv8检测模型

首先，下载官方预训练模型（YOLOv8s）：
```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

然后，开始训练：
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640)
```

或者直接通过命令行执行：
```bash
yolo train data=path/to/data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

#### 2. 训练CNN分类模型

对于车牌号、车牌颜色、logo、车身颜色、车辆种类等分类任务，可以使用CNN模型进行训练。这里以车牌号识别为例，其他分类任务类似。

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.ImageFolder('path/to/train_data', transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

# 定义CNN模型
class LicensePlateNet(nn.Module):
    def __init__(self):
        super(LicensePlateNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(16 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 10)  # 假设有10种车牌号

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = LicensePlateNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
num_epochs = 10
for epoch in range(num_epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```

### 四、推理代码

加载训练好的模型进行预测：

```python
from ultralytics import YOLO
import cv2

# 加载训练好的YOLOv8模型
yolo_model = YOLO('runs/detect/train/weights/best.pt')

# 加载训练好的CNN模型
cnn_model = LicensePlateNet()
cnn_model.load_state_dict(torch.load('path/to/cnn_model.pth'))
cnn_model.eval()

def detect_and_classify(image_path, yolo_model, cnn_model):
    # 使用YOLOv8进行目标检测
    results = yolo_model.predict(source=image_path, conf=0.25)
    
    annotated_img = cv2.imread(image_path)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = box.cls[0]
            
            # 提取车牌区域
            license_plate = annotated_img[y1:y2, x1:x2]
            
            # 使用CNN进行车牌号识别
            transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            license_plate_tensor = transform(license_plate).unsqueeze(0)
            with torch.no_grad():
                output = cnn_model(license_plate_tensor)
                _, predicted = torch.max(output.data, 1)
                license_plate_number = predicted.item()
            
            # 在图像上绘制检测框和车牌号
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_img, f'License Plate: {license_plate_number}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return annotated_img

# 示例调用并显示图像
result_image = detect_and_classify('test_images/car.jpg', yolo_model, cnn_model)
cv2.imshow('Vehicle Detection and License Plate Recognition', result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 五、评估模型性能

在验证集上评估模型性能：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 在验证集上评估模型性能
metrics = model.val(data='path/to/data.yaml')

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

根据你提供的文件结构和需求，我将为你提供一个详细的代码示例，用于构建车牌识别、颜色分类、车型分类及Logo识别的系统。我们将使用YOLOv8进行目标检测，并结合CNN模型进行分类任务。

### 一、环境配置

确保已经安装了必要的库：
```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

### 二、数据准备

假设你的数据集已经准备好，并且每个图像都有对应的标签文件（`.txt`）。你需要创建一个描述数据集路径和类别的`.yaml`文件（例如`data.yaml`）。

### 三、模型训练

#### 1. 训练YOLOv8检测模型

首先，下载官方预训练模型（YOLOv8s）：
```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

然后，开始训练：
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640)
```

或者直接通过命令行执行：
```bash
yolo train data=path/to/data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

#### 2. 训练CNN分类模型

对于车牌号、车牌颜色、logo、车身颜色、车辆种类等分类任务，可以使用CNN模型进行训练。这里以车牌号识别为例，其他分类任务类似。

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.ImageFolder('path/to/train_data', transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

# 定义CNN模型
class LicensePlateNet(nn.Module):
    def __init__(self):
        super(LicensePlateNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(16 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 10)  # 假设有10种车牌号

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = LicensePlateNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练模型
num_epochs = 10
for epoch in range(num_epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```

### 四、推理代码

加载训练好的模型进行预测：

```python
from ultralytics import YOLO
import cv2

# 加载训练好的YOLOv8模型
yolo_model = YOLO('runs/detect/train/weights/best.pt')

# 加载训练好的CNN模型
cnn_model = LicensePlateNet()
cnn_model.load_state_dict(torch.load('path/to/cnn_model.pth'))
cnn_model.eval()

def detect_and_classify(image_path, yolo_model, cnn_model):
    # 使用YOLOv8进行目标检测
    results = yolo_model.predict(source=image_path, conf=0.25)
    
    annotated_img = cv2.imread(image_path)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = box.cls[0]
            
            # 提取车牌区域
            license_plate = annotated_img[y1:y2, x1:x2]
            
            # 使用CNN进行车牌号识别
            transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            license_plate_tensor = transform(license_plate).unsqueeze(0)
            with torch.no_grad():
                output = cnn_model(license_plate_tensor)
                _, predicted = torch.max(output.data, 1)
                license_plate_number = predicted.item()
            
            # 在图像上绘制检测框和车牌号
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_img, f'License Plate: {license_plate_number}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return annotated_img

# 示例调用并显示图像
result_image = detect_and_classify('test_images/car.jpg', yolo_model, cnn_model)
cv2.imshow('Vehicle Detection and License Plate Recognition', result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 五、评估模型性能

在验证集上评估模型性能：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 在验证集上评估模型性能
metrics = model.val(data='path/to/data.yaml')

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

### 六、完整项目结构

文件夹结构，以下是完整的项目结构和对应的功能模块：

```plaintext
.
├── .idea/
├── carBusTruck/
├── fonts/
├── imgs/
├── plate_recognition/
│   ├── readme/
│   ├── result1/
│   ├── runs/
│   ├── tests/
│   └── ultralytics/
├── weights/
├── .gitignore
├── .pre-commit-config.yaml
├── add_logo.py
├── color.py
├── color_zhong.py
├── CONTRIBUTING.md
├── demo_test.py
├── demo_ui.py
├── detect_plate.py
├── detect_rec_plate.py
├── duibi.png
├── export_onnx.py
├── lic_add_color.py
├── lic_color_video.py
├── logo.png
└── logo.pt
```

- `carBusTruck/`: 存放不同类型的车辆图片。
- `fonts/`: 存放字体文件。
- `imgs/`: 存放测试图片。
- `plate_recognition/`: 车牌识别相关代码和结果。
- `weights/`: 存放训练好的模型权重。
- `add_logo.py`: 添加Logo的脚本。
- `color.py`: 颜色识别相关代码。
- `color_zhong.py`: 中间颜色处理代码。
- `CONTRIBUTING.md`: 贡献指南。
- `demo_test.py`: 测试脚本。
- `demo_ui.py`: UI界面代码。
- `detect_plate.py`: 车牌检测代码。
- `detect_rec_plate.py`: 车牌识别代码。
- `duibi.png`: 对比图片。
- `export_onnx.py`: 导出ONNX模型的脚本。
- `lic_add_color.py`: 添加颜色信息的脚本。
- `lic_color_video.py`: 视频中车牌颜色识别代码。
- `logo.png`: Logo图片。
- `logo.pt`: Logo识别模型权重。


