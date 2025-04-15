import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
from collections import Counter
import numpy as np

import utils.transport
import utils.session
# 设置基础路径
BASE_DIR = Path("/home/mmr/MamyrProject/RailwayTrain")
DATA_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATA_DIR / "images"
LABELS_DIR = DATA_DIR / "labels"
MIN_INSTANCES = 5000  # 类别实例数阈值


def create_directory_structure():
    """创建必要的目录结构"""
    for dir_path in [DATA_DIR, IMAGES_DIR, LABELS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'val']:
        (IMAGES_DIR / split).mkdir(exist_ok=True)
        (LABELS_DIR / split).mkdir(exist_ok=True)


def parse_xml(xml_file):
    """解析XML文件并返回标注信息"""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find('size')
        if size is None or size.find('width') is None or size.find('height') is None:
            raise ValueError("Missing or incomplete 'size' element")
        width = int(size.find('width').text)
        height = int(size.find('height').text)

        objects = []
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            bndbox = obj.find('bndbox')
            if bndbox is None:
                raise ValueError("Missing 'bndbox' element")
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            objects.append({
                'class': class_name,
                'box': [x_center, y_center, box_width, box_height]
            })

        filename = root.find('filename').text
        if filename is None:
            raise ValueError("Missing 'filename' element")
        return objects, filename
    except (ET.ParseError, ValueError) as e:
        print(f"Error parsing {xml_file}: {str(e)}")
        return None, None


def process_files():
    """高效遍历文件并过滤类别"""
    class_distribution = Counter()
    temp_pairs = {}

    # 第一次遍历：统计类别分布
    for root, _, files in os.walk(BASE_DIR):
        if str(DATA_DIR) in root:
            continue
        for file in files:
            file_path = Path(root) / file
            if file.endswith('.xml'):
                jpg_file = file_path.with_suffix('.jpg')
                if jpg_file.exists():
                    objects, filename = parse_xml(file_path)
                    if objects is not None and filename is not None:
                        temp_pairs[str(file_path)] = str(jpg_file)
                        for obj in objects:
                            class_distribution[obj['class']] += 1

    # 确定有效类别
    valid_classes = {cls for cls, count in class_distribution.items() if count >= MIN_INSTANCES}
    print(f"Filtered classes with >= {MIN_INSTANCES} instances: {len(valid_classes)}")

    # 第二次过滤：只保留包含有效类别的文件对
    file_pairs = {}
    filtered_distribution = Counter()
    for xml_path, jpg_path in temp_pairs.items():
        objects, filename = parse_xml(xml_path)
        filtered_objects = [obj for obj in objects if obj['class'] in valid_classes]
        if filtered_objects:  # 只保留至少有一个有效对象的文件对
            file_pairs[xml_path] = jpg_path
            for obj in filtered_objects:
                filtered_distribution[obj['class']] += 1

    return file_pairs, sorted(list(valid_classes)), filtered_distribution


def convert_to_yolo(file_pairs, class_names):
    """转换为YOLO格式并分割数据集"""
    class_map = {name: idx for idx, name in enumerate(class_names)}

    for xml_path, jpg_path in file_pairs.items():
        objects, filename = parse_xml(xml_path)
        label_path = LABELS_DIR / filename.replace('.jpg', '.txt')
        with open(label_path, 'w') as f:
            for obj in objects:
                if obj['class'] in class_map:
                    class_id = class_map[obj['class']]
                    box = ' '.join(f'{x:.6f}' for x in obj['box'])
                    f.write(f'{class_id} {box}\n')
        shutil.copy(jpg_path, IMAGES_DIR / filename)

    image_files = [f for f in IMAGES_DIR.iterdir() if f.suffix == '.jpg']
    train_files, val_files = train_test_split(image_files, test_size=0.2, random_state=42)

    for split, files in [('train', train_files), ('val', val_files)]:
        for file in files:
            shutil.move(file, IMAGES_DIR / split / file.name)
            label_file = LABELS_DIR / file.name.replace('.jpg', '.txt')
            shutil.move(label_file, LABELS_DIR / split / label_file.name)

    return len(train_files), len(val_files)


def create_yaml(class_names):
    """创建YOLO配置文件"""
    yaml_content = f"""
path: {DATA_DIR}
train: images/train
val: images/val

nc: {len(class_names)}
names: {class_names}
"""
    with open(DATA_DIR / 'data.yaml', 'w') as f:
        f.write(yaml_content)


def print_dataset_distribution(class_names, class_distribution, train_count, val_count, file_pairs):
    """打印数据集分布"""
    print("\n=== Dataset Distribution ===")
    print(f"Total valid image-annotation pairs: {len(file_pairs)}")
    print(f"Training set size: {train_count}")
    print(f"Validation set size: {val_count}")
    print("\nClass distribution:")
    for cls in class_names:
        print(f"{cls}: {class_distribution[cls]} instances")
    print(f"Total objects: {sum(class_distribution.values())}")


def main():
    create_directory_structure()
    file_pairs, class_names, class_distribution = process_files()
    if not file_pairs:
        print("No valid file pairs found. Exiting.")
        return

    train_count, val_count = convert_to_yolo(file_pairs, class_names)
    print_dataset_distribution(class_names, class_distribution, train_count, val_count, file_pairs)
    create_yaml(class_names)

    # 使用YOLOv8 Large模型
    model = YOLO('yolov8l.pt')

    # 优化训练配置
    results = model.train(
        data=str(DATA_DIR / 'data.yaml'),
        epochs=100,  # 类别减少，收敛更快
        imgsz=640,
        batch=16,
        name='railway_train_optimal_fast',
        patience=20,
        device=0,
        pretrained=True,
        optimizer='AdamW',
        lr0=0.0005,
        cos_lr=True,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.3,
        cls=0.5,
        box=7.5,
        dfl=1.5,
        weight_decay=0.0005
    )

    # 完整评估
    metrics = model.val(
        data=str(DATA_DIR / 'data.yaml'),
        split='val',
        imgsz=640,
        batch=16,
        device=0
    )

    # 评估输出
    print("\n=== Detailed Evaluation Metrics ===")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50:95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p.item():.4f}")
    print(f"Recall: {metrics.box.r.item():.4f}")
    print("\nPer-class metrics:")
    for i, cls in enumerate(class_names):
        print(f"{cls}:")
        print(f"  AP@50: {metrics.box.maps50[i]:.4f}")
        print(f"  AP@50:95: {metrics.box.maps[i]:.4f}")

    # 预测并保存结果
    model.predict(
        source=str(IMAGES_DIR / 'val'),
        save=True,
        save_txt=True,
        save_conf=True,
        project='runs/predict',
        name='val_results_fast'
    )

    # 导出模型
    model.export(format='onnx', dynamic=True)
    print("\nModel exported to ONNX format in runs/train/railway_train_optimal_fast")


if __name__ == "__main__":
    main()