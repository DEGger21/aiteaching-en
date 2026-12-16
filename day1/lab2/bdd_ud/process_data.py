import os
import shutil
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
from PIL import Image
import json

# ================= 全局配置 =================
# 获取当前脚本所在的绝对路径 (即 bdd_ud 文件夹的绝对路径)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

POSTFIX = 'jpg'          # 图片后缀名
IMG_PATH = os.path.join(BASE_DIR, 'img')         # 原始图片绝对路径
XML_PATH = os.path.join(BASE_DIR, 'xml')         # 原始XML绝对路径

# 生成文件夹的绝对路径
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
XML_LABEL_DIR = os.path.join(BASE_DIR, 'xml_label')
LABELS_DIR = os.path.join(BASE_DIR, 'labels')
ANNOTATIONS_DIR = os.path.join(BASE_DIR, 'annotations')

# 请根据实际数据集修改这里的类别列表
NAME_LIST = ['missing_hole', 'open_circuit', 'short', 'spur', 'spurious_copper']
# ============================================

def step1_split_data():
    """1. 划分训练集、验证集、测试集，并复制文件"""
    print("开始划分数据集...")
    
    # 创建目录
    for sub_dir in [IMAGES_DIR, XML_LABEL_DIR]:
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(sub_dir, split), exist_ok=True)
    
    # 获取所有XML文件并划分
    xml_files = [f for f in os.listdir(XML_PATH) if f.endswith('.xml')]
    train, test = train_test_split(xml_files, test_size=0.2, shuffle=True, random_state=0)
    val, test = train_test_split(test, test_size=0.5, shuffle=True, random_state=0)
    
    splits = {'train': train, 'val': val, 'test': test}
    
    for split_name, files in splits.items():
        for xml_file in files:
            img_file = xml_file.replace('.xml', f'.{POSTFIX}')
            
            # 复制图片
            src_img = os.path.join(IMG_PATH, img_file)
            dst_img = os.path.join(IMAGES_DIR, split_name, img_file)
            if os.path.exists(src_img):
                shutil.copy(src_img, dst_img)
            else:
                print(f"警告: 找不到对应的图片 {src_img}")
                
            # 复制XML
            src_xml = os.path.join(XML_PATH, xml_file)
            dst_xml = os.path.join(XML_LABEL_DIR, split_name, xml_file)
            shutil.copy(src_xml, dst_xml)
    print("数据集划分完成！")

def step2_voc2yolo():
    """2. 将XML转换为YOLO格式的TXT并进行归一化"""
    print("开始转换XML到YOLO格式...")
    class_dict = {name: i for i, name in enumerate(NAME_LIST)}
    
    for split in ['train', 'val', 'test']:
        xml_dir = os.path.join(XML_LABEL_DIR, split)
        labels_dir = os.path.join(LABELS_DIR, split)
        os.makedirs(labels_dir, exist_ok=True)
        
        for xml_file in os.listdir(xml_dir):
            if not xml_file.endswith('.xml'):
                continue
                
            xml_path = os.path.join(xml_dir, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            size = root.find('size')
            if size is None:
                continue
            W = float(size.find('width').text)
            H = float(size.find('height').text)
            
            # 使用原XML文件名作为txt文件名
            fil_name = os.path.splitext(xml_file)[0]
            out_path = os.path.join(labels_dir, fil_name + '.txt')
            
            with open(out_path, 'w') as out:
                for obj in root.iter('object'):
                    class_name = obj.find('name').text
                    if class_name not in NAME_LIST:
                        continue
                    
                    class_id = class_dict[class_name]
                    bndbox = obj.find('bndbox')
                    x_min = float(bndbox.find('xmin').text)
                    x_max = float(bndbox.find('xmax').text)
                    y_min = float(bndbox.find('ymin').text)
                    y_max = float(bndbox.find('ymax').text)
                    
                    xcenter = x_min + (x_max - x_min) / 2
                    ycenter = y_min + (y_max - y_min) / 2
                    w = x_max - x_min
                    h = y_max - y_min
                    
                    # 归一化
                    xcenter = round(xcenter / W, 6)
                    ycenter = round(ycenter / H, 6)
                    w = round(w / W, 6)
                    h = round(h / H, 6)
                    
                    out.write(f"{class_id} {xcenter} {ycenter} {w} {h}\n")
    print("XML转YOLO完成！")

def step3_rename_files():
    """3. 将图片和标签重命名为纯数字（MindYOLO要求）"""
    print("开始重命名图片和标签...")
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(IMAGES_DIR, split)
        lbl_dir = os.path.join(LABELS_DIR, split)
        
        # 获取并排序图片文件，保证图片与标签同步重命名
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(f'.{POSTFIX}')])
        
        for i, img_file in enumerate(img_files, start=1):
            base_name = os.path.splitext(img_file)[0]
            new_base_name = f"{i:06d}"
            
            # 原绝对路径
            old_img_path = os.path.join(img_dir, img_file)
            old_lbl_path = os.path.join(lbl_dir, base_name + '.txt')
            
            # 新绝对路径
            new_img_path = os.path.join(img_dir, f"{new_base_name}.{POSTFIX}")
            new_lbl_path = os.path.join(lbl_dir, f"{new_base_name}.txt")
            
            # 重命名图片
            os.rename(old_img_path, new_img_path)
            # 重命名对应的标签
            if os.path.exists(old_lbl_path):
                os.rename(old_lbl_path, new_lbl_path)
    print("重命名完成！")

def step4_gen_txt():
    """4. 生成包含图片绝对路径的 train.txt / val.txt / test.txt"""
    print("开始生成路径 txt 文件...")
    for split in ['train', 'val', 'test']:
        # txt文件绝对路径
        txt_file = os.path.join(BASE_DIR, f'{split}.txt')
        img_dir = os.path.join(IMAGES_DIR, split)
        
        with open(txt_file, 'w') as f:
            for img_name in sorted(os.listdir(img_dir)):
                if img_name.endswith(f'.{POSTFIX}'):
                    # 写入绝对路径
                    abs_img_path = os.path.join(img_dir, img_name)
                    f.write(f"{abs_img_path}\n")
    print("路径 txt 文件生成完成！")

def step5_gen_coco_json():
    """5. 根据YOLO标签生成COCO格式的 annotations json 文件"""
    print("开始生成 COCO 格式 JSON...")
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
    
    categories = [{"id": i, "name": name} for i, name in enumerate(NAME_LIST)]
    
    def convert_yolo_to_coco(x_center, y_center, width, height, img_width, img_height):
        x_min = (x_center - width / 2) * img_width
        y_min = (y_center - height / 2) * img_height
        w = width * img_width
        h = height * img_height
        return [x_min, y_min, w, h]

    for split in ['train', 'val', 'test']:
        coco_format = {
            "images": [],
            "annotations": [],
            "categories": categories
        }
        annotation_id = 1
        
        images_path = os.path.join(IMAGES_DIR, split)
        labels_path = os.path.join(LABELS_DIR, split)
        
        imgs_list = sorted([f for f in os.listdir(images_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        for img_name in imgs_list:
            img_path = os.path.join(images_path, img_name)
            label_path = os.path.join(labels_path, img_name.replace(f'.{POSTFIX}', '.txt'))
            
            img = Image.open(img_path)
            img_width, img_height = img.size
            
            image_info = {
                "file_name": img_name,
                "id": len(coco_format["images"]) + 1,
                "width": img_width,
                "height": img_height
            }
            coco_format["images"].append(image_info)
            
            if os.path.exists(label_path):
                with open(label_path, "r") as file:
                    for line in file:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            category_id, x_center, y_center, w, h = map(float, parts)
                            bbox = convert_yolo_to_coco(x_center, y_center, w, h, img_width, img_height)
                            
                            annotation = {
                                "id": annotation_id,
                                "image_id": image_info["id"],
                                "category_id": int(category_id),
                                "bbox": bbox,
                                "area": bbox[2] * bbox[3],
                                "iscrowd": 0
                            }
                            coco_format["annotations"].append(annotation)
                            annotation_id += 1
                            
        # 保存为 COCO 标准命名文件 (绝对路径)
        json_filename = f"instances_{split}2017.json"
        json_path = os.path.join(ANNOTATIONS_DIR, json_filename)
        with open(json_path, "w") as json_file:
            json.dump(coco_format, json_file, indent=4)
            
    print("COCO JSON 文件生成完成！")

if __name__ == '__main__':
    print("=== 开始执行数据集预处理流程 ===")
    print(f"当前工作根目录为: {BASE_DIR}")
    
    if not os.path.exists(IMG_PATH) or not os.path.exists(XML_PATH):
        print(f"错误: 未找到 {IMG_PATH} 或 {XML_PATH} 文件夹，请确保脚本与img/xml文件夹在同一目录下！")
    else:
        step1_split_data()
        step2_voc2yolo()
        step3_rename_files()
        step4_gen_txt()
        step5_gen_coco_json()
        print("=== 所有流程执行完毕！请查看当前目录生成的文件 ===")