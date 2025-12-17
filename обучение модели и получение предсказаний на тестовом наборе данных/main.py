import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import pytorch_lightning as pl
import pandas as pd
from PIL import Image
import os
from sklearn.model_selection import train_test_split
import numpy as np
import itertools


N_CL = 2

IMAGE_SIZE = 232
CROP_SIZE = 224

UNFREEZE_LAYERS = 3
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-2


class CreateDataset(Dataset):
    def __init__(self, gt_dict, img_dir, transform=None):
        self.gt_dict = gt_dict
        self.img_dir = img_dir
        self.transform = transform
        self.filenames = list(gt_dict.keys())
        self.labels = list(gt_dict.values())

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        label = self.labels[idx]

        img_path = os.path.join(self.img_dir, filename)
        image = Image.open(img_path)

        if image.mode != 'RGB':
            image = image.convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


class LayerWiseLearningRateOptimizer:
    def __init__(self, model, base_lr=1e-3):
        self.model = model
        self.base_lr = base_lr
        self.param_groups = []

    def add_param_group(self, parameters, lr_ratio=1.0, name=""):
        lr = self.base_lr * lr_ratio
        self.param_groups.append({
            'params': parameters,
            'lr': lr,
            'name': name
        })

    def get_optimizer(self, optimizer_class=optim.AdamW, weight_decay=1e-2):
        return optimizer_class(self.param_groups, weight_decay=weight_decay)


class CreateModel(pl.LightningModule):
    def __init__(self,
                 num_classes,
                 learning_rate=1e-3,
                 unfreeze_layers=4,
                 layer_lr_ratios=None):
        super().__init__()
        self.save_hyperparameters()

        self.unfreeze_layers = unfreeze_layers

        weights = torchvision.models.Swin_T_Weights.IMAGENET1K_V1
        self.backbone = torchvision.models.swin_t(weights=weights)

        in_features = self.backbone.head.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, in_features // 2, bias=True),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features // 2, in_features // 4, bias=True),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features // 4, in_features // 8, bias=True),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features // 8, num_classes, bias=True)
        )

        self._freeze_layers()

        self._unfreeze_layers()

        self.learning_rate = learning_rate

        self.layer_lr_ratios = {
            'features_mid': 0.5,
            'features_late': 1.0,
            'head': 2.0,
        }

        if layer_lr_ratios is not None:
            self.layer_lr_ratios = layer_lr_ratios

    def _freeze_layers(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def needed_params_head(self):
        return self.backbone.head.parameters()

    def needed_params_body(self):
        return self.backbone.features.children()

    def _unfreeze_layers(self):
        for param in self.needed_params_head():
            param.requires_grad = True

        layers_to_unfreeze = list(self.needed_params_body())[-self.unfreeze_layers:]

        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)

    def _get_parameter_groups(self):
        lr_manager = LayerWiseLearningRateOptimizer(self.backbone, self.learning_rate)

        features_params_mid = []
        features_params_late = []
        head_params = []

        feature_layers = list(self.needed_params_body())
        total_features = len(feature_layers)
        num_layers = self.unfreeze_layers

        for i, layer in enumerate(feature_layers):
            if hasattr(layer, 'parameters') and any(p.requires_grad for p in layer.parameters()):
                layer_params = [p for p in layer.parameters() if p.requires_grad]

                if total_features - num_layers <= i and i < total_features - (num_layers + 1) // 2:
                    features_params_mid.extend(layer_params)
                elif total_features - (num_layers + 1) // 2 <= i and i < total_features:
                    features_params_late.extend(layer_params)

        head_params = [p for p in self.needed_params_head() if p.requires_grad]

        if features_params_mid:
            lr_manager.add_param_group(
                features_params_mid,
                self.layer_lr_ratios['features_mid'],
                'features_mid'
            )

        if features_params_late:
            lr_manager.add_param_group(
                features_params_late,
                self.layer_lr_ratios['features_late'],
                'features_late'
            )

        if head_params:
            lr_manager.add_param_group(
                head_params,
                self.layer_lr_ratios['head'],
                'head'
            )

        return lr_manager


def train_classifier(train_gt, train_img_dir, test_gt, test_img_dir, model_save_path=''):
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    num_epochs = 20
    batch_size = 256
    num_workers = os.cpu_count() if os.cpu_count() is not None else 2

    print(f"Using device: {device}")
    print(f"Epochs: {num_epochs}, Batch size: {batch_size}, Num workers: {num_workers}")

    train_augmentations = [
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=30, expand=False),
        transforms.RandomAffine(degrees=30, translate=(0.1, 0.1)),

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),

        transforms.RandomCrop((CROP_SIZE, CROP_SIZE)),
    ]
    test_augmentations = [
        transforms.Resize((CROP_SIZE, CROP_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]

    train_transform = transforms.Compose(train_augmentations)
    val_transform = transforms.Compose(test_augmentations)

    train_files = list(train_gt.keys())
    train_labels = list(train_gt.values())

    val_files = list(test_gt.keys())
    val_labels = list(test_gt.values())

    train_gt_split = {f: l for f, l in zip(train_files, train_labels)}
    val_gt_split = {f: l for f, l in zip(val_files, val_labels)}

    train_dataset = CreateDataset(train_gt_split, train_img_dir, train_transform)
    val_dataset = CreateDataset(val_gt_split, test_img_dir, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )

    model = CreateModel(
        num_classes=N_CL,
        learning_rate=LEARNING_RATE,
        unfreeze_layers=UNFREEZE_LAYERS,
        layer_lr_ratios={
            'features_mid': 0.5,
            'features_late': 1.0,
            'head': 2.0,
        }
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = model._get_parameter_groups().get_optimizer(
        optimizer_class=torch.optim.AdamW,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        running_train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False)

        for images, label in train_pbar:
            images = images.to(device)
            label = label.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, label)

            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()

        avg_train_loss = running_train_loss / len(train_loader)

        model.eval()
        running_val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}", leave=False)

        with torch.no_grad():
            for images, label in val_pbar:
                images = images.to(device)
                label = label.to(device)

                outputs = model(images)
                loss = criterion(outputs, label)

                running_val_loss += loss.item()

        avg_val_loss = running_val_loss / len(val_loader)

        print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)

    torch.save(model.state_dict(), model_save_path)

    return model


def classify(model_path, test_img_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    model = CreateModel(
        num_classes=N_CL,
        learning_rate=LEARNING_RATE,
        unfreeze_layers=UNFREEZE_LAYERS
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_transform = transforms.Compose([
        transforms.Resize((CROP_SIZE, CROP_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    results = {}

    for filename in os.listdir(test_img_dir):
        img_path = os.path.join(test_img_dir, filename)

        try:
            image = Image.open(img_path)

            if image.mode != 'RGB':
                image = image.convert('RGB')

            image_tensor = test_transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(image_tensor)

            prediction = torch.argmax(output, dim=-1).item()
            results[filename] = prediction
        except Exception as e:
            print(f"Error: {e}")
            results[filename] = 0

    return results


###################################### train and save model ######################################


def read_csv(filename):
    res = {}
    with open(filename) as fhandle:
        next(fhandle)
        for line in fhandle:
            filename, class_id = line.rstrip('\n').split(',')
            res[filename] = int(class_id)
    return res


DATA_DIR = 'data'

MODEL_SAVE_PATH = 'model.pt'

TRAIN_IMAGES_DIR = os.path.join(DATA_DIR, 'train', 'images')
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'train', 'gt.csv')

TEST_IMAGES_DIR = os.path.join(DATA_DIR, 'test', 'images')
TEST_CSV_PATH = os.path.join(DATA_DIR, 'test', 'gt.csv')

model_t = train_classifier(
    train_gt=read_csv(TRAIN_CSV_PATH),
    train_img_dir=TRAIN_IMAGES_DIR,
    test_gt=read_csv(TEST_CSV_PATH),
    test_img_dir=TEST_IMAGES_DIR,
    model_save_path=MODEL_SAVE_PATH
)


###################################### calculate metrics ######################################


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np


def calculate_metrics(true_labels, pred_labels):
    true_keys = set(true_labels.keys())
    pred_keys = set(pred_labels.keys())

    if true_keys != pred_keys:
        print(f"Внимание: ключи в словарях не совпадают!")
        print(f"Ключи только в true_labels: {true_keys - pred_keys}")
        print(f"Ключи только в pred_labels: {pred_keys - true_keys}")

        common_keys = true_keys.intersection(pred_keys)
        print(f"Используем {len(common_keys)} общих ключей из {len(true_keys)}")
    else:
        common_keys = true_keys

    y_true = []
    y_pred = []

    for key in common_keys:
        y_true.append(true_labels[key])
        y_pred.append(pred_labels[key])

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    conf_matrix = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = conf_matrix.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    balanced_accuracy = (recall + specificity) / 2

    metrics = {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1_score': f1,
    }

    return metrics


def print_metrics(metrics):
    print("=" * 50)
    print("МЕТРИКИ КЛАССИФИКАЦИИ")
    print("=" * 50)

    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")


def read_csv(filename):
    res = {}
    with open(filename) as fhandle:
        next(fhandle)
        for line in fhandle:
            filename, class_id = line.rstrip('\n').split(',')
            res[filename] = int(class_id)
    return res


DATA_DIR = 'data'

TEST_IMAGES_DIR = os.path.join(DATA_DIR, 'test', 'images')
TEST_CSV_PATH = os.path.join(DATA_DIR, 'test', 'gt.csv')

MODEL_SAVE_PATH = 'model.pt'

results = classify(MODEL_SAVE_PATH, TEST_IMAGES_DIR)

test_gt = read_csv(TEST_CSV_PATH)

metrics = calculate_metrics(test_gt, results)

print_metrics(metrics)


###################################### data markup ######################################


def save_predictions_to_txt(pred_labels, output_file):
    base_url = 'https://new-projects-team-public.s3.yandex.net/shad_homework_3/'
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        f.write('downloadUrl,is_conifer\n')
        
        for image_name, class_id in pred_labels.items():
            url = base_url + image_name
            
            is_conifer = 'TRUE' if class_id == 1 else 'FALSE'
            
            f.write(f"{url},{is_conifer}\n")
    
    return output_file


TEST_IMAGES_DIR = 'load_data/images'

MODEL_SAVE_PATH = 'model.pt'


results = classify(MODEL_SAVE_PATH, TEST_IMAGES_DIR)

save_predictions_to_txt(results, 'input.txt')
