
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, mixed_precision
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Mixed Precision 활성화 (속도 1.5배 향상)
mixed_precision.set_global_policy('mixed_float16')

# GPU 설정
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU 감지: {len(gpus)}개")
    except RuntimeError as e:
        print(e)

# ==================== 최적화된 하이퍼파라미터 ====================
IMAGE_SIZE = 256          # 256×256 (빠른 학습)
BATCH_SIZE = 32           # 큰 배치 (안정적 학습)
LEARNING_RATE = 0.001     # 표준 학습률
DROPOUT_RATE = 0.3        # 과적합 방지
NUM_EPOCHS_STAGE1 = 10    # Feature extraction
NUM_EPOCHS_STAGE2 = 10    # Fine-tuning
NUM_CLASSES = 10

# 질환 클래스
CLASS_NAMES = [
    '건선', '아토피', '여드름', '주사', '지루',
    '정상', '표피낭종', '비립종', '사마귀', '피지샘증식증'
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# 데이터셋 경로
BASE_PATH = r"./dataset"

DATASET_FOLDERS = {
    "train": {
      "건선": "train/건선",
      "아토피": "train/아토피",
      "여드름": "train/여드름",
      "정상": "train/정상",
      "주사": "train/주사",
      "지루": "train/지루",
      "표피낭종": "train/표피낭종",
      "비립종": "train/비립종",
      "사마귀": "train/사마귀",
      "피지샘증식증": "train/피지샘증식증"
    },
    "validation": {
      "건선": "validation/건선",
      "아토피": "validation/아토피",
      "여드름": "validation/여드름",
      "정상": "validation/정상",
      "주사": "validation/주사",
      "지루": "validation/지루",
      "표피낭종": "validation/표피낭종",
      "비립종": "validation/비립종",
      "사마귀": "validation/사마귀",
      "피지샘증식증": "validation/피지샘증식증"
    }
}


def load_images_from_folder(folder_path, disease_name):
    """이미지 로딩 (512→256 자동 리사이즈)"""
    images, labels = [], []
    
    if not os.path.exists(folder_path) or not os.path.isdir(folder_path):
        print(f"  경로 오류: {folder_path}")
        return images, labels
    
    print(f"  ✓ {os.path.basename(folder_path)}")
    
    image_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.png'):
                image_files.append(os.path.join(root, file))
    
    if len(image_files) == 0:
        return images, labels
    
    print(f"    PNG: {len(image_files)}개")
    
    success = 0
    for img_path in tqdm(image_files, desc=f"    {disease_name}", ncols=70, leave=False):
        try:
            img = Image.open(img_path).convert('RGB')
            # 512×512 → 256×256 자동 리사이즈
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            img_array = np.array(img)
            images.append(img_array)
            labels.append(disease_name)
            success += 1
        except:
            continue
    
    print(f"  {success}개 로드 (512→256 리사이즈)")
    return images, labels


def load_all_data():
    """데이터 로드"""
    print("\n" + "=" * 70)
    print("📥 데이터 로딩 (512×512 → 256×256 자동 변환)")
    print("=" * 70)
    
    train_images, train_labels = [], []
    val_images, val_labels = [], []
    
    print("\n[Training]")
    for disease, path in DATASET_FOLDERS['train'].items():
        print(f"\n{disease}:")
        imgs, lbls = load_images_from_folder(path, disease)
        train_images.extend(imgs)
        train_labels.extend(lbls)
    
    print("\n" + "=" * 70)
    print("[Validation]")
    for disease, path in DATASET_FOLDERS['validation'].items():
        print(f"\n{disease}:")
        imgs, lbls = load_images_from_folder(path, disease)
        val_images.extend(imgs)
        val_labels.extend(lbls)
    
    print("\n" + "=" * 70)
    print(f" Train: {len(train_images):,} | Val: {len(val_images):,}")
    print(f" 이미지 크기: 256×256 (원본 512×512에서 자동 축소)")
    print("=" * 70)
    
    return train_images, train_labels, val_images, val_labels


def preprocess_data(images, labels):
    """전처리 (정규화)"""
    # 0-255 → 0-1 정규화
    X = np.array(images, dtype=np.float32) / 255.0
    
    # 레이블 인코딩
    y = np.array([CLASS_TO_IDX[label] for label in labels])
    y = keras.utils.to_categorical(y, NUM_CLASSES)
    
    return X, y


def create_augmentation():
    """데이터 증강"""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),    #수평
        layers.RandomRotation(0.15),        #회전
        layers.RandomZoom(0.1),             #확대
        layers.RandomContrast(0.2),         #대비
    ])


def create_densenet_model():
    print("\n" + "=" * 70)
    print(" DenseNet-121 모델 구축")
    print("=" * 70)
    print(f"이미지 크기: {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"배치 크기: {BATCH_SIZE}")
    print(f"모델: DenseNet-121 (가볍고 빠름)")
    
    # 데이터 증강
    data_aug = create_augmentation()
    
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x = data_aug(inputs)
    
    # DenseNet-121 백본 (ImageNet 사전학습)
    base = DenseNet121(
        include_top=False,
        weights='imagenet',
        input_tensor=x,
        pooling='avg'
    )
    base.trainable = False  # 초기에는 동결
    
    x = base.output
    
    # 분류 헤드
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Dropout(DROPOUT_RATE)(x)
    x = layers.Dense(256, activation='relu')(x)
    
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)
    
    model = keras.Model(inputs, outputs)
    
    print(f" 총 파라미터: {model.count_params():,}")
    print(f" DenseNet 파라미터: {sum([tf.size(v).numpy() for v in base.trainable_variables]):,}")
    print(f" 학습 파라미터: {sum([tf.size(v).numpy() for v in model.trainable_variables]):,}")
    
    return model, base


def train_model(model, base, X_train, y_train, X_val, y_val):
    """2단계 학습"""
    print("\n" + "=" * 70)
    print("🎓 모델 학습 시작")
    print("=" * 70)
    
    os.makedirs('models', exist_ok=True)
    
    # 클래스 가중치 계산
    y_labels = np.argmax(y_train, axis=1)
    weights = compute_class_weight('balanced', 
                                   classes=np.unique(y_labels), 
                                   y=y_labels)
    class_weights = dict(enumerate(weights))
    
    print("\n클래스 가중치:")
    for idx, (name, weight) in enumerate(zip(CLASS_NAMES, weights)):
        print(f"  {name:12s}: {weight:.3f}")
    
    # ===== Stage 1: Feature Extraction =====
    print("\n" + "-" * 70)
    print("[Stage 1] Feature Extraction (DenseNet 동결)")
    print(f"예상 시간: 약 1.5-2시간")
    print("-" * 70)
    
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=3, name='top3')]
    )
    
    callbacks_s1 = [
        ModelCheckpoint(
            'models/best_stage1.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    h1 = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=NUM_EPOCHS_STAGE1,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=callbacks_s1,
        verbose=1
    )
    
    # ===== Stage 2: Fine-tuning =====
    print("\n" + "-" * 70)
    print("[Stage 2] Fine-tuning (DenseNet 상위 레이어 학습)")
    
    # DenseNet의 마지막 30% 레이어만 학습
    base.trainable = True
    
    total_layers = len(base.layers)
    freeze_until = int(total_layers * 0.7)
    
    for layer in base.layers[:freeze_until]:
        layer.trainable = False
    
    trainable_layers = sum([1 for layer in base.layers if layer.trainable])
    print(f"학습 가능 레이어: {trainable_layers}/{total_layers}")
    
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=3, name='top3')]
    )
    
    callbacks_s2 = [
        ModelCheckpoint(
            'models/best_final.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    h2 = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=NUM_EPOCHS_STAGE2,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=callbacks_s2,
        verbose=1
    )
    
    return model, h1, h2


def evaluate_model(model, X_val, y_val):
    """모델 평가"""
    print("\n" + "=" * 70)
    print(" 최종 평가")
    print("=" * 70)
    
    pred = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(pred, axis=1)
    y_true = np.argmax(y_val, axis=1)
    
    # Top-1 정확도
    acc = np.mean(y_pred == y_true)
    
    # Top-3 정확도
    top3 = np.argsort(pred, axis=1)[:, -3:]
    top3_acc = np.mean([y_true[i] in top3[i] for i in range(len(y_true))])
    
    print(f"\n Top-1 정확도: {acc:.4f} ({acc*100:.2f}%)")
    print(f" Top-3 정확도: {top3_acc:.4f} ({top3_acc*100:.2f}%)")
    
    print("\n클래스별 정확도:")
    print("-" * 70)
    for idx, name in enumerate(CLASS_NAMES):
        mask = y_true == idx
        if np.sum(mask) > 0:
            c_acc = np.mean(y_pred[mask] == y_true[mask])
            print(f"  {name:12s}: {c_acc:.4f} ({c_acc*100:5.2f}%) - {np.sum(mask):4d}개")
    
    return acc, top3_acc


def save_training_history(h1, h2):
    """학습 그래프 저장"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Stage 1
    axes[0,0].plot(h1.history['accuracy'], label='Train')
    axes[0,0].plot(h1.history['val_accuracy'], label='Val')
    axes[0,0].set_title('Stage 1: Accuracy', fontsize=12, fontweight='bold')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].plot(h1.history['loss'], label='Train')
    axes[0,1].plot(h1.history['val_loss'], label='Val')
    axes[0,1].set_title('Stage 1: Loss', fontsize=12, fontweight='bold')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Stage 2
    axes[1,0].plot(h2.history['accuracy'], label='Train')
    axes[1,0].plot(h2.history['val_accuracy'], label='Val')
    axes[1,0].set_title('Stage 2: Accuracy', fontsize=12, fontweight='bold')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    axes[1,1].plot(h2.history['loss'], label='Train')
    axes[1,1].plot(h2.history['val_loss'], label='Val')
    axes[1,1].set_title('Stage 2: Loss', fontsize=12, fontweight='bold')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('models/training_history.png', dpi=300, bbox_inches='tight')
    print("\n 그래프: models/training_history.png")


def main():
    print("\n" + "=" * 70)
    print(" 피부질환 AI - 최적화 버전 ")
    print("=" * 70)
    print(f"\n 설정:")
    print(f"  • 모델: DenseNet-121")
    print(f"  • 이미지: 512×512 → 256×256 자동 변환")
    print(f"  • 배치: {BATCH_SIZE}")
    print(f"  • Epochs: Stage1({NUM_EPOCHS_STAGE1}) + Stage2({NUM_EPOCHS_STAGE2})")
    
    # 1. 데이터 로드 (자동 리사이즈)
    train_imgs, train_lbls, val_imgs, val_lbls = load_all_data()
    
    if len(train_imgs) == 0:
        print("\n데이터 로드 실패!")
        return
    
    # 2. 전처리 (정규화)
    print("\n 전처리 (정규화: 0-255 → 0-1)...")
    X_train, y_train = preprocess_data(train_imgs, train_lbls)
    X_val, y_val = preprocess_data(val_imgs, val_lbls)
    print(f" Train: {X_train.shape} | Val: {X_val.shape}")
    
    # 3. 모델 생성
    model, base = create_densenet_model()
    
    # 4. 학습
    import time
    start_time = time.time()
    
    model, h1, h2 = train_model(model, base, X_train, y_train, X_val, y_val)
    
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    
    # 5. 평가
    acc, top3 = evaluate_model(model, X_val, y_val)
    
    # 6. 저장
    print("\n 모델 저장 중...")
    model.save('models/skin_disease_densenet.keras')
    with open('models/classes.json', 'w', encoding='utf-8') as f:
        json.dump(CLASS_NAMES, f, ensure_ascii=False, indent=2)
    save_training_history(h1, h2)
    
    # 최종 결과
    print("\n" + "=" * 70)
    print(" 학습 완료!")
    print("=" * 70)
    print(f"  총 학습 시간: {hours}시간 {minutes}분")
    print(f" Top-1 정확도: {acc:.4f} ({acc*100:.2f}%)")
    print(f" Top-3 정확도: {top3:.4f} ({top3*100:.2f}%)")
    print(f"\n 저장된 파일:")
    print(f"  • models/skin_disease_densenet.keras")
    print(f"  • models/classes.json")
    print(f"  • models/training_history.png")
    print("=" * 70)


if __name__ == "__main__":
    main()