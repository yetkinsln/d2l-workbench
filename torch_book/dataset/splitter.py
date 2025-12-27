import os
import random
import shutil

# Ana dizin
BASE_DIR = "PetImages"

# Sınıflar
CLASSES = ["Cat", "Dog"]

# Oran
TRAIN_RATIO = 0.8

# Klasörleri oluştur
for split in ["Train", "Test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(BASE_DIR, split, cls), exist_ok=True)

for cls in CLASSES:
    cls_path = os.path.join(BASE_DIR, cls)
    images = os.listdir(cls_path)

    # Karıştır
    random.shuffle(images)

    split_index = int(len(images) * TRAIN_RATIO)
    train_images = images[:split_index]
    test_images = images[split_index:]

    # Train kopyalama
    for img in train_images:
        src = os.path.join(cls_path, img)
        dst = os.path.join(BASE_DIR, "Train", cls, img)
        shutil.copy(src, dst)

    # Test kopyalama
    for img in test_images:
        src = os.path.join(cls_path, img)
        dst = os.path.join(BASE_DIR, "Test", cls, img)
        shutil.copy(src, dst)

    print(f"{cls}: {len(train_images)} Train, {len(test_images)} Test")
