import os
from sklearn.model_selection import train_test_split

class Loader:
    def __init__(self, images_dir, masks_dir):
        self.images_dir = images_dir
        self.masks_dir = masks_dir

    def load(self):
        images = sorted([os.path.join(self.images_dir, f) for f in os.listdir(self.images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        masks = sorted([os.path.join(self.masks_dir, f) for f in os.listdir(self.masks_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        return images, masks
    
    def get_train_test_split(self, images, masks, ratio=0.15):
        X_temp, X_test, y_temp, y_test = train_test_split(images, masks, test_size=ratio, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=ratio, random_state=42)
        return X_train, X_val, X_test, y_train, y_val, y_test