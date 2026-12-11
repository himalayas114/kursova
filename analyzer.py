import io
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import timm

from config import MODEL_PATH, CLASS_NAMES_UA


class EducationalMaterialAnalyzer:
    def __init__(self):
        self.device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        self.model = None
        self.classes = []
        self.img_size = 224
        self._load_model()

    def _load_model(self):
        if not MODEL_PATH.exists():
            print(f"[УВАГА] Файл моделі {MODEL_PATH} не знайдено. Спочатку запустіть train.py")
            return

        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        self.classes = checkpoint["classes"]
        self.img_size = checkpoint["img_size"]
        backbone = checkpoint["backbone"]

        self.model = timm.create_model(backbone, pretrained=False, num_classes=len(self.classes))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def analyze_quality(self, pil_img: Image.Image) -> dict:
        rgb = np.array(pil_img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Оцінка різкості (дисперсія Лапласіана)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        h, w = gray.shape

        warnings = []
        if blur_score < 65.0:
            warnings.append("Зображення розмите — текст може погано читатися.")
        if brightness < 55.0:
            warnings.append("Фото занадто темне — бажано краще освітлення.")
        elif brightness > 225.0:
            warnings.append("Фото пересвічене — можливі відблиски.")

        return {
            "resolution": f"{w}x{h}",
            "orientation": "альбомна" if w >= h else "книжкова",
            "sharpness_score": round(blur_score, 1),
            "brightness_score": round(brightness, 1),
            "is_readable": len(warnings) == 0,
            "warnings": warnings,
        }

    def analyze(self, image_bytes: bytes) -> dict:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        quality = self.analyze_quality(pil_img)

        if self.model is None:
            return {
                "status": "model_not_trained",
                "message": "Модель ще не навчена. Додайте фото у dataset/ та запустіть python train.py",
                "quality": quality,
            }

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        predictions = []
        for cls_name, prob in zip(self.classes, probs):
            predictions.append({
                "class_id": cls_name,
                "label": CLASS_NAMES_UA.get(cls_name, cls_name),
                "confidence": round(prob * 100, 2),
            })

        predictions.sort(key=lambda x: x["confidence"], reverse=True)
        top = predictions[0]

        return {
            "status": "ok",
            "predicted_class": top["class_id"],
            "predicted_label": top["label"],
            "confidence": top["confidence"],
            "all_probabilities": predictions,
            "quality": quality,
        }