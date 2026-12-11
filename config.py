from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "edu_classifier.pth"
LABELS_PATH = MODELS_DIR / "labels.json"

# Базова модель (легка, швидка, добре працює на CPU/MPS/CUDA)
BACKBONE_NAME = "convnext_tiny"  # альтернатива: "resnet34" або "efficientnet_b0"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 3e-4

# Переклад назв класів для відповідей бота
CLASS_NAMES_UA = {
    "lecture_notes": "Рукописний конспект",
    "textbook_page": "Сторінка підручника / статті",
    "slides_board": "Слайд презентації або дошка",
    "diagrams_charts": "Схема, графік або діаграма",
    "math_formulas": "Формули та розв'язання задач",
    "other_noise": "Нерелевантне / нечітке фото",
}