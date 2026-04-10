from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch

from config import CLASSIFIER_CHECKPOINT, CONDITION_ATTRS, GENERATOR_CHECKPOINT, IMAGE_SIZE, Z_DIM
from model import AttributeClassifier, Generator


@dataclass
class GenerationResult:
    images: List[np.ndarray]
    condition_vector: List[int]
    seed: int
    device: str
    classifier_scores: Optional[List[Dict[str, float]]] = None


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_condition_vector(gender: str, eyeglasses: str, age: str, hair_color: str) -> List[int]:
    hair_map = {
        "검은색": [1, 0, 0],
        "금색": [0, 1, 0],
        "갈색": [0, 0, 1],
    }
    if hair_color not in hair_map:
        raise ValueError(f"지원하지 않는 머리색입니다: {hair_color}")

    return [
        1 if gender == "남자" else 0,
        1 if eyeglasses == "안경있음" else 0,
        1 if age == "young" else 0,
        *hair_map[hair_color],
    ]


def format_condition_vector(condition_vector: List[int]) -> Dict[str, int]:
    return dict(zip(CONDITION_ATTRS, condition_vector))


@lru_cache(maxsize=2)
def _load_generator_cached(device_str: str) -> Generator:
    device = torch.device(device_str)
    checkpoint = torch.load(GENERATOR_CHECKPOINT, map_location=device)
    model = Generator()
    model.load_state_dict(checkpoint["generator_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_generator(device: torch.device) -> Generator:
    return _load_generator_cached(str(device))


@lru_cache(maxsize=2)
def _load_classifier_cached(device_str: str) -> AttributeClassifier:
    device = torch.device(device_str)
    checkpoint = torch.load(CLASSIFIER_CHECKPOINT, map_location=device)
    model = AttributeClassifier()
    model.load_state_dict(checkpoint["classifier_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_classifier(device: torch.device) -> AttributeClassifier:
    return _load_classifier_cached(str(device))


def postprocess_images(images: torch.Tensor) -> List[np.ndarray]:
    images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)
    images = images.permute(0, 2, 3, 1).cpu().numpy()
    return [(img * 255).astype(np.uint8) for img in images]


def predict_attributes(classifier: AttributeClassifier, images: torch.Tensor) -> List[Dict[str, float]]:
    with torch.no_grad():
        probs = torch.sigmoid(classifier(images)).cpu().numpy()
    return [
        {attr: float(score) for attr, score in zip(CONDITION_ATTRS, sample)}
        for sample in probs
    ]


def generate_faces(
    gender: str,
    eyeglasses: str,
    age: str,
    hair_color: str,
    num_images: int = 1,
    seed: Optional[int] = None,
    use_classifier: bool = False,
) -> GenerationResult:
    device = get_device()
    model = load_generator(device)

    if seed is None:
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())

    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)

    condition_vector = build_condition_vector(gender, eyeglasses, age, hair_color)
    cond = torch.tensor(condition_vector, dtype=torch.float32, device=device).unsqueeze(0)
    cond = cond.repeat(num_images, 1)
    z = torch.randn(num_images, Z_DIM, generator=generator, device=device)

    with torch.no_grad():
        output = model(z, cond)

    classifier_scores = None
    if use_classifier:
        classifier = load_classifier(device)
        classifier_scores = predict_attributes(classifier, output)

    return GenerationResult(
        images=postprocess_images(output),
        condition_vector=condition_vector,
        seed=seed,
        device=str(device),
        classifier_scores=classifier_scores,
    )


def validate_condition_vector_order() -> bool:
    expected = ["Male", "Eyeglasses", "Young", "Black_Hair", "Blond_Hair", "Brown_Hair"]
    return CONDITION_ATTRS == expected


def validate_generated_image_shape(images: List[np.ndarray]) -> bool:
    return all(img.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) for img in images)
