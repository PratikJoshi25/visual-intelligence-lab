def classify_image(image):
    """Optional image classification using a pretrained ViT model."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("Install optional dependencies with pip install -r requirements-vision.txt") from exc

    classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
    results = classifier(image)
    return [{"label": item["label"], "score": round(float(item["score"]), 4)} for item in results[:5]]
