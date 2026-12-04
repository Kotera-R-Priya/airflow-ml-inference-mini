from pathlib import Path

import numpy as np

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input
)

from tensorflow.keras.preprocessing import image


model = MobileNetV2(
    weights="imagenet"
)


CAT_CLASSES = {
    "tabby",
    "tiger_cat",
    "persian_cat",
    "siamese_cat",
    "egyptian_cat"
}


def classify_cat(image_path):

    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    predictions = model.predict(
        img_array,
        verbose=0
    )

    decoded = decode_predictions(
        predictions,
        top=5
    )[0]

    print(decoded)

    best_score = 0

    best_class = "not_cat"

    for _, class_name, score in decoded:

        class_name=class_name.lower()
        if class_name in CAT_CLASSES:

            best_score = float(score)

            best_class = class_name

            break

    return {
        "class_name": best_class,
        "class_score": best_score,
        "prediction":
            1 if best_score > 0.02 else 0
    }
if __name__ == "__main__":

    BASE_DIR = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    image_path = (
        BASE_DIR
        / "data"
        / "raw"
        / "3.jpg"
    )

    result = classify_cat(
        image_path
    )

    print(result)