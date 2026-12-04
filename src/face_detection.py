from pathlib import Path
import cv2


def detect_face(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    output_dir = BASE_DIR / "data" / "processed"
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = output_dir / "face_detected.jpg"

    cv2.imwrite(
        str(output_file),
        image
    )

    result = {
        "face_presence_score":
            1 if len(faces) > 0 else 0,
        "face_count":
            len(faces),
        "output_file":
            str(output_file)
    }

    return result


BASE_DIR = Path(__file__).resolve().parent.parent

image_path = (
    BASE_DIR
    / "data"
    / "raw"
    / "test_photo.jpg"
)

result = detect_face(image_path)

print(result)