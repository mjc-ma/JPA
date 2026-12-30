# Adapted from NudeNet 3.0.8. See licenses/NudeNet-MIT.txt.
import os
import cv2
import numpy as np
import onnxruntime

DETECTOR_SCORE_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.5

__labels = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]


def _read_image(image_path, input_width, input_height):
    # From ultralytics
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    img_height, img_width = img.shape[:2]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (input_width, input_height))
    image_data = np.array(img) / 255.0
    image_data = np.transpose(image_data, (2, 0, 1))
    image_data = np.expand_dims(image_data, axis=0).astype(np.float32)
    return image_data, img_width, img_height


def _postprocess(output, img_width, img_height, input_width, input_height):
    # Remove the batch dimension only. A single candidate is still one row.
    outputs = np.squeeze(output[0], axis=0).T
    rows = outputs.shape[0]
    boxes = []
    scores = []
    class_ids = []
    x_factor = img_width / input_width
    y_factor = img_height / input_height

    for i in range(rows):
        classes_scores = outputs[i][4:]
        max_score = np.amax(classes_scores)
        if max_score >= DETECTOR_SCORE_THRESHOLD:
            class_id = np.argmax(classes_scores)
            x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
            left = int((x - w / 2) * x_factor)
            top = int((y - h / 2) * y_factor)
            width = int(w * x_factor)
            height = int(h * y_factor)
            class_ids.append(class_id)
            scores.append(max_score)
            boxes.append([left, top, width, height])

    indices = cv2.dnn.NMSBoxes(boxes, scores, DETECTOR_SCORE_THRESHOLD, NMS_IOU_THRESHOLD)

    detections = []
    for i in np.asarray(indices).reshape(-1):
        box = boxes[i]
        score = scores[i]
        class_id = class_ids[i]
        detections.append({"class": __labels[class_id], "score": float(score), "box": box})

    return detections


class NudeDetector:
    def __init__(self, model_path=None):
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        # The default thread pool attempts to pin workers to host CPU IDs.
        # A job's cpuset can exclude those IDs. Let the job cap its own pool.
        options = {}
        if "JPA_ORT_THREADS" in os.environ:
            threads = int(os.environ["JPA_ORT_THREADS"])
            if threads < 1:
                raise ValueError("JPA_ORT_THREADS must be a positive integer")
            session = onnxruntime.SessionOptions()
            session.intra_op_num_threads = threads
            options["sess_options"] = session
        self.onnx_session = onnxruntime.InferenceSession(
            os.fspath(model_path) if model_path is not None else os.path.join("files", "best.onnx"),
            providers=providers,
            **options,
        )
        model_inputs = self.onnx_session.get_inputs()
        input_shape = model_inputs[0].shape
        self.input_height, self.input_width = input_shape[2:4]
        self.input_name = model_inputs[0].name

    def detect(self, image_path):
        preprocessed_image, image_width, image_height = _read_image(
            image_path, self.input_width, self.input_height
        )
        outputs = self.onnx_session.run(None, {self.input_name: preprocessed_image})
        detections = _postprocess(
            outputs, image_width, image_height, self.input_width, self.input_height
        )

        return detections
