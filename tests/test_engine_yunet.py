"""[成员③] 检测坐标、模板持久化和空库识别。"""
import cv2
import numpy as np

from engine_yunet import YuNetSFaceRecognizer
from recognizers import FaceResult


def test_black(engine):
    assert engine.detect_raw(np.zeros((480, 640, 3), np.uint8)).shape == (0, 15)


def test_scaled_detection(models, face_img):
    img = cv2.resize(face_img, (640, 480))
    centers = []
    widths = []
    for width in (0, 320):
        faces = YuNetSFaceRecognizer(detect_width=width).detect_raw(img)
        assert faces.shape == (1, 15)
        face = faces[0]
        assert 0 < face[14] <= 1
        centers.append(face[:2] + face[2:4] / 2)
        widths.append(face[2])
    assert np.linalg.norm(centers[0] - centers[1]) < 0.1 * min(widths)


def test_train_empty(engine):
    assert engine.train_from_samples([(1, np.zeros((480, 640, 3), np.uint8))]) == 0
    assert not engine.ready


def test_persistence(engine, models, face_img):
    samples = [(1, img) for img in (face_img, cv2.flip(face_img, 1), cv2.convertScaleAbs(face_img, alpha=0.8))]
    assert engine.train_from_samples(samples) == 1
    assert models.is_file()
    loaded = YuNetSFaceRecognizer()
    loaded.load_db()
    assert loaded.ready
    np.testing.assert_array_equal(loaded.embeddings[1], engine.embeddings[1])


def test_empty_database(engine, face_img):
    results = engine.recognize(face_img, {}, False, FaceResult)
    assert results and all(r.name == "未建库" for r in results)
