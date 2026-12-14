"""[成员③] 测试用图与隔离的模型库。"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine_yunet
from preprocess import read_image_unicode


@pytest.fixture
def face_img():
    path = os.environ.get("M3_FACE_IMG")
    if not path:
        pytest.skip("未设置单人正脸图 M3_FACE_IMG")
    img = read_image_unicode(Path(path))
    assert img is not None, "测试人脸图读取失败"
    return img


@pytest.fixture
def models(monkeypatch, tmp_path):
    if not all(p.is_file() for p in (engine_yunet.YUNET_MODEL_PATH, engine_yunet.SFACE_MODEL_PATH)):
        pytest.skip("缺少人脸模型")
    path = tmp_path / "test.npz"
    monkeypatch.setattr(engine_yunet, "SFACE_DB_PATH", path)
    return path


@pytest.fixture
def engine(models):
    recognizer = engine_yunet.YuNetSFaceRecognizer()
    assert recognizer.available
    return recognizer
