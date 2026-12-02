"""Testes da lógica do aplicativo (app/core.py) com exame sintético e modelo simulado."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import core  # noqa: E402
import luna16_to_yolo as L  # noqa: E402
from test_luna16_to_yolo import CENTER_IDX, DIAMETER, SHAPE, center_world, make_ct, write_annotations  # noqa: E402


class _Boxes:
    def __init__(self, xyxy, conf):
        import torch
        self.xyxy, self.conf = torch.tensor(xyxy, dtype=torch.float32), torch.tensor(conf, dtype=torch.float32)

    def __len__(self):
        return len(self.conf)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    """'Detecta' a caixa verdadeira do nódulo sintético (confiança 0,9) e um falso positivo (0,3) no corte 5."""
    def __init__(self, volume):
        self.true = L.boxes_per_slice(volume, [L.Nodule(*center_world(), DIAMETER)])
        self.k = 0

    def predict(self, source, **kw):
        out = []
        for _ in source:
            k = self.k
            self.k += 1
            xyxy, conf = [list(b) for b in self.true.get(k, [])], [0.9] * len(self.true.get(k, []))
            if k == 5:
                xyxy.append([5.0, 5.0, 12.0, 12.0]); conf.append(0.3)
            out.append(_Result(_Boxes(xyxy, conf) if xyxy else None))
        return out


@pytest.fixture
def setup(tmp_path):
    luna = tmp_path / "luna"
    (luna / "subset8").mkdir(parents=True)
    make_ct(luna / "subset8" / "exame.mhd")
    write_annotations(luna / "annotations.csv", [("exame", *center_world(), DIAMETER)])
    vol = core.load_exam(luna / "subset8" / "exame.mhd")
    return luna, vol


def test_analise_gera_um_candidato_no_nodulo_e_um_falso_positivo(setup):
    luna, vol = setup
    ana = core.analyze(FakeModel(vol), vol, batch=7)
    assert ana.n_slices == SHAPE[0] and ana.profile.max() == pytest.approx(0.9)
    top = ana.candidates[0]
    assert top.prob == pytest.approx(0.9) and len(ana.candidates) == 2
    assert (top.ix, top.iy, top.iz) == pytest.approx(CENTER_IDX, abs=0.6)
    assert top.slice_min < CENTER_IDX[2] < top.slice_max


def test_referencia_e_casamento_com_limiar(setup):
    luna, vol = setup
    ana = core.analyze(FakeModel(vol), vol)
    refs, gt = core.reference(vol, luna, "exame")
    assert len(refs) == 1 and int(CENTER_IDX[2]) in gt
    core.match_reference(ana.candidates, refs, min_prob=0.25)
    assert refs[0].found and ana.candidates[0].ref_idx == 0 and ana.candidates[1].ref_idx == -1
    core.match_reference(ana.candidates, refs, min_prob=0.95)       # limiar acima de tudo: nada encontrado
    assert not refs[0].found


def test_desenhos_tem_tamanho_e_cores_esperados(setup):
    luna, vol = setup
    ana = core.analyze(FakeModel(vol), vol)
    k = int(CENTER_IDX[2])
    img = core.render_slice(vol, k, boxes=ana.boxes[k], gt_boxes=L.boxes_per_slice(vol, [L.Nodule(*center_world(), DIAMETER)])[k],
                            selected=ana.candidates[0])
    assert img.shape == (SHAPE[1] * 2, SHAPE[2] * 2, 3)
    assert (img == np.array(core.SEL_COLOR, dtype=np.uint8)).all(axis=2).any()   # caixa do selecionado
    assert (img == np.array(core.GT_COLOR, dtype=np.uint8)).all(axis=2).any()    # referência tracejada
    assert core.zoom(vol, ana.candidates[0]).shape == (240, 240, 3)
    cor = core.coronal(vol, int(CENTER_IDX[1]), cands=ana.candidates, refs=core.reference(vol, luna, "exame")[0])
    assert cor.shape[1] == 512 and cor.shape[0] > 0


def test_lista_exames_e_modelos(setup, tmp_path):
    luna, _ = setup
    ex = core.list_luna_exams(luna)
    assert ex == [{"uid": "exame", "path": luna / "subset8" / "exame.mhd", "subset": 8, "split": "test", "n_nodules": 1}]
    (tmp_path / "runs" / "yolo11s_seed7" / "weights").mkdir(parents=True)
    (tmp_path / "runs" / "yolo11s_seed7" / "weights" / "best.pt").write_bytes(b"x")
    assert "YOLO11s · semente 7" in core.find_models(tmp_path / "runs")
