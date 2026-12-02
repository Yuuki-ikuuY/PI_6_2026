"""Lógica do aplicativo de visualização (sem Streamlit, para poder ser testada).

- carrega o exame (.mhd/.raw ou NIfTI) e as marcações de referência do LUNA16, se houver;
- roda o YOLO em todos os cortes (imagens 2,5D) e agrupa as detecções em candidatos 3D;
- desenha o corte com as caixas, recorta a "lupa" de um candidato e monta a vista coronal.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from froc import box_to_detection, cluster_detections  # noqa: E402
from luna16_to_yolo import (SPLIT_BY_SUBSET, Volume, boxes_per_slice, find_series,  # noqa: E402
                            load_volume, make_25d, read_annotations, window_hu)

WINDOWS = {"Pulmão (−1000 a 400 HU)": (-1000.0, 400.0), "Mediastino (−160 a 240 HU)": (-160.0, 240.0),
           "Osso (−500 a 1300 HU)": (-500.0, 1300.0)}
PRED_COLOR = (255, 176, 0)      # âmbar (RGB): detecção do modelo
SEL_COLOR = (255, 64, 64)       # vermelho: candidato selecionado
GT_COLOR = (64, 220, 120)       # verde: marcação dos radiologistas


# ------------------------------------------------------------------------------- arquivos
def find_models(runs_dir: Path) -> dict[str, Path]:
    """{rótulo: caminho do best.pt} de todas as execuções em runs_dir (e de PROJECT_DIR/weights)."""
    found: dict[str, Path] = {}
    for best in sorted(Path(runs_dir).glob("*/weights/best.pt")):
        name = best.parent.parent.name                     # ex.: yolo11n_seed42
        label = name.replace("yolo11", "YOLO11").replace("_seed", " · semente ")
        found[label] = best
    for pt in sorted((PROJECT_DIR / "weights").glob("*.pt")):
        found.setdefault(pt.stem, pt)
    return found


def model_info(best_pt: Path) -> dict:
    """Métricas já calculadas da execução dona do best.pt (summary.json e FROC), se existirem."""
    import json
    run = Path(best_pt).parent.parent
    info: dict = {}
    s = run / "summary.json"
    if s.is_file():
        summ = json.loads(s.read_text(encoding="utf-8"))
        part = summ.get("test") or summ.get("val") or {}
        info["split"] = "teste" if "test" in summ else "validação"
        for k in ("mAP50", "recall", "precision"):
            if k in part:
                info[k] = part[k]
    f = run / "candidates_test_froc.json"
    if f.is_file():
        info["cpm"] = json.loads(f.read_text(encoding="utf-8")).get("cpm")
    return info


def list_luna_exams(luna_dir: Path) -> list[dict]:
    """Exames do LUNA16 com subconjunto, conjunto (treino/val/teste) e nº de nódulos de referência."""
    luna_dir = Path(luna_dir)
    ann = read_annotations(luna_dir / "annotations.csv") if (luna_dir / "annotations.csv").is_file() else {}
    return [{"uid": uid, "path": p, "subset": sub, "split": SPLIT_BY_SUBSET[sub], "n_nodules": len(ann.get(uid, []))}
            for uid, p, sub in find_series(luna_dir)]


def load_exam(path: str | Path) -> Volume:
    return load_volume(path)


# ------------------------------------------------------------------------------- referência
@dataclass
class RefNodule:
    ix: float
    iy: float
    iz: float
    diameter_mm: float
    x: float
    y: float
    z: float
    found: bool = False


def reference(volume: Volume, luna_dir: Path | None, uid: str) -> tuple[list[RefNodule], dict[int, list]]:
    """Nódulos de referência do exame (se estiver no annotations.csv) e as caixas por corte."""
    if not luna_dir or not (Path(luna_dir) / "annotations.csv").is_file():
        return [], {}
    nods = read_annotations(Path(luna_dir) / "annotations.csv").get(uid, [])
    refs = []
    for n in nods:
        ix, iy, iz = volume.world_to_index(n.x, n.y, n.z)
        refs.append(RefNodule(ix, iy, iz, n.diameter_mm, n.x, n.y, n.z))
    return refs, boxes_per_slice(volume, nods)


# ------------------------------------------------------------------------------- análise
@dataclass
class Candidate:
    rank: int
    prob: float
    x: float
    y: float
    z: float
    ix: float
    iy: float
    iz: float
    diameter_mm: float
    n_slices: int
    slice_min: int
    slice_max: int
    ref_idx: int = -1                     # índice do nódulo de referência atingido (-1 = nenhum)


@dataclass
class Analysis:
    boxes: dict[int, np.ndarray] = field(default_factory=dict)   # corte -> array (n, 5): x1 y1 x2 y2 conf
    candidates: list[Candidate] = field(default_factory=list)
    profile: np.ndarray | None = None                             # confiança máxima por corte
    seconds: float = 0.0
    n_slices: int = 0


def analyze(model, volume: Volume, conf: float = 0.01, iou: float = 0.6, imgsz: int = 512, batch: int = 16,
            device=None, progress=None) -> Analysis:
    """Roda o modelo em todos os cortes e agrupa as detecções em candidatos 3D."""
    nz = volume.shape_zyx[0]
    res = Analysis(n_slices=nz, profile=np.zeros(nz, dtype=np.float32))
    dets = []
    t0 = time.perf_counter()
    for start in range(0, nz, batch):
        ks = list(range(start, min(start + batch, nz)))
        out = model.predict(source=[make_25d(volume.array, k) for k in ks], imgsz=imgsz, conf=conf, iou=iou,
                            device=device, batch=len(ks), verbose=False)
        for k, r in zip(ks, out):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            res.boxes[k] = np.concatenate([xyxy, cf[:, None]], axis=1)
            res.profile[k] = float(cf.max())
            dets.extend(box_to_detection(volume, k, b, c) for b, c in zip(xyxy, cf))
        if progress:
            progress(min(start + batch, nz) / nz)
    res.seconds = time.perf_counter() - t0
    res.candidates = build_candidates(volume, dets)
    return res


def build_candidates(volume: Volume, dets) -> list[Candidate]:
    groups = cluster_detections(dets)
    out = []
    for i, g in enumerate(groups):
        ix, iy, iz = volume.world_to_index(g.x, g.y, g.z)
        # cortes cobertos: detecções próximas do centro do candidato
        near = [d.slice_idx for d in dets
                if np.linalg.norm([d.x - g.x, d.y - g.y, d.z - g.z]) <= max(3.0, 0.5 * max(g.diameter_mm, d.diameter_mm))]
        out.append(Candidate(i + 1, g.prob, g.x, g.y, g.z, ix, iy, iz, g.diameter_mm, g.n_slices,
                             min(near, default=round(iz)), max(near, default=round(iz))))
    return out


def match_reference(cands: list[Candidate], refs: list[RefNodule], min_prob: float) -> None:
    """Marca quais candidatos (acima do limiar) atingem um nódulo de referência (distância <= raio)."""
    for r in refs:
        r.found = False
    for c in cands:
        c.ref_idx = -1
        if c.prob < min_prob:
            continue
        for j, r in enumerate(refs):
            if np.linalg.norm([c.x - r.x, c.y - r.y, c.z - r.z]) <= r.diameter_mm / 2.0:
                c.ref_idx = j
                r.found = True
                break


# ------------------------------------------------------------------------------- desenho
def render_slice(volume: Volume, k: int, window=(-1000.0, 400.0), boxes: np.ndarray | None = None,
                 min_conf: float = 0.25, gt_boxes=None, selected: Candidate | None = None,
                 scale: int = 2) -> np.ndarray:
    """Corte k em RGB (ampliado `scale` vezes) com caixas do modelo, da referência e do selecionado."""
    img = window_hu(volume.array[k], *window)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    s = scale
    for (x1, y1, x2, y2) in gt_boxes or []:
        _dashed_rect(img, (int(x1 * s) - 3, int(y1 * s) - 3), (int(x2 * s) + 3, int(y2 * s) + 3), GT_COLOR)
    if boxes is not None:
        for x1, y1, x2, y2, c in boxes:
            if c < min_conf:
                continue
            is_sel = selected is not None and x1 <= selected.ix + 0.5 <= x2 and y1 <= selected.iy + 0.5 <= y2 \
                and selected.slice_min - 1 <= k <= selected.slice_max + 1
            color = SEL_COLOR if is_sel else PRED_COLOR
            p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
            cv2.rectangle(img, p1, p2, color, 2, cv2.LINE_AA)
            label = f"{c * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p2[1] + th + 4
            cv2.rectangle(img, (p1[0], ty - th - 3), (p1[0] + tw + 4, ty + 3), color, -1)
            cv2.putText(img, label, (p1[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def _dashed_rect(img, p1, p2, color, dash=6):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, 2)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, 2)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, 2)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, 2)


def zoom(volume: Volume, cand: Candidate, window=(-1000.0, 400.0), size_mm: float = 40.0, out_px: int = 240):
    """'Lupa': recorte de size_mm × size_mm ao redor do candidato, no corte central, ampliado."""
    k = int(round(min(max(cand.iz, 0), volume.shape_zyx[0] - 1)))
    sx, sy, _ = volume.spacing
    hx, hy = size_mm / 2 / sx, size_mm / 2 / sy
    h, w = volume.shape_zyx[1:]
    x1, x2 = int(max(0, cand.ix - hx)), int(min(w, cand.ix + hx))
    y1, y2 = int(max(0, cand.iy - hy)), int(min(h, cand.iy + hy))
    crop = window_hu(volume.array[k, y1:y2, x1:x2], *window)
    crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB), (out_px, out_px), interpolation=cv2.INTER_CUBIC)
    # círculo com o diâmetro estimado
    fx, fy = out_px / max(x2 - x1, 1), out_px / max(y2 - y1, 1)
    c = (int((cand.ix + 0.5 - x1) * fx), int((cand.iy + 0.5 - y1) * fy))
    r = int(cand.diameter_mm / 2 / sx * fx) + 6
    cv2.circle(crop, c, r, SEL_COLOR, 2, cv2.LINE_AA)
    return crop


def coronal(volume: Volume, row: int, window=(-1000.0, 400.0), cands: list[Candidate] = (), refs=(),
            current_k: int | None = None, out_w: int = 512) -> np.ndarray:
    """Vista coronal (linha y fixa) com espessura real dos cortes, candidatos e nódulos de referência."""
    nz, h, w = volume.shape_zyx
    sx, _, sz = volume.spacing
    img = window_hu(volume.array[:, row, :], *window)[::-1]          # cabeça para cima
    out_h = max(1, int(round(nz * sz / sx * out_w / w)))
    img = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    fx, fz = out_w / w, out_h / nz
    to_px = lambda ix, iz: (int((ix + 0.5) * fx), int((nz - 1 - iz + 0.5) * fz))
    if current_k is not None:
        y = to_px(0, current_k)[1]
        cv2.line(img, (0, y), (out_w, y), (90, 160, 255), 1)
    for r in refs:
        cv2.circle(img, to_px(r.ix, r.iz), max(4, int(r.diameter_mm / 2 / sx * fx) + 3), GT_COLOR, 1, cv2.LINE_AA)
    for c in cands:
        cv2.circle(img, to_px(c.ix, c.iz), max(3, int(c.diameter_mm / 2 / sx * fx)), PRED_COLOR, 2, cv2.LINE_AA)
    return img
