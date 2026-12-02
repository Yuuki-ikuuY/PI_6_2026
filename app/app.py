"""NoduLens: visualizador de TC de tórax com as detecções do YOLO11 (PI 6, IMT).

Executar (na raiz do repositório):
    streamlit run app/app.py
ou, no Windows, dois cliques em iniciar_app.bat.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

PROJECT_DIR = core.PROJECT_DIR
st.set_page_config(page_title="NoduLens", page_icon="🫁", layout="wide", initial_sidebar_state="auto")

st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
  header[data-testid="stHeader"] {background: transparent;}
  .nl-head {display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:.5rem 1rem;
            margin: .4rem 0 1rem 0;}
  .nl-brand {display:flex; align-items:center; gap:.7rem;}
  .nl-logo {width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center;
            background:linear-gradient(135deg,#2F6FED,#7C5CFF); font-size:24px;}
  .nl-name {font-size:1.55rem; font-weight:700; line-height:1.1; letter-spacing:-.01em;}
  .nl-sub {font-size:.85rem; color:#9AA4B8;}
  .nl-badge {font-size:.75rem; padding:4px 10px; border-radius:999px; border:1px solid #3A4152; color:#C8CFDC;}
  .nl-tiles {display:flex; flex-wrap:wrap; gap:.6rem; margin:.2rem 0 1rem 0;}
  .nl-tile {flex:1 1 140px; background:#171C26; border:1px solid #262D3B; border-radius:14px; padding:.65rem .9rem;}
  .nl-tile .k {font-size:.75rem; color:#9AA4B8; text-transform:uppercase; letter-spacing:.04em;}
  .nl-tile .v {font-size:1.45rem; font-weight:700; line-height:1.25;}
  .nl-tile .v.v-ok {color:#5BD68A;} .nl-tile .v.v-warn {color:#FFB547;}
  .nl-card {background:#171C26; border:1px solid #262D3B; border-radius:14px; padding:.9rem 1rem; margin-bottom:.8rem;}
  .nl-tag {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600;}
  .ok {background:#173D2A; color:#8EF0B4;} .warn {background:#4A3410; color:#FFD48A;} .miss {background:#4A1C1C; color:#FFB4B4;}
  .nl-legend {display:flex; flex-wrap:wrap; gap:.4rem 1.2rem; font-size:.82rem; color:#C8CFDC; margin-top:.2rem;}
  .nl-dot {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:middle;}
  .nl-empty {text-align:center; padding:4rem 1rem; border:1px dashed #2E3646; border-radius:18px; color:#C8CFDC;}
  .nl-empty h2 {margin:.6rem 0 .3rem 0;}
  .nl-steps {display:flex; flex-wrap:wrap; justify-content:center; gap:1rem; margin-top:1.4rem;}
  .nl-step {flex:0 1 220px; background:#171C26; border-radius:14px; padding:1rem; font-size:.9rem;}
  .nl-step b {display:block; font-size:1.6rem; color:#7FA6FF;}
  div[data-testid="stButton"] button {border-radius:10px;}
  @media (max-width: 640px) { .nl-name {font-size:1.25rem;} .nl-tile .v {font-size:1.15rem;} }
</style>""", unsafe_allow_html=True)


# ====================================================================================== cache
@st.cache_resource(show_spinner=False)
def get_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource(show_spinner=False)
def get_volume(path: str, mtime: float):
    return core.load_exam(path)


@st.cache_resource(show_spinner=False)
def get_exams(luna_dir: str):
    return core.list_luna_exams(Path(luna_dir)) if Path(luna_dir).is_dir() else []


@st.cache_resource(show_spinner=False)
def device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


ss = st.session_state
ss.setdefault("analyses", {})

# ====================================================================================== configurações (barra lateral)
with st.sidebar:
    st.markdown("### ⚙️ Configurações")
    luna_dir = Path(st.text_input("Pasta do LUNA16", value=os.environ.get("LUNA16_DIR", str(PROJECT_DIR / "LUNA16")),
                                  help="Pasta com subset0…subset9 e annotations.csv"))
    runs_dir = Path(st.text_input("Pasta dos modelos", value=str(PROJECT_DIR / "runs" / "luna16"),
                                  help="Onde estão as pastas yolo11*_seed*/weights/best.pt"))
    splits = {"Teste (8–9)": "test", "Validação (7)": "val", "Treino (0–6)": "train", "Todos": None}
    which = st.selectbox("Conjunto de exames", list(splits), help="Na demonstração, use o teste: o modelo nunca viu esses exames.")
    only_nod = st.toggle("Só exames com nódulo marcado", value=True)
    st.divider()
    auto = st.toggle("Analisar ao abrir o exame", value=True)
    show_gt = st.toggle("Mostrar marcações dos radiologistas", value=True)
    win_name = st.segmented_control("Janela", ["Pulmão", "Mediastino", "Osso"], default="Pulmão") or "Pulmão"
    st.divider()
    ups = st.file_uploader("Abrir arquivo próprio (.mhd + .raw ou .nii.gz)", accept_multiple_files=True,
                           type=["mhd", "raw", "nii", "gz"])

window = {"Pulmão": (-1000.0, 400.0), "Mediastino": (-160.0, 240.0), "Osso": (-500.0, 1300.0)}[win_name]

# exames disponíveis: arquivo enviado (se houver) + LUNA16
options: list[dict] = []
if ups:
    tmp = Path(ss.setdefault("upload_dir", tempfile.mkdtemp(prefix="nodulens_")))
    for f in ups:
        (tmp / f.name).write_bytes(f.getbuffer())
    for f in ups:
        if f.name.endswith((".mhd", ".nii", ".nii.gz")):
            uid = f.name.replace(".nii.gz", "").rsplit(".", 1)[0]
            options.append({"uid": uid, "path": tmp / f.name, "label": f"📁 {f.name}", "n_nodules": None})
exams = get_exams(str(luna_dir))
pool = [e for e in exams if splits[which] in (None, e["split"])]
if only_nod:
    pool = [e for e in pool if e["n_nodules"]] or pool
for e in pool:
    nn = e["n_nodules"]
    options.append({**e, "label": f"…{e['uid'][-10:]}  ·  subset {e['subset']}  ·  "
                                  f"{nn} nódulo{'s' if nn != 1 else ''} marcado{'s' if nn != 1 else ''}"})
models = core.find_models(runs_dir)

# ====================================================================================== cabeçalho + barra de controles
st.markdown("""<div class="nl-head"><div class="nl-brand"><div class="nl-logo">🫁</div><div>
<div class="nl-name">NoduLens</div><div class="nl-sub">Detecção de nódulos pulmonares em TC com YOLO11</div></div></div>
<span class="nl-badge">Protótipo de pesquisa · não é diagnóstico</span></div>""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns([4.2, 2.2, 2.2, 1.4], vertical_alignment="bottom")
ex = c1.selectbox(f"Exame ({len(options)})", options, format_func=lambda o: o["label"], index=0 if options else None,
                  placeholder="Nenhum exame encontrado: confira a pasta nas Configurações")
model_label = c2.selectbox("Modelo", list(models), index=0 if models else None,
                           placeholder="Nenhum best.pt encontrado")
thr = c3.slider("Sensibilidade (limiar)", 0.05, 0.95, 0.25, 0.05,
                help="Mais baixo = acha mais nódulos, com mais falsos alarmes.")
run_clicked = c4.button("🔍 Analisar", type="primary", width="stretch", disabled=ex is None or model_label is None)

if model_label:
    info = core.model_info(models[model_label])
    if info:
        bits = [f"mAP@0,5 {info['mAP50']:.2f}" if "mAP50" in info else None,
                f"revocação {info['recall']:.2f}" if "recall" in info else None,
                f"CPM {info['cpm']:.3f}" if info.get("cpm") is not None else None]
        st.sidebar.caption(f"**{model_label}** ({info.get('split', '')}): " + " · ".join(b for b in bits if b))

# ====================================================================================== exame e análise
vol, ana, key = None, None, None
if ex is not None and Path(ex["path"]).exists():
    exam_path = Path(ex["path"])
    with st.spinner("Abrindo o exame…"):
        vol = get_volume(str(exam_path), exam_path.stat().st_mtime)
    if ss.get("exam_key") != str(exam_path):
        ss.exam_key, ss.k, ss.sel = str(exam_path), vol.shape_zyx[0] // 2, None
    if model_label:
        key = (str(exam_path), str(models[model_label]))
        if key not in ss.analyses and (run_clicked or auto):
            bar = st.progress(0.0, text="Analisando todos os cortes…")
            ss.analyses[key] = core.analyze(get_model(key[1]), vol, device=device(),
                                            progress=lambda p: bar.progress(p, text=f"Analisando… {p:.0%}"))
            ss.sel = None
            bar.empty()
        ana = ss.analyses.get(key)

if vol is None:
    st.markdown("""<div class="nl-empty"><div style="font-size:48px">🫁</div><h2>Abra um exame para começar</h2>
<div>O NoduLens percorre todos os cortes da tomografia e mostra onde olhar.</div>
<div class="nl-steps"><div class="nl-step"><b>1</b>Confira as pastas do LUNA16 e dos modelos em ⚙️ Configurações</div>
<div class="nl-step"><b>2</b>Escolha um exame e um modelo na barra acima</div>
<div class="nl-step"><b>3</b>Clique num achado para ir direto ao corte</div></div></div>""", unsafe_allow_html=True)
    st.stop()

nz = vol.shape_zyx[0]
sx, sy, sz = vol.spacing
refs, gt_by_slice = core.reference(vol, luna_dir, ex["uid"])
cands = [c for c in ana.candidates if c.prob >= thr] if ana else []
if ana:
    core.match_reference(ana.candidates, refs, thr)
found = sum(r.found for r in refs)
missed = [r for r in refs if not r.found] if ana else []


def go_to(k: int):
    ss.k = int(min(max(k, 0), nz - 1))


def select(rank: int):
    ss.sel = rank
    c = next(c for c in cands if c.rank == rank)
    go_to(round(c.iz))


def step(direction: int):
    if not cands:
        return
    order = sorted(cands, key=lambda c: c.iz)
    nxt = [c for c in order if (c.iz > ss.k + 0.5 if direction > 0 else c.iz < ss.k - 0.5)]
    c = (nxt[0] if direction > 0 else nxt[-1]) if nxt else (order[0] if direction > 0 else order[-1])
    select(c.rank)


def on_profile():
    pts = ss.get("profile_chart", {}).get("selection", {}).get("points", [])
    if pts:
        go_to(int(pts[0]["x"]))


# blocos de resumo (quebram linha sozinhos em telas pequenas)
tiles = [("Cortes", f"{nz}", ""), ("Achados", f"{len(cands)}" if ana else "—", "")]
if refs:
    tiles += [("Marcados pelos radiologistas", f"{len(refs)}", ""),
              ("Encontrados", f"{found}/{len(refs)}" if ana else "—", "v-ok" if ana and found == len(refs) else "v-warn" if ana else "")]
tiles.append(("Tempo de análise", f"{ana.seconds:.1f} s" if ana else "—", ""))
st.markdown('<div class="nl-tiles">' + "".join(
    f'<div class="nl-tile"><div class="k">{k}</div><div class="v {c}">{v}</div></div>' for k, v, c in tiles) + "</div>",
    unsafe_allow_html=True)

sel = next((c for c in cands if c.rank == ss.get("sel")), None)
left, right = st.columns([1.7, 1], gap="large")

with left:
    k = ss.k
    img = core.render_slice(vol, k, window, ana.boxes.get(k) if ana else None, thr,
                            gt_by_slice.get(k) if show_gt else None, sel)
    st.image(img, width="stretch")
    n1, n2, n3 = st.columns([1, 4, 1], vertical_alignment="center")
    n1.button("◀", on_click=step, args=(-1,), width="stretch", disabled=not cands, help="Achado anterior")
    n2.slider("Corte", 0, nz - 1, key="k", label_visibility="collapsed")
    n3.button("▶", on_click=step, args=(1,), width="stretch", disabled=not cands, help="Próximo achado")
    st.markdown(f"""<div class="nl-legend"><span>Corte <b>{k}</b> de 0–{nz - 1}</span>
<span><i class="nl-dot" style="background:#FFB000"></i>modelo</span><span><i class="nl-dot" style="background:#FF4040"></i>selecionado</span>
<span><i class="nl-dot" style="background:#40DC78"></i>radiologistas</span></div>""", unsafe_allow_html=True)

with right:
    if not ana:
        st.markdown('<div class="nl-card"><b>Exame aberto.</b><br>Clique em <b>🔍 Analisar</b> para o modelo percorrer '
                    'todos os cortes.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f"#### Achados ({len(cands)})")
        if not cands:
            st.markdown('<div class="nl-card">Nenhum achado acima do limiar. Arraste <b>Sensibilidade</b> para a '
                        'esquerda para ver mais.</div>', unsafe_allow_html=True)
        box = st.container(height=min(56 * len(cands) + 16, 300), border=False) if cands else None
        for c in cands:
            tag = (" ✅" if c.ref_idx >= 0 else "") if refs else ""
            box.button(f"#{c.rank}   {c.prob:.0%}   ·   cortes {c.slice_min}–{c.slice_max}   ·   "
                       f"{c.diameter_mm:.0f} mm{tag}", key=f"cand_{c.rank}", on_click=select, args=(c.rank,),
                       type="primary" if sel and sel.rank == c.rank else "secondary", width="stretch")
        if sel:
            z1, z2 = st.columns([1, 1.1], vertical_alignment="center")
            z1.image(core.zoom(vol, sel, window), width="stretch")
            status = ('<span class="nl-tag ok">confere com os radiologistas</span>' if sel.ref_idx >= 0 else
                      '<span class="nl-tag warn">não marcado pelos radiologistas</span>' if refs else "")
            z2.markdown(f"**Achado #{sel.rank}**  \nConfiança **{sel.prob:.0%}**  \nDiâmetro ≈ **{sel.diameter_mm:.1f} mm**  \n"
                        f"Cortes {sel.slice_min}–{sel.slice_max}  \n{status}", unsafe_allow_html=True)
        if missed:
            st.markdown(f'<span class="nl-tag miss">{len(missed)} nódulo{"s" if len(missed) > 1 else ""} marcado'
                        f'{"s" if len(missed) > 1 else ""} não encontrado{"s" if len(missed) > 1 else ""}</span>',
                        unsafe_allow_html=True)
            for r in missed:
                st.button(f"Ver nódulo de {r.diameter_mm:.1f} mm (corte {round(r.iz)})", key=f"miss_{r.iz:.1f}",
                          on_click=go_to, args=(round(r.iz),), width="stretch")

if ana:
    fig = go.Figure()
    if show_gt:
        for r in refs:
            half = r.diameter_mm / 2 / sz
            fig.add_vrect(x0=r.iz - half, x1=r.iz + half, fillcolor="#40DC78", opacity=0.18, line_width=0)
    fig.add_trace(go.Scatter(x=np.arange(nz), y=ana.profile, mode="lines", line=dict(color="#FFB000", width=1.6),
                             fill="tozeroy", fillcolor="rgba(255,176,0,0.16)",
                             hovertemplate="corte %{x}<br>confiança %{y:.2f}<extra></extra>"))
    fig.add_hline(y=thr, line=dict(color="#7A8399", dash="dot", width=1))
    fig.add_vline(x=ss.k, line=dict(color="#5AA0FF", width=2))
    fig.update_layout(height=150, margin=dict(l=8, r=8, t=28, b=8), showlegend=False,
                      title=dict(text="Mapa de suspeita ao longo do exame · clique para ir ao corte", font=dict(size=13)),
                      yaxis=dict(range=[0, 1], showticklabels=False), xaxis=dict(showgrid=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", clickmode="event+select")
    st.plotly_chart(fig, width="stretch", on_select=on_profile, selection_mode="points", key="profile_chart",
                    config={"displayModeBar": False})

    e1, e2 = st.columns(2)
    with e1.expander("Vista coronal"):
        row = int(round(sel.iy)) if sel else vol.shape_zyx[1] // 2
        st.image(core.coronal(vol, row, window, cands, refs if show_gt else [], ss.k), width="stretch",
                 caption="laranja: achados · verde: radiologistas · azul: corte atual")
    with e2.expander("Exportar"):
        if cands:
            st.download_button("Achados (CSV)", pd.DataFrame([vars(c) for c in cands]).to_csv(index=False),
                               file_name=f"achados_{ex['uid']}.csv", mime="text/csv", width="stretch")
        ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        st.download_button("Imagem do corte (PNG)", png.tobytes(), file_name=f"{ex['uid']}_corte{ss.k}.png",
                           mime="image/png", width="stretch")
