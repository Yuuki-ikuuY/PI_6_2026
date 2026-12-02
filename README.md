# NoduLens · Detecção de nódulos pulmonares em TC com YOLOv11

Projeto Integrador 6 · Ciência da Computação · Instituto Mauá de Tecnologia (2026)

**Autores:** João Yuuki Shimbori Lopes, Gabriel Gildin e Murilo Wiermann Teixeira  
**Orientador:** Dr. Rudolf Theoderich Buhler

O NoduLens detecta e localiza nódulos pulmonares em tomografias computadorizadas de tórax. Ele usa
variantes do YOLO11 treinadas no conjunto público [LUNA16](https://luna16.grand-challenge.org/) e
inclui um aplicativo que abre o exame e mostra, corte a corte, onde o modelo encontrou nódulos.

> ⚠️ Protótipo de pesquisa. Não substitui a avaliação do radiologista e não deve ser usado para diagnóstico.

## Resultados

Avaliação por exame no conjunto de teste (subconjuntos 8 e 9 do LUNA16), pelo protocolo FROC do
desafio. Cada coluna é a sensibilidade com aquele número médio de falsos positivos (FP) por exame.
O CPM é a média das sete colunas.

| Modelo | Parâmetros | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 | **CPM** |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11n | 2,6 M | 0,43 | 0,52 | 0,65 | 0,77 | 0,84 | 0,88 | 0,93 | **0,717** |
| YOLO11s | 9,4 M | 0,44 | 0,55 | 0,66 | 0,74 | 0,84 | 0,90 | 0,93 | **0,723** |

- Os dois modelos ficaram praticamente empatados. O YOLO11n tem cerca de ¼ dos parâmetros, então é a melhor opção para computadores mais simples.
- Com 2 falsos positivos por exame, os modelos encontram 84% dos nódulos; com 8, encontram 93%.
- O YOLO11m não foi treinado, por falta de tempo de GPU.

## Como funciona

![Pipeline](app/assets/pipeline.png)

1. **Caixas a partir das anotações.** O LUNA16 informa o centro e o diâmetro de cada nódulo. Em cada
   corte que cruza o nódulo, a caixa tem lado `2·√(r² − Δz²)`, o diâmetro da “fatia” da esfera naquele
   corte. As coordenadas são convertidas de milímetros para pixels com o SimpleITK.
2. **Entrada 2,5D.** Cada imagem tem três cortes vizinhos (z−1, z, z+1) nos canais RGB, com janela de
   −1000 a 400 HU. Assim o modelo ganha contexto 3D sem o custo de uma rede 3D.
3. **Divisão por exame.** Os subconjuntos 0–6 servem para treino, o 7 para validação e o 8–9 para
   teste. Nenhum paciente aparece em dois conjuntos.
4. **Treino.** O YOLO11 parte de pesos pré-treinados no COCO. Os modelos foram treinados no Kaggle e em um computador pessoal
   com as sementes 42 e 123.
5. **Avaliação por exame.** As detecções de cortes vizinhos são agrupadas em candidatos 3D, e o
   resultado é medido pela curva FROC e pelo CPM, como no desafio LUNA16.

A geração das caixas foi validada em exames sintéticos com nódulos em posições conhecidas. O desvio
máximo foi de 0,5 pixel.

## Estrutura do repositório

| Arquivo / pasta | O que faz |
|---|---|
| `prepare_luna16.py` | converte o LUNA16 no dataset YOLO 2,5D em `dataset_25d/` (a lógica está em `src/luna16_to_yolo.py`) |
| `train_luna16_yolo.py` | treina uma variante com uma semente, retoma com `--resume` e grava `summary.json` |
| `predict_luna16_yolo.py` | roda o modelo em exames inteiros e gera os candidatos 3D (`candidates_test.csv`) |
| `evaluate_luna16_froc.py` | calcula a FROC e o CPM no protocolo do LUNA16 (a lógica está em `src/froc.py`) |
| `summarize_results.py` | junta todas as execuções em tabelas de média ± desvio |
| `kaggle/` | notebook pronto para treinar no Kaggle (veja o [KAGGLE.md](KAGGLE.md)) |
| `app/` | NoduLens, o aplicativo de visualização (Streamlit) |
| `tests/` | testes automatizados com exames sintéticos (`pytest`) |

Os dados (`LUNA16/`, `dataset_25d/`) e os treinos (`runs/`) não ficam no Git, por causa do tamanho.

## Instalação

Requer Python 3.10 ou mais recente.

```bash
git clone https://github.com/Yuuki-ikuuY/PI_6_2026.git
cd PI_6_2026
pip install -r requirements.txt   # para usar GPU, instale antes o PyTorch com CUDA (pytorch.org)
python -m pytest                  # confere se está tudo certo
```

Baixe o LUNA16 (subconjuntos `subset0` a `subset9` e o `annotations.csv`) em
[luna16.grand-challenge.org](https://luna16.grand-challenge.org/) e coloque tudo numa pasta `LUNA16/`
na raiz do projeto.

## Passo a passo

```bash
# 1) gerar o dataset YOLO 2,5D
python prepare_luna16.py

# 2) treinar (local ou no Kaggle, veja o KAGGLE.md)
python train_luna16_yolo.py --model n --seed 42 --epochs 200
python train_luna16_yolo.py --model n --seed 42 --resume        # continua um treino interrompido

# 3) avaliar por exame (FROC) no conjunto de teste
python predict_luna16_yolo.py --weights runs/luna16/yolo11n_seed42/weights/best.pt --split test
python evaluate_luna16_froc.py --candidates runs/luna16/yolo11n_seed42/candidates_test.csv --split test

# 4) tabela com todas as execuções
python summarize_results.py       # gera runs/luna16/results_summary.md
```

## NoduLens (aplicativo)

**Windows:** dê dois cliques em `iniciar_app.bat`. **Linux/Mac:** rode `./iniciar_app.sh`. O navegador
abre sozinho.

O app procura os exames em `LUNA16/` e os pesos em `runs/luna16/*/weights/best.pt`. As duas pastas
podem ser trocadas em ⚙️ Configurações. Para abrir um exame que não é do LUNA16, envie o `.mhd` junto
com o `.raw`, ou um `.nii.gz`.

- Visualizador corte a corte, com as caixas do modelo, a confiança de cada caixa e as marcações dos radiologistas.
- Achados 3D em cartões: o clique leva ao corte e abre uma lupa de 40 × 40 mm.
- Aviso dos nódulos marcados que o modelo não encontrou.
- Mapa de suspeita do exame inteiro, vista coronal e exportação em CSV e PNG.
- Layout responsivo, que também funciona em telas pequenas.

## Tecnologias

Python · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · PyTorch · SimpleITK ·
OpenCV · NumPy · Matplotlib · Streamlit · Plotly · pytest · Kaggle Notebooks

## Referências principais

- SETIO, A. A. A. et al. Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge. *Medical Image Analysis*, 2017.
- KHANAM, R.; HUSSAIN, M. YOLOv11: an overview of the key architectural enhancements. arXiv:2410.17725, 2024.
- SOBOTKA, M. et al. Systematic evaluation of 2D and 3D deep learning detectors for pulmonary nodule detection in chest CT. *TASK Quarterly*, v. 30, n. 2, 2026.
