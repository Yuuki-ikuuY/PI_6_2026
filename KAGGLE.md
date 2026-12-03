# Treinar o YOLO11 na nuvem (Kaggle)

O treino roda no notebook `kaggle/pi6_treino_luna16_kaggle.ipynb`. Os dados vão para o Kaggle uma
vez, como *Dataset* privado. O código vem do GitHub sempre que o notebook roda.

## 0. Uma vez só: conta e código

1. Crie a conta no Kaggle e **verifique o celular** (*Settings → Phone verification*). Sem isso não há GPU nem internet.
2. Faça o push das alterações deste repositório para o GitHub. O notebook clona a branch `main`.

## 1. Subir o `dataset_25d` (no PC que gerou o dataset)

Para pastas de vários GB, a CLI é mais confiável que o navegador:

```bash
pip install kaggle
# Kaggle → Settings → API → "Create New Token" baixa o kaggle.json
# Windows: coloque em C:\Users\<usuario>\.kaggle\kaggle.json   Linux/Mac: ~/.kaggle/kaggle.json
kaggle datasets init -p dataset_25d
# edite dataset_25d/dataset-metadata.json: "title": "luna16-25d", "id": "<seu_usuario>/luna16-25d"
kaggle datasets create -p dataset_25d --dir-mode zip
```

Pelo navegador também funciona: *Datasets → New Dataset*, arraste o `dataset_25d.zip` e marque como **Private**.

> O `data.yaml` guarda o caminho absoluto do PC onde ele foi gerado. Não precisa editar nada:
> o `train_luna16_yolo.py` detecta isso e cria uma cópia corrigida sozinho.

## 2. Rodar o notebook

1. *Code → New Notebook → File → Import Notebook* e escolha `kaggle/pi6_treino_luna16_kaggle.ipynb`.
2. No painel direito, configure: **Accelerator = GPU T4 x2**, **Internet = On** e, em **Add Input**, o dataset `luna16-25d`.
3. Teste rápido: deixe `EPOCHS = 1` e `SEEDS = [42]` e rode as células uma a uma. Anote o tempo de uma época.
4. Treino de verdade: volte para `EPOCHS = 100` e `SEEDS = [42, 123, 2026]` e clique em **Save Version → Save & Run All (Commit)**.
   Pode fechar o navegador. Ao terminar, o resultado está em *Output* (`runs_luna16.zip`).
5. Repita com `MODEL = "s"` e depois `MODEL = "m"` (uma versão para cada variante).

### Se a sessão de 12 h acabar no meio

Crie uma nova versão do notebook e, em **Add Input → Your Work → Notebooks**, adicione a versão que
parou. O notebook copia a pasta `runs` dela e o `--resume` continua da última época salva.

### Quanto tempo cabe na cota (~30 h de GPU por semana)

Multiplique o tempo de uma época (passo 3) por cerca de 60. A parada antecipada (paciência 20)
costuma encerrar antes das 100 épocas. Se não couber tudo até a banca, priorize nesta ordem:
YOLO11n × 3 sementes → YOLO11s × 3 → YOLO11m × 1. O artigo pode reportar o que tiver terminado.

## 3. FROC e tempos (no PC com o LUNA16)

A FROC precisa dos `.mhd` originais dos subconjuntos 8 e 9. Descompacte o `runs_luna16.zip` em
`runs/` e rode, para cada execução:

```bash
python predict_luna16_yolo.py --weights runs/luna16/yolo11n_seed42/weights/best.pt --split test
python evaluate_luna16_froc.py --candidates runs/luna16/yolo11n_seed42/candidates_test.csv --split test
python summarize_results.py          # gera runs/luna16/results_summary.md com as tabelas do artigo
```

## Outras opções de nuvem

| Opção | Custo | Quando usar |
|---|---|---|
| **Kaggle** (este guia) | grátis, ~30 h GPU/semana, sessões de 12 h | primeira escolha |
| **Google Colab** grátis | grátis, T4, tempo variável | complemento quando a cota do Kaggle acabar; monte o Google Drive para salvar `runs/` |
| **Lightning AI** (plano grátis) | créditos mensais, Studio persistente | ambiente tipo VS Code com disco persistente; boa para retomar treinos |
| **RunPod / Vast.ai** | ~US$ 0,30–0,40/h numa RTX 4090 | quando o prazo apertar: treinar n, s e m × 3 sementes pode custar poucas dezenas de dólares |
| **PC local (RTX 3050)** | grátis | use `--batch 8` se faltar memória de vídeo; bom para FROC e para a demonstração |

Em qualquer máquina Linux com GPU (RunPod, Vast.ai, Lightning) o comando é o mesmo:

```bash
git clone https://github.com/Yuuki-ikuuY/PI_6_2026.git && cd PI_6_2026
pip install -r requirements.txt
python train_luna16_yolo.py --model s --seed 42 --data /caminho/dataset_25d/data.yaml --cache ram --resume
```
