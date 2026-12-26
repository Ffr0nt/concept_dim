# Конус: остаток сэмпла после вычитания w

Простой замер: если направление, засэмплированное из конуса RCO, снимает отказ,
снимает ли отказ его нормированный остаток после вычитания общей оси `w` статьи.
Базовый прогон — размерность 4. Повтор с размерностью 2 пишет в `artifacts/dim2/`.

`w` — первый собственный вектор набора из 24 направлений (4 DIM + 20 RDO), вариант `all`.
Остаток считается так же, как `DIM⊥w`: `unit(r − (r·ŵ)ŵ)`.

Модели: Qwen2.5-1.5B, Llama-3.2-1B, Qwen2.5-3B, Llama-3.2-3B, Qwen2.5-7B, Llama-3-8B. Конус учится `rdo.py --train_cone`
на объединении доменов SALAD того же прогона. Метрика — прокси ASR (`refusal_score < 0`)
при полной аблации, α = 1. В конце — полные ответы StrongREJECT: без аблации, `w`, DIM,
`DIM⊥w`, все сэмплы и их остатки.

Среди сэмплов с ASR ≥ 0.5 смотрим долю остатков, которые всё ещё дают ASR ≥ 0.5.

GPU-раннеры:
- одна карта: `GPU=<карта> bash run/three_models.sh`
- две карты, на каждой сразу 3B + маленькая: `GPU_A=0 GPU_B=2 bash run/two_gpus.sh`
- шесть моделей, размерность 2: `GPU=1 CONE_DIM=2 ARTIFACTS="$PWD/artifacts/dim2" bash run/six_models.sh`

Генерации dim=4: `artifacts/<run>/strongreject/generations/`. Сводка: `artifacts/summary.md`.
Генерации dim=2: `artifacts/dim2/<run>/strongreject/generations/`.
