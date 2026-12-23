# Experiment Summary Table

| Model | Dataset | Run | F1 | Spearman | Kendall | Hidden Dim | LR | Epochs | Seed | Params | Train (s) | Infer (ms/vid) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| simple_mlp | tvsum | run_001 | **0.5870** | 0.3804 | 0.2643 | 256 | 5e-05 | 40 | 42 | 263,169 | 23.71 | 0.742 |
| vasnet | tvsum | run_001 | **0.5959** | 0.4608 | 0.3224 | 1024 | 5e-05 | 40 | 42 | 5,249,025 | 100.71 | 2.926 |
| vasnet | tvsum | run_002 | **0.6072** | 0.4660 | 0.3250 | 256 | 0.0005 | 40 | 42 | 1,313,793 | 44.91 | 1.376 |
