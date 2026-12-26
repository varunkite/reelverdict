# Reel Verdict

Polarity-based sentiment analysis of movie reviews using BERT fine-tuned on IMDB (94.4% test accuracy), served through a FastAPI web app.

![Reel Verdict home page](screenshots/home.png)

## Features
- Pick a film, write a review and get a **positive** or **negative** verdict with a confidence score
- Reviews are saved in SQLite
- Each film shows its share of positive reviews

The four films are fictional and exist only for the demo.

## Tech stack
Python, PyTorch, Hugging Face Transformers, FastAPI, SQLite, HTML/CSS/JavaScript

## Dataset
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), split with stratification into 80% training, 10% validation and 10% test (seed 42).

## Training
| Setting | Value |
|---|---|
| Model | `bert-base-uncased` |
| Maximum length | 512 (dynamic padding) |
| Epochs | 2 |
| Batch size | 8 (gradient accumulation 2) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Schedule | Linear with 10% warmup |
| Gradient clipping | 1.0 |
| Hardware | Kaggle T4 GPU, mixed precision |

The best model was chosen by validation F1.

## Results (5,000 test reviews)
| Model | Accuracy | F1 | Errors |
|---|---|---|---|
| TF-IDF + logistic regression | 90.32% | 0.9045 | 484 |
| Fine-tuned BERT | **94.40%** | **0.9443** | **280** |

BERT made about 42% fewer errors than the baseline.

Confusion matrix for BERT:

| | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | 2346 | 154 |
| **Actual positive** | 126 | 2374 |

## Limitations
- There is no neutral class, so mixed or neutral reviews are forced into positive or negative.
- Implied sentiment can be misread. "I expected to hate it, and I was completely wrong" was predicted negative, while "I expected to hate it, but I loved it" was predicted positive.

## Run locally
The trained model is not included because of its size. Train it with the notebook, then copy `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` into `model/`.

Commands for Windows:

```
git clone https://github.com/varunkite/reel-verdict.git
cd reel-verdict
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m uvicorn app:app
```

Open http://127.0.0.1:8000. The API docs are at http://127.0.0.1:8000/docs.

## Project structure
```
app.py              FastAPI backend and model inference
movies.json         Film list
static/index.html   Web page
static/posters/     Poster images
model/              Trained model files (not in the repo)
```
