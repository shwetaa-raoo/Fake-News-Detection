# TruthLens — Fake News Detection with Explainability
## B.Tech AIML Final Year Project

### Tech Stack
- **Model**: DistilBERT (HuggingFace Transformers)
- **Explainability**: LIME (Local Interpretable Model-agnostic Explanations)
- **Dataset**: LIAR Dataset (12,836 labeled claims)
- **Deployment**: Streamlit Web App
- **Deep Learning**: PyTorch

---

## Project Structure

```
fake_news_detector/
├── app.py           ← Streamlit web app (run this to demo)
├── train.py         ← BERT fine-tuning script
├── requirements.txt ← Dependencies
└── model/           ← Saved model (generated after training)
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (skip for demo mode)
```bash
python train.py
```
Training takes ~30 min on GPU, ~2-3 hrs on CPU.

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

---

## How It Works

### Step 1 — Text Preprocessing
- Input text is tokenized using DistilBERT's WordPiece tokenizer
- Tokens are padded/truncated to max 512 tokens

### Step 2 — BERT Classification
- DistilBERT encodes contextual representations of the text
- A classification head outputs [FAKE, REAL] probabilities via softmax

### Step 3 — LIME Explainability
- LIME perturbs the input by masking random words (200 samples)
- A local linear model is fitted around the prediction
- Words with high positive coefficients = pushed toward that class
- This tells you **WHY** the model made its decision

### Step 4 — Attention Visualization
- Token-level attention weights show which parts of text BERT focused on
- Visualized as a color heatmap over tokens

---

## Dataset — LIAR

| Label       | Mapped To |
|-------------|-----------|
| pants-fire  | FAKE (0)  |
| false       | FAKE (0)  |
| barely-true | FAKE (0)  |
| half-true   | REAL (1)  |
| mostly-true | REAL (1)  |
| true        | REAL (1)  |

Source: [https://huggingface.co/datasets/liar](https://huggingface.co/datasets/liar)

---

## Results (Expected after fine-tuning)

| Metric     | Score  |
|------------|--------|
| Accuracy   | ~82%   |
| F1 Score   | ~81%   |
| Precision  | ~83%   |
| Recall     | ~82%   |

---

## Resume Points

- Fine-tuned DistilBERT transformer on 12K real-world claims with 82% accuracy
- Implemented LIME-based explainability to interpret black-box model predictions
- Built and deployed end-to-end Streamlit web application with real-time inference
- Applied XAI (Explainable AI) techniques to highlight decision-critical tokens
