# Amazon Product Review Sentiment Analysis with BERT

A multi-class NLP sentiment classification and exploratory data analysis (EDA) project on 34,660 Amazon consumer product reviews (`1429_1.csv`) using **PyTorch**, **Hugging Face Transformers** (`bert-base-uncased`), **Scikit-learn**, and **Seaborn/Matplotlib** to classify reviews into **Negative**, **Neutral**, and **Positive** sentiment.

## Key Steps
- **Environment & Model Setup:** Configured PyTorch with CUDA GPU acceleration (`SEED=42`) and loaded the `bert-base-uncased` tokenizer and sequence classification weights via Hugging Face `transformers` and `accelerate`.
- **Data Cleaning & Target Mapping:** Loaded `1429_1.csv` (`34,660` rows, `21` columns), retained `reviews.text`, `reviews.title`, and `reviews.rating`, dropped rows with missing text/ratings and duplicate reviews (`34,626` unique reviews), and mapped star ratings into three sentiment classes: **Negative** (`1–2` stars, `0`), **Neutral** (`3` stars, `1`), and **Positive** (`4–5` stars, `2`).
- **Exploratory Data Analysis (EDA):**
  - Plotted star-rating frequencies and sentiment class proportions, highlighting severe class imbalance (`~93%` Positive reviews vs. minority Neutral and Negative classes).
  - Analyzed review word-count distributions across sentiment categories (`mean: 30.2` words, `median: 21.0` words, `95th percentile: 80.0` words), informing a `128`-token maximum sequence length.
  - Extracted the top 10 most frequent terms per sentiment class using `CountVectorizer(stop_words="english")` and inspected representative sample reviews from each class.

## Tech Stack
Python, PyTorch, Hugging Face Transformers (`bert-base-uncased`), Accelerate, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Run
Place `1429_1.csv` in the project directory, install `transformers` and `accelerate`, and run the notebook on a GPU runtime in Google Colab or Jupyter Notebook.
```[cite: 14]
