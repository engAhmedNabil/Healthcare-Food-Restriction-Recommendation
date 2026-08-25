# 🥗 Healthcare Food Restriction & Recommendation System

A healthcare-focused component developed as part of a **Graduation Project** for a mobile application that provides personalized food suitability analysis, food recommendations, and dietary chatbot assistance.

The system analyzes a patient's health conditions and the ingredients of food products to determine whether a product is suitable. When a product is considered unsuitable, the system searches for a more suitable alternative based on ingredient similarity.

It also provides a **healthcare dietary chatbot** that understands user questions and returns nutrition-related guidance through semantic similarity.

---

## 🎯 Project Overview

The main objective of this component is to help patients make better food choices based on their health conditions.

The workflow is:

```text
Patient Health Conditions
          ↓
    Food Product
          ↓
   Ingredient Analysis
          ↓
   Health Restrictions
          ↓
 ┌─────────────────────┐
 │ Suitable Product?   │
 └─────────────────────┘
       ↓          ↓
      Yes         No
       ↓          ↓
   Suitable    Find Similar
   Product      Alternatives
                    ↓
             Recommended Product
```

In addition, users can interact with a healthcare chatbot to ask questions related to nutrition and dietary management.

---

## 🚀 Key Features

### 1. Food Suitability Analysis

The system evaluates food products against health-related dietary restrictions.

Currently supported conditions include:

- Obesity
- High Cholesterol
- High Blood Pressure
- Diabetes

The system maintains condition-specific forbidden food/ingredient categories and checks whether the submitted ingredients contain restricted items.

---

### 2. Ingredient Processing

Food ingredient text is processed using NLP techniques before similarity analysis.

The preprocessing pipeline includes:

- Tokenization using NLTK
- Lowercasing
- Punctuation removal
- Ingredient text normalization

Processed ingredients are stored for subsequent recommendation calculations.

---

### 3. Personalized Food Recommendation

When a product is identified as unsuitable, the system searches the available product dataset for alternatives that satisfy the patient's conditions.

The recommendation process uses:

- `CountVectorizer`
- Bag-of-Words representation
- Cosine Similarity
- Condition-based filtering

The system first filters products that are unsuitable for the patient's conditions and then calculates ingredient similarity to identify a suitable alternative.

---

### 4. Healthcare Chatbot 🤖

The project includes a conversational healthcare chatbot designed to answer nutrition-related questions.

The chatbot uses:

- NLP preprocessing
- Word2Vec embeddings
- Semantic similarity
- Intent classification
- Predefined healthcare advice
- Randomized response selection

The system compares the user's question against a collection of healthcare-related training examples using Word2Vec semantic similarity and selects the most relevant intent.

Example topics include:

- Diabetes nutrition
- Hypertension
- High cholesterol
- Obesity
- Kidney-friendly diets
- IBS
- Anxiety and nutrition
- Heart health
- Vitamin and nutrient recommendations
- Food allergies
- Weight management

---

## 🔌 REST API

The Python backend is exposed through a **Flask REST API** so that the mobile application can communicate with the recommendation and chatbot components.

### Check Product

```http
GET /check/<product_name>&<ingredients_list>&<conditions>
```

Returns information about whether the submitted product is suitable and identifies detected dietary restrictions.

### Recommend Product

```http
GET /recommend/<product_code>&<product_name>&<ingredients_list>&<conditions>
```

Checks the product and, when unsuitable, returns a recommended alternative.

### Chatbot

```http
GET /chatbot/<input_text>
```

Processes the user's question and returns a healthcare-related response.

The Flask application runs on port `5000` and exposes these endpoints for integration with the mobile application.

---

## 🧠 Recommendation Pipeline

```text
Product Name
     +
Ingredients
     +
Patient Conditions
          ↓
Ingredient Preprocessing
          ↓
Forbidden Ingredient Detection
          ↓
Suitable?
    ┌─────┴─────┐
   YES          NO
    ↓            ↓
Return        Filter Suitable
Suitable      Products
              ↓
        CountVectorizer
              ↓
        Cosine Similarity
              ↓
      Recommended Product
```

---

## 🤖 Chatbot Pipeline

```text
User Question
      ↓
Text Tokenization
      ↓
Word2Vec Embeddings
      ↓
Semantic Similarity
      ↓
Best Matching Intent
      ↓
Healthcare Advice
      ↓
API Response
```

The chatbot uses the pretrained `word2vec-google-news-300` model and calculates sentence-level similarity by averaging the vectors of recognized tokens.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Backend | Flask |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | NLTK |
| Word Embeddings | Gensim Word2Vec |
| Similarity | Cosine Similarity |
| API | REST API |
| Data Storage | CSV |

---

## 📂 Repository Structure

```text
Healthcare-Food-Restriction-Recommendation/
│
├── GraduationProject.py
├── output.csv
└── README.md
```

### `GraduationProject.py`

Contains the complete backend implementation including:

- Food restriction logic
- Ingredient analysis
- Product recommendation
- NLP preprocessing
- Healthcare chatbot
- Intent classification
- Flask API endpoints

### `output.csv`

Contains the product and ingredient information used by the recommendation component.

---

## 👨‍💻 My Contribution

As part of the graduation project team, I was responsible for developing the **food restriction, product recommendation, and healthcare chatbot components**.

My responsibilities included:

- Developing the food suitability analysis logic.
- Mapping patient health conditions to dietary restrictions.
- Processing and analyzing food ingredients.
- Building the product recommendation mechanism using similarity analysis.
- Implementing the NLP preprocessing pipeline.
- Developing the healthcare chatbot.
- Implementing semantic intent classification using Word2Vec.
- Developing Flask REST API endpoints to integrate the backend functionality with the mobile application.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/engAhmedNabil/Healthcare-Food-Restriction-Recommendation.git
cd Healthcare-Food-Restriction-Recommendation
```

Install the required packages:

```bash
pip install flask pandas numpy scikit-learn nltk scipy gensim joblib
```

The application downloads the required NLTK resources when they are not already available.

The chatbot also loads the pretrained:

```text
word2vec-google-news-300
```

model through Gensim.

---

## ▶️ Running the Application

Run:

```bash
python GraduationProject.py
```

The Flask server will start on:

```text
http://localhost:5000
```

The API can then be accessed by the mobile application.

---

## ⚠️ Disclaimer

This project was developed as an academic graduation project and is intended for educational and demonstration purposes.

The dietary recommendations provided by the system should **not be considered a substitute for professional medical or nutritional advice**.

---

## 📌 Project Context

This repository contains **my implemented component** of a larger healthcare mobile application developed as a graduation project.

The complete mobile application included additional components developed by other team members.

---

## 👤 Author

**Ahmed Nabil**

Data Engineering | Machine Learning | Data Analytics

[GitHub](https://github.com/engAhmedNabil)

---

⭐ If you find this project interesting, feel free to explore the repository.
