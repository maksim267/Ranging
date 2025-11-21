# Ranking
Here is your full project analysis rewritten cleanly and professionally in **Markdown format**:

---

# **Project Analysis: 21vek Product Ranking System**

## **Overview**

This project implements a product ranking system for the e-commerce platform **21vek.by**, using **CatBoostRanker** to optimize search result ordering based on user behavior and product relevance.

---

## **1. Data Structure**

### **Main Data Sources**

* **train.csv** — User search interaction data
* **products.csv** — Product catalog
* **test.csv** — Evaluation dataset

### **Key Features in Training Data**

* User search queries and metadata
* Product positioning and interactions
* Pricing and availability data
* Relevance scores (target variable)

---

## **2. Data Preprocessing Pipeline**

### **Products Data Cleaning**

* Removal of duplicate product IDs
* Handling missing values (none detected)
* Removal of redundant `replaced_by` column
* Categorical feature processing (`type`, `brand`, `category`)

### **Feature Engineering**

* 4-level category hierarchy
* Text feature extraction from product descriptions
* Price and discount features

---

## **3. Model Architecture**

### **Core Model**

**CatBoostRanker**

* Gradient boosting optimized for ranking tasks
* Native categorical feature handling
* Strong generalization and overfitting robustness

### **Training Setup**

* Uses CatBoost `Pool` for efficient ranking
* Groups by search sessions (`group_id`)
* Optimizes ranking metrics (NDCG)

---

## **4. Evaluation Metrics**

### **Primary Metric**

**NDCG (Normalized Discounted Cumulative Gain)**

* Measures relevance and position importance
* Ideal for search result ranking

### **Additional Analysis**

* Category distribution
* Price/discount patterns
* User behavior trends

---

## **5. Technical Implementation**

### **Libraries**

* **Core ML:** CatBoost, scikit-learn
* **Data:** pandas, numpy
* **Visualization:** matplotlib, seaborn
* **System:** gc, psutil, os

---

# **Neural Network Approach (Experimental)**

Transformer-based ranking using **ruBert**, partially implemented.

---

## **Prerequisites**

```python
data_tr['is_new_user'] = 0
# Convert categorical features: device, type, model, category_3, available
```

---

## **Key Neural Network Components**

### **1. Query Enrichment**

```python
def enrich_query_with_features(query, row):
    """Enhances search queries by adding product features, price, availability, and user context."""
```

**Features Added:**

* Product specifications (model, type, categories)
* Pricing and discounts
* Availability indicators
* Device and user context

---

### **2. Custom Dataset Class**

```python
class SearchSessionDataset(torch.utils.data.Dataset):
    """Dataset for search sessions with tokenization, normalization, and categorical encoding."""
```

**Capabilities:**

* ruBert tokenization
* Numerical feature standardization
* Categorical embeddings
* Group-based sampling

---

### **3. TransformerRanker Model**

```python
class TransformerRanker(nn.Module):
    """Neural ranking model combining text, categorical, and numerical embeddings."""
```

**Architecture:**

* ruBert text encoder
* Embedding layers for categorical features
* Dense projections for numerical features
* Ranking head for relevance prediction

---

### **4. Training Infrastructure**

```python
class GroupedRankingTrainer:
    """Framework supporting listwise, pairwise, and pointwise ranking losses."""
```

**Training Features:**

* Multiple ranking loss functions
* Group-aware sampling
* Learning rate scheduling
* Gradient clipping

---

### **5. Evaluation & Prediction**

```python
class Predictor:
    """Handles inference and maintains preprocessing consistency."""
```

**Metrics:**

* NDCG
* DCG/IDCG
* Group/session-based evaluation

---

## **Implementation Status**

**Current:** Experimental / incomplete
**Required Modifications:**

* Apply categorical encodings
* Fix NN pipeline
* Complete transformer training

---

## **Dependencies**

```bash
pip install -U "transformers>=4.35.0" "huggingface-hub>=0.18.0" tokenizers sentencepiece
```

### **Model Configuration**

* Base model: `cointegrated/rubert-tiny`
* Hidden dimension: 256
* Custom embeddings
* Optional transformer freezing

---

## **Training Pipeline**

### **Training Example**

```python
model, tokenizer = train_transformer_ranker(
    model,
    data_tr[:3000000],
    num_epochs=5,
    num_join_group=10,
    print_num_batch=100000,
    data_eval=data_eval
)
```

### **Model Saving**

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'tokenizer': tokenizer,
}, 'transformer_ranker2.pth')
```

---

# **Environment Configuration & Deployment**

### **Supported Environments**

* **Kaggle** (active)
* **Google Colab** (commented)
* **Local machine** (commented)

### **Kaggle Example**

```python
data_tr = pd.read_csv('/kaggle/input/21-vek-by-searched-products-ranking/train.csv')
all_products = pd.read_csv('/kaggle/input/21-vek-by-searched-products-ranking/products.csv')
```

### **Google Colab Example**

```python
# from google.colab import drive
# drive.mount('/content/gdrive/')
# !unzip -q /content/gdrive/MyDrive/21-vek-by-searched-products-ranking.zip
```

### **Local Development Example**

```python
# data = pd.read_csv('/content/train.csv')
```

---

## **Environment Auto-Detection**

```python
import os

if 'KAGGLE' in os.environ:
    data_path = '/kaggle/input/21-vek-by-searched-products-ranking/'
elif 'COLAB' in os.environ:
    from google.colab import drive
    drive.mount('/content/gdrive/')
    data_path = '/content/gdrive/MyDrive/'
else:
    data_path = './'
```

---

# **Test Data Handling**

* Test dataset loading is currently disabled
* Training is the main focus
* Modular design allows easy future inference

---

# **Business Value**

### **Search Optimization**

* Improved product discovery
* Higher conversion rates
* Personalized search experiences

### **Analytics Insights**

* Category performance
* Price sensitivity
* User behavior modeling

---

# **Next Steps & Recommendations**

## **Immediate Improvements**

### **Feature Engineering**

* Query-title similarity
* User historical features
* Seasonal effects

### **Model Optimization**

* CatBoost hyperparameter tuning
* Ensemble of ranking models
* Cross-validation

### **Neural Network Development**

* Fix categorical transformations
* Full pipeline execution
* Compare transformer vs. CatBoost

### **Data Enhancements**

* User session sequences
* Image + description embeddings
* Real-time features

---

## **Neural Network – Next Steps**

### **Complete Implementation**

* Full categorical preprocessing
* Proper validation
* Training stability improvements

### **Performance Improvements**

* Gradient accumulation
* Mixed precision
* Distributed training
* Model quantization

---

# **Deployment Readiness**

### **Scalability**

* Distributed training
* Optimized inference
* A/B testing framework

### **Monitoring**

* Drift detection
* Feature importance tracking
* Regular retraining schedule

---

If you'd like, I can also prepare a **PDF**, **README.md**, **presentation**, or **diagram** version of this document.
