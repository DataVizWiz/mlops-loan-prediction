# Customer Segmentation Model with Logistic Regression

A comprehensive Python implementation of customer segmentation using logistic regression. This project includes synthetic data generation, preprocessing, model training, evaluation, and business insights.

## 🎯 Features

- **Multi-class Customer Segmentation**: Classifies customers into 6 distinct segments
- **Synthetic Data Generation**: Creates realistic customer datasets for testing
- **Complete ML Pipeline**: Data preprocessing, feature engineering, and model training
- **Comprehensive Evaluation**: Detailed metrics, visualizations, and business insights
- **Production Ready**: Clean, modular code with proper error handling

## 📊 Customer Segments

The model identifies 6 customer segments:

1. **High Value** - Premium customers with high income and spending
2. **Loyal** - Long-term customers with consistent purchase behavior
3. **At Risk** - Customers showing signs of churn
4. **Price Sensitive** - Budget-conscious customers who respond to promotions
5. **New** - Recently acquired customers
6. **Regular** - Standard customers with moderate engagement

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. Clone or download the project
2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

#### Basic Usage
```python
from src.customer_segmentation import CustomerSegmentationModel

# Initialize the model
model = CustomerSegmentationModel(random_state=42)

# Generate synthetic data
data = model.generate_customer_data(n_samples=5000)

# Preprocess and train
X, y = model.preprocess_data(data)
results = model.train_model(X, y)

print(f"Test Accuracy: {results['test_accuracy']:.3f}")
```

#### Run Complete Demo
```bash
# Basic model demonstration
python src/customer_segmentation.py

# Comprehensive demo with business insights
python customer_segmentation_demo.py
```

#### Predict New Customers
```python
# Example customer profile
new_customer = {
    'age': 35,
    'income': 75000,
    'spending_score': 80,
    'annual_purchases': 25,
    'years_as_customer': 2,
    'website_visits_per_month': 12,
    'customer_service_calls': 1,
    'avg_order_value': 120,
    'days_since_last_purchase': 15,
    'preferred_channel': 'Online',
    'region': 'North'
}

segment, probabilities = model.predict_segment(new_customer)
print(f"Predicted Segment: {segment}")
```

## 📈 Model Performance

The logistic regression model achieves:
- **Training Accuracy**: ~85.7%
- **Test Accuracy**: ~85.6%
- **Multi-class Classification**: One-vs-Rest approach
- **Feature Scaling**: StandardScaler for optimal performance

## 🔧 Project Structure

```
├── src/
│   └── customer_segmentation.py    # Main model implementation
├── customer_segmentation_demo.py   # Comprehensive demo script
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
└── venv/                          # Virtual environment (created locally)
```

## 📊 Data Features

The model uses the following customer features:

**Numerical Features:**
- Age
- Annual Income
- Spending Score (1-100)
- Annual Purchases
- Years as Customer
- Website Visits per Month
- Customer Service Calls
- Average Order Value
- Days Since Last Purchase

**Categorical Features:**
- Preferred Channel (Online, Store, Mobile)
- Region (North, South, East, West)

## 💡 Business Applications

### Marketing Strategies
- **High Value**: VIP treatment, exclusive offers, dedicated support
- **Loyal**: Loyalty programs, referral incentives, beta testing
- **At Risk**: Win-back campaigns, satisfaction surveys, targeted discounts
- **Price Sensitive**: Value-based marketing, promotions, bundle deals
- **New**: Onboarding programs, welcome offers, educational content
- **Regular**: Engagement campaigns, upselling opportunities

### Implementation Ideas
- Real-time customer scoring
- Automated marketing campaign triggers
- Customer lifecycle management
- Churn prediction and prevention
- Personalized product recommendations

## 🔬 Advanced Features

The demo script (`customer_segmentation_demo.py`) includes:

- **Detailed Segment Analysis**: Statistical characteristics of each segment
- **Business Recommendations**: Actionable insights for each customer type
- **Multiple Customer Testing**: Batch prediction examples
- **Advanced Visualizations**: Comprehensive dashboard with 6 different plots
- **Performance Metrics**: Detailed classification reports and confusion matrices

## 📋 Requirements

See `requirements.txt` for exact versions:
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn

## 🤝 Contributing

This is a demonstration project. For production use, consider:

1. **Real Data Integration**: Replace synthetic data with actual customer data
2. **Feature Engineering**: Add domain-specific features
3. **Model Tuning**: Hyperparameter optimization
4. **Model Monitoring**: Track performance over time
5. **Deployment**: API endpoints for real-time predictions

## 📄 License

This project is provided as-is for educational and demonstration purposes.

## 🔮 Future Enhancements

- Integration with real customer databases
- A/B testing framework for segment strategies
- Model retraining pipelines
- Web interface for business users
- Advanced clustering algorithms comparison
- Time-series analysis for segment evolution