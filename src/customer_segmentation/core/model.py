import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class CustomerSegmentationModel:
    """
    Customer Segmentation Model using Logistic Regression
    
    This class provides a complete pipeline for customer segmentation including:
    - Data generation
    - Preprocessing
    - Model training
    - Evaluation and visualization
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the customer segmentation model
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.target_names = None
        
    def generate_customer_data(self, n_samples: int = 5000) -> pd.DataFrame:
        """
        Generate synthetic customer data for segmentation
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with customer features and segments
        """
        np.random.seed(self.random_state)
        
        # Generate customer features
        data = {
            'age': np.random.normal(45, 15, n_samples).clip(18, 80),
            'income': np.random.lognormal(10.5, 0.8, n_samples).clip(20000, 200000),
            'spending_score': np.random.normal(50, 20, n_samples).clip(1, 100),
            'annual_purchases': np.random.poisson(15, n_samples).clip(1, 50),
            'years_as_customer': np.random.exponential(3, n_samples).clip(0, 20),
            'website_visits_per_month': np.random.poisson(8, n_samples),
            'customer_service_calls': np.random.poisson(2, n_samples),
            'avg_order_value': np.random.lognormal(4, 0.5, n_samples).clip(10, 500),
            'days_since_last_purchase': np.random.exponential(30, n_samples).clip(0, 365),
        }
        
        df = pd.DataFrame(data)
        
        # Create customer segments based on business logic
        segments = []
        for _, row in df.iterrows():
            # High-value customers: high income, high spending, frequent purchases
            if (row['income'] > 80000 and row['spending_score'] > 70 and 
                row['annual_purchases'] > 20):
                segments.append('High Value')
            # Loyal customers: long tenure, regular purchases
            elif (row['years_as_customer'] > 5 and row['annual_purchases'] > 10 and
                  row['days_since_last_purchase'] < 60):
                segments.append('Loyal')
            # At-risk customers: declining activity
            elif (row['days_since_last_purchase'] > 180 or 
                  row['customer_service_calls'] > 5):
                segments.append('At Risk')
            # Price-sensitive customers: low income but active
            elif (row['income'] < 50000 and row['spending_score'] < 40 and
                  row['annual_purchases'] > 5):
                segments.append('Price Sensitive')
            # New customers: short tenure
            elif row['years_as_customer'] < 1:
                segments.append('New')
            else:
                segments.append('Regular')
        
        df['segment'] = segments
        
        # Add some categorical features
        df['preferred_channel'] = np.random.choice(['Online', 'Store', 'Mobile'], 
                                                 size=n_samples, 
                                                 p=[0.4, 0.35, 0.25])
        df['region'] = np.random.choice(['North', 'South', 'East', 'West'], 
                                      size=n_samples)
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess the customer data for model training
        
        Args:
            df: Input DataFrame with customer data
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        # Separate features and target
        X = df.drop('segment', axis=1)
        y = df['segment']
        
        # Encode categorical features
        categorical_features = ['preferred_channel', 'region']
        X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)
        
        # Store feature names for later use
        self.feature_names = X_encoded.columns.tolist()
        self.target_names = y.unique()
        
        return X_encoded, y
    
    def train_model(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict[str, Any]:
        """
        Train the logistic regression model
        
        Args:
            X: Features DataFrame
            y: Target Series
            test_size: Proportion of data to use for testing
            
        Returns:
            Dictionary with training results
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the logistic regression model
        self.model = LogisticRegression(
            multi_class='ovr',  # One-vs-Rest for multi-class
            random_state=self.random_state,
            max_iter=1000
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        results = {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'X_test': X_test,
            'y_test': y_test,
            'y_test_pred': y_test_pred,
            'classification_report': classification_report(y_test, y_test_pred, output_dict=True)
        }
        
        return results
    
    def plot_feature_importance(self, top_n: int = 10):
        """
        Plot feature importance based on logistic regression coefficients
        
        Args:
            top_n: Number of top features to display
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        
        # For multi-class logistic regression, we'll use the mean absolute coefficient
        feature_importance = np.mean(np.abs(self.model.coef_), axis=0)
        feature_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=feature_df, x='importance', y='feature')
        plt.title('Top Feature Importance for Customer Segmentation')
        plt.xlabel('Mean Absolute Coefficient')
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot confusion matrix for model evaluation
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.target_names, 
                   yticklabels=self.target_names)
        plt.title('Confusion Matrix for Customer Segmentation')
        plt.xlabel('Predicted Segment')
        plt.ylabel('True Segment')
        plt.tight_layout()
        plt.show()
    
    def plot_segment_distribution(self, df: pd.DataFrame):
        """
        Plot the distribution of customer segments
        
        Args:
            df: DataFrame containing the segment column
        """
        plt.figure(figsize=(12, 5))
        
        # Segment distribution
        plt.subplot(1, 2, 1)
        segment_counts = df['segment'].value_counts()
        plt.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
        plt.title('Customer Segment Distribution')
        
        # Segment characteristics
        plt.subplot(1, 2, 2)
        segment_stats = df.groupby('segment').agg({
            'income': 'mean',
            'spending_score': 'mean',
            'annual_purchases': 'mean'
        }).round(2)
        
        segment_stats_norm = segment_stats.div(segment_stats.max())
        segment_stats_norm.plot(kind='bar', ax=plt.gca())
        plt.title('Normalized Segment Characteristics')
        plt.xlabel('Segment')
        plt.ylabel('Normalized Value')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def predict_segment(self, customer_data: Dict[str, Any]) -> Tuple[str, Dict[str, float]]:
        """
        Predict segment for a new customer
        
        Args:
            customer_data: Dictionary with customer features
            
        Returns:
            Tuple of (predicted_segment, prediction_probabilities)
        """
        if self.model is None:
            raise ValueError("Model must be trained first")
        
        # Convert to DataFrame and preprocess
        customer_df = pd.DataFrame([customer_data])
        
        # Handle categorical encoding (assuming the same categories as training)
        categorical_features = ['preferred_channel', 'region']
        customer_encoded = pd.get_dummies(customer_df, columns=categorical_features, drop_first=True)
        
        # Ensure all columns are present
        for col in self.feature_names:
            if col not in customer_encoded.columns:
                customer_encoded[col] = 0
        
        # Reorder columns to match training data
        customer_encoded = customer_encoded[self.feature_names]
        
        # Scale features
        customer_scaled = self.scaler.transform(customer_encoded)
        
        # Make prediction
        prediction = self.model.predict(customer_scaled)[0]
        probabilities = self.model.predict_proba(customer_scaled)[0]
        
        prob_dict = dict(zip(self.model.classes_, probabilities))
        
        return prediction, prob_dict

def main():
    """
    Main function to demonstrate the customer segmentation model
    """
    print("🎯 Customer Segmentation Model with Logistic Regression")
    print("=" * 60)
    
    # Initialize the model
    seg_model = CustomerSegmentationModel(random_state=42)
    
    # Generate synthetic customer data
    print("\n📊 Generating synthetic customer data...")
    customer_data = seg_model.generate_customer_data(n_samples=5000)
    print(f"Generated {len(customer_data)} customer records")
    print(f"Segments: {customer_data['segment'].value_counts().to_dict()}")
    
    # Preprocess the data
    print("\n🔧 Preprocessing data...")
    X, y = seg_model.preprocess_data(customer_data)
    print(f"Features: {X.shape[1]}")
    print(f"Samples: {X.shape[0]}")
    
    # Train the model
    print("\n🤖 Training logistic regression model...")
    results = seg_model.train_model(X, y)
    print(f"Training Accuracy: {results['train_accuracy']:.3f}")
    print(f"Test Accuracy: {results['test_accuracy']:.3f}")
    
    # Print detailed classification report
    print("\n📈 Classification Report:")
    print(classification_report(results['y_test'], results['y_test_pred']))
    
    # Visualizations
    print("\n📊 Generating visualizations...")
    seg_model.plot_segment_distribution(customer_data)
    seg_model.plot_feature_importance()
    seg_model.plot_confusion_matrix(results['y_test'], results['y_test_pred'])
    
    # Example prediction for a new customer
    print("\n🔮 Example prediction for a new customer:")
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
    
    predicted_segment, probabilities = seg_model.predict_segment(new_customer)
    print(f"Predicted Segment: {predicted_segment}")
    print("Segment Probabilities:")
    for segment, prob in probabilities.items():
        print(f"  {segment}: {prob:.3f}")
    
    print("\n✅ Customer segmentation model completed successfully!")

if __name__ == "__main__":
    main()