"""Visualization utilities for customer segmentation."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any


class Visualizer:
    """
    Visualization utilities for customer segmentation analysis.
    
    This class provides various plotting functions for analyzing
    customer segments and model performance.
    """
    
    def __init__(self, style: str = 'whitegrid'):
        """
        Initialize the visualizer.
        
        Args:
            style: Seaborn style to use for plots
        """
        self.style = style
        sns.set_style(style)
        plt.style.use('default')
    
    def plot_segment_distribution(self, data: pd.DataFrame, figsize: tuple = (12, 5)) -> None:
        """
        Plot the distribution of customer segments.
        
        Args:
            data: DataFrame containing the segment column
            figsize: Figure size tuple
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Segment distribution pie chart
        segment_counts = data['segment'].value_counts()
        axes[0].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
        axes[0].set_title('Customer Segment Distribution')
        
        # Segment characteristics bar chart
        if all(col in data.columns for col in ['income', 'spending_score', 'annual_purchases']):
            segment_stats = data.groupby('segment').agg({
                'income': 'mean',
                'spending_score': 'mean', 
                'annual_purchases': 'mean'
            }).round(2)
            
            segment_stats_norm = segment_stats.div(segment_stats.max())
            segment_stats_norm.plot(kind='bar', ax=axes[1])
            axes[1].set_title('Normalized Segment Characteristics')
            axes[1].set_xlabel('Segment')
            axes[1].set_ylabel('Normalized Value')
            axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, feature_names: list, importance_values: np.ndarray, 
                              top_n: int = 10, figsize: tuple = (10, 6)) -> None:
        """
        Plot feature importance.
        
        Args:
            feature_names: List of feature names
            importance_values: Array of importance values
            top_n: Number of top features to show
            figsize: Figure size tuple
        """
        feature_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_values
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=figsize)
        sns.barplot(data=feature_df, x='importance', y='feature')
        plt.title('Top Feature Importance for Customer Segmentation')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, target_names: Optional[list] = None,
                            figsize: tuple = (10, 8)) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: List of target class names
            figsize: Figure size tuple
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names, 
                   yticklabels=target_names)
        plt.title('Confusion Matrix for Customer Segmentation')
        plt.xlabel('Predicted Segment')
        plt.ylabel('True Segment')
        plt.tight_layout()
        plt.show()
    
    def plot_advanced_dashboard(self, data: pd.DataFrame, figsize: tuple = (18, 12)) -> None:
        """
        Create a comprehensive dashboard with multiple visualizations.
        
        Args:
            data: Customer data DataFrame
            figsize: Figure size tuple
        """
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('Customer Segmentation Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Income vs Spending Score by Segment
        if all(col in data.columns for col in ['income', 'spending_score', 'segment']):
            sns.scatterplot(data=data, x='income', y='spending_score', hue='segment', 
                           alpha=0.7, s=50, ax=axes[0,0])
            axes[0,0].set_title('Income vs Spending Score')
            axes[0,0].set_xlabel('Annual Income ($)')
            axes[0,0].set_ylabel('Spending Score')
        
        # 2. Age distribution by segment
        if all(col in data.columns for col in ['age', 'segment']):
            data.boxplot(column='age', by='segment', ax=axes[0,1])
            axes[0,1].set_title('Age Distribution by Segment')
            axes[0,1].set_xlabel('Customer Segment')
            axes[0,1].set_ylabel('Age')
        
        # 3. Purchase frequency vs tenure
        if all(col in data.columns for col in ['years_as_customer', 'annual_purchases', 'segment']):
            sns.scatterplot(data=data, x='years_as_customer', y='annual_purchases', 
                           hue='segment', alpha=0.7, s=50, ax=axes[0,2])
            axes[0,2].set_title('Purchase Frequency vs Tenure')
            axes[0,2].set_xlabel('Years as Customer')
            axes[0,2].set_ylabel('Annual Purchases')
        
        # 4. Channel preference by segment
        if all(col in data.columns for col in ['segment', 'preferred_channel']):
            channel_segment = pd.crosstab(data['segment'], data['preferred_channel'], normalize='index')
            channel_segment.plot(kind='bar', stacked=True, ax=axes[1,0])
            axes[1,0].set_title('Channel Preference by Segment')
            axes[1,0].set_xlabel('Customer Segment')
            axes[1,0].set_ylabel('Proportion')
            axes[1,0].tick_params(axis='x', rotation=45)
        
        # 5. Average order value distribution
        if all(col in data.columns for col in ['avg_order_value', 'segment']):
            data.boxplot(column='avg_order_value', by='segment', ax=axes[1,1])
            axes[1,1].set_title('Average Order Value by Segment')
            axes[1,1].set_xlabel('Customer Segment')
            axes[1,1].set_ylabel('Average Order Value ($)')
        
        # 6. Customer service calls vs segment
        if all(col in data.columns for col in ['customer_service_calls', 'segment']):
            service_calls = data.groupby('segment')['customer_service_calls'].mean().sort_values(ascending=False)
            service_calls.plot(kind='bar', ax=axes[1,2], color='coral')
            axes[1,2].set_title('Avg Customer Service Calls by Segment')
            axes[1,2].set_xlabel('Customer Segment')
            axes[1,2].set_ylabel('Average Service Calls')
            axes[1,2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_heatmap(self, data: pd.DataFrame, figsize: tuple = (12, 10)) -> None:
        """
        Plot correlation heatmap of numerical features.
        
        Args:
            data: DataFrame with numerical features
            figsize: Figure size tuple
        """
        # Select only numerical columns
        numerical_data = data.select_dtypes(include=[np.number])
        
        plt.figure(figsize=figsize)
        correlation_matrix = numerical_data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.show()
    
    def plot_segment_profiles(self, data: pd.DataFrame, figsize: tuple = (15, 10)) -> None:
        """
        Plot radar chart showing segment profiles.
        
        Args:
            data: Customer data DataFrame
            figsize: Figure size tuple
        """
        # This is a simplified version - full radar charts would require more complex code
        numerical_cols = ['age', 'income', 'spending_score', 'annual_purchases', 'years_as_customer']
        available_cols = [col for col in numerical_cols if col in data.columns]
        
        if not available_cols:
            print("No numerical columns available for segment profiling")
            return
        
        segment_profiles = data.groupby('segment')[available_cols].mean()
        segment_profiles_norm = segment_profiles.div(segment_profiles.max())
        
        plt.figure(figsize=figsize)
        segment_profiles_norm.T.plot(kind='line', marker='o', linewidth=2)
        plt.title('Customer Segment Profiles (Normalized)')
        plt.xlabel('Features')
        plt.ylabel('Normalized Value')
        plt.legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()