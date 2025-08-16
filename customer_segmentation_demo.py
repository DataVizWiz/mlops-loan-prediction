#!/usr/bin/env python3
"""
Customer Segmentation Demo Script

This script demonstrates how to use the CustomerSegmentationModel class
for practical customer segmentation analysis.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from customer_segmentation import CustomerSegmentationModel
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_segment_characteristics(model, data):
    """
    Analyze and display detailed characteristics of each customer segment
    """
    print("\n" + "="*60)
    print("📊 DETAILED SEGMENT ANALYSIS")
    print("="*60)
    
    # Group by segment and calculate statistics
    segment_analysis = data.groupby('segment').agg({
        'age': ['mean', 'std'],
        'income': ['mean', 'std'],
        'spending_score': ['mean', 'std'],
        'annual_purchases': ['mean', 'std'],
        'years_as_customer': ['mean', 'std'],
        'avg_order_value': ['mean', 'std'],
        'days_since_last_purchase': ['mean', 'std'],
        'customer_service_calls': ['mean', 'std']
    }).round(2)
    
    # Flatten column names
    segment_analysis.columns = [f'{col[0]}_{col[1]}' for col in segment_analysis.columns]
    
    for segment in data['segment'].unique():
        print(f"\n🎯 {segment.upper()} CUSTOMERS:")
        print("-" * 40)
        segment_data = segment_analysis.loc[segment]
        
        print(f"Average Age: {segment_data['age_mean']:.1f} ± {segment_data['age_std']:.1f}")
        print(f"Average Income: ${segment_data['income_mean']:,.0f} ± ${segment_data['income_std']:,.0f}")
        print(f"Spending Score: {segment_data['spending_score_mean']:.1f} ± {segment_data['spending_score_std']:.1f}")
        print(f"Annual Purchases: {segment_data['annual_purchases_mean']:.1f} ± {segment_data['annual_purchases_std']:.1f}")
        print(f"Customer Tenure: {segment_data['years_as_customer_mean']:.1f} ± {segment_data['years_as_customer_std']:.1f} years")
        print(f"Avg Order Value: ${segment_data['avg_order_value_mean']:.0f} ± ${segment_data['avg_order_value_std']:.0f}")
        print(f"Days Since Last Purchase: {segment_data['days_since_last_purchase_mean']:.0f} ± {segment_data['days_since_last_purchase_std']:.0f}")

def business_recommendations(data):
    """
    Provide business recommendations based on segment analysis
    """
    print("\n" + "="*60)
    print("💡 BUSINESS RECOMMENDATIONS")
    print("="*60)
    
    segment_counts = data['segment'].value_counts()
    
    recommendations = {
        'High Value': [
            "🎯 Maintain VIP treatment with exclusive offers",
            "📞 Assign dedicated customer success managers",
            "🎁 Provide early access to new products",
            "💎 Create premium loyalty tier benefits"
        ],
        'Loyal': [
            "🏆 Reward loyalty with points programs",
            "📧 Send personalized thank you campaigns",
            "🔄 Encourage referrals with incentives",
            "📊 Use as beta testers for new features"
        ],
        'At Risk': [
            "🚨 Implement win-back campaigns immediately",
            "💬 Conduct satisfaction surveys",
            "💰 Offer targeted discounts or promotions",
            "📞 Proactive customer service outreach"
        ],
        'Price Sensitive': [
            "💸 Focus on value-based marketing",
            "🔥 Highlight sales and promotions",
            "📦 Offer bundle deals and volume discounts",
            "💳 Provide flexible payment options"
        ],
        'New': [
            "👋 Implement comprehensive onboarding",
            "🎓 Provide educational content and tutorials",
            "🎁 Offer welcome discounts or incentives",
            "📈 Track early engagement metrics closely"
        ],
        'Regular': [
            "📈 Focus on engagement and upselling",
            "🎯 Test different marketing approaches",
            "📊 Analyze behavior for segment migration",
            "💡 Identify opportunities for premium conversion"
        ]
    }
    
    for segment, count in segment_counts.items():
        percentage = (count / len(data)) * 100
        print(f"\n🔍 {segment.upper()} ({count:,} customers, {percentage:.1f}%):")
        if segment in recommendations:
            for rec in recommendations[segment]:
                print(f"   {rec}")

def test_multiple_customers(model):
    """
    Test the model with multiple customer profiles
    """
    print("\n" + "="*60)
    print("🧪 TESTING MULTIPLE CUSTOMER PROFILES")
    print("="*60)
    
    test_customers = [
        {
            'name': 'Sarah Premium',
            'age': 42,
            'income': 150000,
            'spending_score': 95,
            'annual_purchases': 35,
            'years_as_customer': 5,
            'website_visits_per_month': 20,
            'customer_service_calls': 0,
            'avg_order_value': 200,
            'days_since_last_purchase': 7,
            'preferred_channel': 'Online',
            'region': 'North'
        },
        {
            'name': 'Mike Budget',
            'age': 28,
            'income': 35000,
            'spending_score': 25,
            'annual_purchases': 8,
            'years_as_customer': 3,
            'website_visits_per_month': 5,
            'customer_service_calls': 1,
            'avg_order_value': 45,
            'days_since_last_purchase': 30,
            'preferred_channel': 'Store',
            'region': 'South'
        },
        {
            'name': 'Jennifer Inactive',
            'age': 38,
            'income': 65000,
            'spending_score': 60,
            'annual_purchases': 12,
            'years_as_customer': 7,
            'website_visits_per_month': 2,
            'customer_service_calls': 8,
            'avg_order_value': 85,
            'days_since_last_purchase': 250,
            'preferred_channel': 'Mobile',
            'region': 'West'
        },
        {
            'name': 'Alex Newcomer',
            'age': 25,
            'income': 55000,
            'spending_score': 70,
            'annual_purchases': 5,
            'years_as_customer': 0.3,
            'website_visits_per_month': 15,
            'customer_service_calls': 2,
            'avg_order_value': 75,
            'days_since_last_purchase': 10,
            'preferred_channel': 'Mobile',
            'region': 'East'
        }
    ]
    
    for customer in test_customers:
        customer_data = {k: v for k, v in customer.items() if k != 'name'}
        predicted_segment, probabilities = model.predict_segment(customer_data)
        
        print(f"\n👤 {customer['name']}:")
        print(f"   Predicted Segment: {predicted_segment}")
        print(f"   Top 3 Probabilities:")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
        for segment, prob in sorted_probs:
            print(f"     {segment}: {prob:.3f}")

def create_advanced_visualizations(data):
    """
    Create additional visualizations for deeper insights
    """
    print("\n📊 Creating advanced visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a comprehensive dashboard
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Customer Segmentation Dashboard', fontsize=16, fontweight='bold')
    
    # 1. Income vs Spending Score by Segment
    sns.scatterplot(data=data, x='income', y='spending_score', hue='segment', 
                   alpha=0.7, s=50, ax=axes[0,0])
    axes[0,0].set_title('Income vs Spending Score')
    axes[0,0].set_xlabel('Annual Income ($)')
    axes[0,0].set_ylabel('Spending Score')
    
    # 2. Age distribution by segment
    data.boxplot(column='age', by='segment', ax=axes[0,1])
    axes[0,1].set_title('Age Distribution by Segment')
    axes[0,1].set_xlabel('Customer Segment')
    axes[0,1].set_ylabel('Age')
    
    # 3. Purchase frequency vs tenure
    sns.scatterplot(data=data, x='years_as_customer', y='annual_purchases', 
                   hue='segment', alpha=0.7, s=50, ax=axes[0,2])
    axes[0,2].set_title('Purchase Frequency vs Tenure')
    axes[0,2].set_xlabel('Years as Customer')
    axes[0,2].set_ylabel('Annual Purchases')
    
    # 4. Channel preference by segment
    channel_segment = pd.crosstab(data['segment'], data['preferred_channel'], normalize='index')
    channel_segment.plot(kind='bar', stacked=True, ax=axes[1,0])
    axes[1,0].set_title('Channel Preference by Segment')
    axes[1,0].set_xlabel('Customer Segment')
    axes[1,0].set_ylabel('Proportion')
    axes[1,0].tick_params(axis='x', rotation=45)
    
    # 5. Average order value distribution
    data.boxplot(column='avg_order_value', by='segment', ax=axes[1,1])
    axes[1,1].set_title('Average Order Value by Segment')
    axes[1,1].set_xlabel('Customer Segment')
    axes[1,1].set_ylabel('Average Order Value ($)')
    
    # 6. Customer service calls vs segment
    service_calls = data.groupby('segment')['customer_service_calls'].mean().sort_values(ascending=False)
    service_calls.plot(kind='bar', ax=axes[1,2], color='coral')
    axes[1,2].set_title('Avg Customer Service Calls by Segment')
    axes[1,2].set_xlabel('Customer Segment')
    axes[1,2].set_ylabel('Average Service Calls')
    axes[1,2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main demo function
    """
    print("🎯 CUSTOMER SEGMENTATION MODEL - COMPREHENSIVE DEMO")
    print("="*80)
    
    # Initialize and train the model
    print("\n1️⃣ Initializing and training the model...")
    seg_model = CustomerSegmentationModel(random_state=42)
    customer_data = seg_model.generate_customer_data(n_samples=8000)
    X, y = seg_model.preprocess_data(customer_data)
    results = seg_model.train_model(X, y)
    
    print(f"✅ Model trained successfully!")
    print(f"   Training Accuracy: {results['train_accuracy']:.3f}")
    print(f"   Test Accuracy: {results['test_accuracy']:.3f}")
    
    # Generate basic visualizations
    print("\n2️⃣ Generating basic visualizations...")
    seg_model.plot_segment_distribution(customer_data)
    seg_model.plot_feature_importance()
    seg_model.plot_confusion_matrix(results['y_test'], results['y_test_pred'])
    
    # Advanced analysis
    print("\n3️⃣ Performing detailed segment analysis...")
    analyze_segment_characteristics(seg_model, customer_data)
    
    # Business recommendations
    print("\n4️⃣ Generating business recommendations...")
    business_recommendations(customer_data)
    
    # Test multiple customers
    print("\n5️⃣ Testing customer predictions...")
    test_multiple_customers(seg_model)
    
    # Advanced visualizations
    print("\n6️⃣ Creating advanced visualizations...")
    create_advanced_visualizations(customer_data)
    
    print("\n" + "="*80)
    print("🎉 DEMO COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\n💡 Next steps:")
    print("   - Integrate with real customer data")
    print("   - Implement automated segmentation pipeline")
    print("   - Set up monitoring for segment drift")
    print("   - Deploy model for real-time predictions")

if __name__ == "__main__":
    main()