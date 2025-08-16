"""Main CLI interface for customer segmentation."""

import click
import json
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from customer_segmentation.core.model import CustomerSegmentationModel
from customer_segmentation.core.predictor import Predictor
from customer_segmentation.data.generator import DataGenerator
from customer_segmentation.utils.config import Config

console = Console()


@click.group()
@click.version_option(version="1.0.0", prog_name="customer-segmentation")
@click.pass_context
def main(ctx):
    """
    Customer Segmentation CLI Tool
    
    Advanced customer segmentation using machine learning.
    """
    ctx.ensure_object(dict)
    ctx.obj['config'] = Config()


@main.command()
@click.option('--samples', '-n', default=5000, help='Number of samples to generate')
@click.option('--output', '-o', help='Output file path for the trained model')
@click.option('--config', '-c', help='Configuration file path')
@click.option('--save-data', help='Save generated data to file')
@click.pass_context
def train_model(ctx, samples: int, output: Optional[str], config: Optional[str], save_data: Optional[str]):
    """Train a new customer segmentation model."""
    
    # Load configuration
    if config:
        ctx.obj['config'] = Config(config)
    
    cfg = ctx.obj['config']
    cfg.create_directories()
    
    with console.status("[bold green]Training customer segmentation model..."):
        # Generate data
        data_gen = DataGenerator(random_state=cfg.model.random_state)
        rprint(f"[blue]Generating {samples} customer records...")
        data = data_gen.generate_customer_data(samples)
        
        # Save data if requested
        if save_data:
            data_gen.save_data(data, save_data)
            rprint(f"[green]Data saved to {save_data}")
        
        # Initialize and train model
        model = CustomerSegmentationModel(random_state=cfg.model.random_state)
        X, y = model.preprocess_data(data)
        results = model.train_model(X, y, test_size=cfg.model.test_size)
        
        # Save model
        if output:
            model_path = output
        else:
            model_path = cfg.get_model_path()
        
        predictor = Predictor()
        predictor.save_model(
            model_path, model.model, model.scaler, 
            model.feature_names, model.target_names
        )
    
    # Display results
    rprint("[bold green]✅ Model training completed!")
    
    # Create results table
    table = Table(title="Training Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Training Accuracy", f"{results['train_accuracy']:.3f}")
    table.add_row("Test Accuracy", f"{results['test_accuracy']:.3f}")
    table.add_row("Model Path", str(model_path))
    table.add_row("Samples", str(samples))
    table.add_row("Features", str(len(model.feature_names)))
    
    console.print(table)
    
    # Show segment distribution
    segment_dist = data['segment'].value_counts()
    rprint("\n[bold cyan]Segment Distribution:")
    for segment, count in segment_dist.items():
        percentage = (count / len(data)) * 100
        rprint(f"  {segment}: {count:,} ({percentage:.1f}%)")


@main.command()
@click.option('--model', '-m', help='Path to trained model file')
@click.option('--input', '-i', help='Input file with customer data (JSON)')
@click.option('--output', '-o', help='Output file for predictions')
@click.option('--interactive', is_flag=True, help='Interactive prediction mode')
@click.pass_context
def predict(ctx, model: Optional[str], input: Optional[str], output: Optional[str], interactive: bool):
    """Make predictions with a trained model."""
    
    cfg = ctx.obj['config']
    
    # Load model
    if model:
        model_path = model
    else:
        model_path = cfg.get_model_path()
    
    if not Path(model_path).exists():
        rprint(f"[red]Error: Model file not found: {model_path}")
        return
    
    predictor = Predictor(model_path)
    rprint(f"[green]Model loaded from {model_path}")
    
    if interactive:
        _interactive_prediction(predictor)
    elif input:
        _batch_prediction(predictor, input, output)
    else:
        _example_prediction(predictor)


def _interactive_prediction(predictor: Predictor):
    """Interactive prediction mode."""
    rprint("[bold cyan]Interactive Prediction Mode")
    rprint("Enter customer data (press Ctrl+C to exit):")
    
    try:
        while True:
            customer_data = {}
            
            # Collect customer data
            customer_data['age'] = click.prompt('Age', type=int)
            customer_data['income'] = click.prompt('Annual Income', type=float)
            customer_data['spending_score'] = click.prompt('Spending Score (1-100)', type=int)
            customer_data['annual_purchases'] = click.prompt('Annual Purchases', type=int)
            customer_data['years_as_customer'] = click.prompt('Years as Customer', type=float)
            customer_data['website_visits_per_month'] = click.prompt('Website Visits per Month', type=int)
            customer_data['customer_service_calls'] = click.prompt('Customer Service Calls', type=int)
            customer_data['avg_order_value'] = click.prompt('Average Order Value', type=float)
            customer_data['days_since_last_purchase'] = click.prompt('Days Since Last Purchase', type=int)
            customer_data['preferred_channel'] = click.prompt(
                'Preferred Channel', 
                type=click.Choice(['Online', 'Store', 'Mobile'])
            )
            customer_data['region'] = click.prompt(
                'Region', 
                type=click.Choice(['North', 'South', 'East', 'West'])
            )
            
            # Validate and predict
            if predictor.validate_input(customer_data):
                segment, probabilities = predictor.predict(customer_data)
                
                rprint(f"\n[bold green]Predicted Segment: {segment}")
                rprint("[cyan]Segment Probabilities:")
                for seg, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
                    rprint(f"  {seg}: {prob:.3f}")
            else:
                rprint("[red]Invalid customer data. Please check your inputs.")
            
            if not click.confirm("\nPredict another customer?"):
                break
                
    except KeyboardInterrupt:
        rprint("\n[yellow]Exiting interactive mode...")


def _batch_prediction(predictor: Predictor, input_file: str, output_file: Optional[str]):
    """Batch prediction mode."""
    try:
        with open(input_file, 'r') as f:
            customers_data = json.load(f)
    except Exception as e:
        rprint(f"[red]Error loading input file: {e}")
        return
    
    results = []
    
    with console.status(f"[bold green]Processing {len(customers_data)} customers..."):
        for i, customer_data in enumerate(customers_data):
            if predictor.validate_input(customer_data):
                segment, probabilities = predictor.predict(customer_data)
                results.append({
                    'customer_id': i + 1,
                    'predicted_segment': segment,
                    'probabilities': probabilities,
                    'input_data': customer_data
                })
            else:
                results.append({
                    'customer_id': i + 1,
                    'error': 'Invalid input data',
                    'input_data': customer_data
                })
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        rprint(f"[green]Results saved to {output_file}")
    else:
        rprint(json.dumps(results, indent=2))


def _example_prediction(predictor: Predictor):
    """Show example prediction."""
    example_customer = {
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
    
    segment, probabilities = predictor.predict(example_customer)
    
    rprint("[bold cyan]Example Prediction:")
    rprint(f"[green]Customer Profile: {example_customer}")
    rprint(f"[bold green]Predicted Segment: {segment}")
    rprint("[cyan]Segment Probabilities:")
    for seg, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        rprint(f"  {seg}: {prob:.3f}")


@main.command()
@click.option('--samples', '-n', default=8000, help='Number of samples for demo')
@click.option('--save-model', help='Save trained model to file')
@click.pass_context
def demo(ctx, samples: int, save_model: Optional[str]):
    """Run a comprehensive demonstration of the customer segmentation model."""
    
    cfg = ctx.obj['config']
    cfg.create_directories()
    
    rprint("[bold cyan]🎯 Customer Segmentation Demo")
    rprint("=" * 60)
    
    with console.status("[bold green]Running comprehensive demo..."):
        # Generate data
        data_gen = DataGenerator(random_state=cfg.model.random_state)
        data = data_gen.generate_customer_data(samples)
        
        # Train model
        model = CustomerSegmentationModel(random_state=cfg.model.random_state)
        X, y = model.preprocess_data(data)
        results = model.train_model(X, y)
    
    # Display results
    rprint("\n[bold green]✅ Demo completed!")
    
    # Results table
    table = Table(title="Model Performance")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Training Accuracy", f"{results['train_accuracy']:.3f}")
    table.add_row("Test Accuracy", f"{results['test_accuracy']:.3f}")
    table.add_row("Total Samples", str(samples))
    table.add_row("Features", str(len(model.feature_names)))
    
    console.print(table)
    
    # Segment distribution
    segment_dist = data['segment'].value_counts()
    rprint("\n[bold cyan]📊 Segment Distribution:")
    for segment, count in segment_dist.items():
        percentage = (count / len(data)) * 100
        rprint(f"  {segment}: {count:,} ({percentage:.1f}%)")
    
    # Feature importance
    if hasattr(model.model, 'coef_'):
        import numpy as np
        import pandas as pd
        
        feature_importance = np.mean(np.abs(model.model.coef_), axis=0)
        feature_df = pd.DataFrame({
            'feature': model.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False).head(5)
        
        rprint("\n[bold cyan]🔍 Top 5 Features:")
        for _, row in feature_df.iterrows():
            rprint(f"  {row['feature']}: {row['importance']:.3f}")
    
    # Save model if requested
    if save_model:
        predictor = Predictor()
        predictor.save_model(
            save_model, model.model, model.scaler,
            model.feature_names, model.target_names
        )
        rprint(f"\n[green]Model saved to {save_model}")
    
    # Example predictions
    rprint("\n[bold cyan]🔮 Example Predictions:")
    test_customers = [
        {
            'name': 'High Value Customer',
            'age': 42, 'income': 150000, 'spending_score': 95,
            'annual_purchases': 35, 'years_as_customer': 5,
            'website_visits_per_month': 20, 'customer_service_calls': 0,
            'avg_order_value': 200, 'days_since_last_purchase': 7,
            'preferred_channel': 'Online', 'region': 'North'
        },
        {
            'name': 'At Risk Customer',
            'age': 38, 'income': 65000, 'spending_score': 60,
            'annual_purchases': 12, 'years_as_customer': 7,
            'website_visits_per_month': 2, 'customer_service_calls': 8,
            'avg_order_value': 85, 'days_since_last_purchase': 250,
            'preferred_channel': 'Mobile', 'region': 'West'
        }
    ]
    
    for customer in test_customers:
        name = customer.pop('name')
        segment, _ = model.predict_segment(customer)
        rprint(f"  {name}: [bold green]{segment}[/bold green]")


@main.command()
@click.option('--model', '-m', help='Path to trained model file')
@click.pass_context
def info(ctx, model: Optional[str]):
    """Display information about a trained model."""
    
    cfg = ctx.obj['config']
    
    if model:
        model_path = model
    else:
        model_path = cfg.get_model_path()
    
    if not Path(model_path).exists():
        rprint(f"[red]Error: Model file not found: {model_path}")
        return
    
    predictor = Predictor(model_path)
    feature_importance = predictor.get_feature_importance()
    
    # Model info table
    table = Table(title="Model Information")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Model Type", "Logistic Regression")
    table.add_row("Features", str(len(predictor.feature_names)))
    table.add_row("Target Classes", str(len(predictor.target_names)))
    table.add_row("Model Path", str(model_path))
    
    console.print(table)
    
    # Feature importance
    rprint("\n[bold cyan]Feature Importance:")
    for _, row in feature_importance.iterrows():
        rprint(f"  {row['feature']}: {row['importance']:.3f}")
    
    # Target classes
    rprint(f"\n[bold cyan]Target Classes: {', '.join(predictor.target_names)}")


if __name__ == '__main__':
    main()