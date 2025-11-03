"""
Main training script for Brain Stroke Classification
Run this file to train all models
"""

import torch
import numpy as np
import random
from model.conv_models import ConvNextModel, VisionTransformerModel, HybridModel
from train.trainer import BrainStrokeTrainer, prepare_dataloaders
from data_prrp.data_load import BrainDataset  # Import your dataset class
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Configuration
CONFIG = {
    'batch_size': 16,
    'num_workers': 4,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'val_split': 0.2,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'checkpoint_dir': 'checkpoints'
}

print(f"Using device: {CONFIG['device']}")

# Load dataset
print("Loading dataset...")
dataset = BrainDataset(transformes=True)
print(f"Total samples: {len(dataset)}")

# Prepare dataloaders
train_loader, val_loader = prepare_dataloaders(
    dataset,
    batch_size=CONFIG['batch_size'],
    val_split=CONFIG['val_split'],
    num_workers=CONFIG['num_workers']
)

print(f"Train samples: {len(train_loader.dataset)}")
print(f"Validation samples: {len(val_loader.dataset)}")

# Models to train
models_config = {
    'ConvNeXt_Tiny': ConvNextModel(num_classes=2, model_size='tiny', pretrained=True),
    'ConvNeXt_Small': ConvNextModel(num_classes=2, model_size='small', pretrained=True),
    'ViT_Small': VisionTransformerModel(num_classes=2, model_size='small', pretrained=True),
    'ViT_Base': VisionTransformerModel(num_classes=2, model_size='base', pretrained=True),
    'Hybrid': HybridModel(num_classes=2, pretrained=True)
}

# Training results storage
all_results = {}

# Train each model
for model_name, model in models_config.items():
    print(f"\n{'='*80}")
    print(f"Training {model_name}")
    print(f"{'='*80}")
    
    # Create trainer
    trainer = BrainStrokeTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=CONFIG['device'],
        lr=CONFIG['learning_rate'],
        num_epochs=CONFIG['num_epochs'],
        checkpoint_dir=CONFIG['checkpoint_dir'],
        model_name=model_name
    )
    
    # Train
    results = trainer.train()
    all_results[model_name] = results
    
    # Clear GPU memory
    del model, trainer
    torch.cuda.empty_cache()

# Print final comparison
print("\n" + "="*80)
print("FINAL RESULTS COMPARISON")
print("="*80)
print(f"{'Model':<20} {'Best Val Acc':<15} {'Best Epoch':<12}")
print("-"*80)

for model_name, results in all_results.items():
    print(f"{model_name:<20} {results['best_val_acc']:.4f}          {results['best_epoch']}")

# Find best model
best_model = max(all_results.items(), key=lambda x: x[1]['best_val_acc'])
print("\n" + "="*80)
print(f"🏆 BEST MODEL: {best_model[0]} with accuracy {best_model[1]['best_val_acc']:.4f}")
print("="*80)

# Plot training curves
def plot_training_curves(results_dict, save_path='training_curves.png'):
    """Plot training and validation curves for all models"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss curves
    ax = axes[0, 0]
    for model_name, results in results_dict.items():
        epochs = range(1, len(results['train_losses']) + 1)
        ax.plot(epochs, results['train_losses'], label=f"{model_name} (Train)", alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    for model_name, results in results_dict.items():
        epochs = range(1, len(results['val_losses']) + 1)
        ax.plot(epochs, results['val_losses'], label=model_name, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Validation Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax = axes[1, 0]
    for model_name, results in results_dict.items():
        epochs = range(1, len(results['train_accs']) + 1)
        ax.plot(epochs, results['train_accs'], label=f"{model_name} (Train)", alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Training Accuracy Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    for model_name, results in results_dict.items():
        epochs = range(1, len(results['val_accs']) + 1)
        ax.plot(epochs, results['val_accs'], label=model_name, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Validation Accuracy Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Training curves saved to {save_path}")
    plt.close()

# Generate plots
plot_training_curves(all_results)

print("\n✅ Training complete! Check the 'checkpoints' folder for saved models.")
print("📁 Best models are saved with '_best.pth' suffix")