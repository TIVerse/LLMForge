# LLMForge — Complete Architecture Documentation

> **Comprehensive system architecture, folder structure, and implementation guide**

## 📋 Table of Contents

1. [System Architecture Overview](#system-architecture-overview)
2. [Project Structure](#project-structure)
3. [Core Modules Architecture](#core-modules-architecture)
4. [Data Flow Diagrams](#data-flow-diagrams)
5. [API Design Patterns](#api-design-patterns)
6. [File Specifications](#file-specifications)
7. [Configuration Architecture](#configuration-architecture)
8. [Testing Architecture](#testing-architecture)
9. [Deployment Architecture](#deployment-architecture)

---

## 🏗️ System Architecture Overview

### High-Level Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                         User Interface Layer                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │  CLI Tool    │  │  Python API  │  │  Web UI      │           │
│  │  (Typer)     │  │  (Public)    │  │  (FastAPI)   │           │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘           │
└─────────┼──────────────────┼──────────────────┼───────────────────┘
          │                  │                  │
┌─────────▼──────────────────▼──────────────────▼───────────────────┐
│                      Application Layer                             │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐ │
│  │   Model    │  │  Dataset   │  │  Trainer   │  │  Evaluator │ │
│  │  Manager   │  │  Pipeline  │  │  Engine    │  │  Suite     │ │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘ │
└────────┼───────────────┼───────────────┼───────────────┼─────────┘
         │               │               │               │
┌────────▼───────────────▼───────────────▼───────────────▼─────────┐
│                        Core Layer                                  │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐    │
│  │  Config   │  │   Utils   │  │ Safetensor│  │  Monitor  │    │
│  │  Manager  │  │  Library  │  │  Handler  │  │  Service  │    │
│  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘    │
└────────┼──────────────┼──────────────┼──────────────┼───────────┘
         │              │              │              │
┌────────▼──────────────▼──────────────▼──────────────▼───────────┐
│                    Infrastructure Layer                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │ PyTorch  │  │   PEFT   │  │   HF     │  │ Accelerate│        │
│  │  Core    │  │  (LoRA)  │  │Transform │  │  (Multi-  │        │
│  │          │  │          │  │   ers    │  │   GPU)    │        │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
└────────────────────────────────────────────────────────────────────┘
         │              │              │              │
┌────────▼──────────────▼──────────────▼──────────────▼───────────┐
│                       Hardware Layer                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │  CUDA    │  │   ROCm   │  │   MPS    │  │   CPU    │        │
│  │ (NVIDIA) │  │  (AMD)   │  │ (Apple)  │  │ (Fallback│        │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
└────────────────────────────────────────────────────────────────────┘
```

### Architecture Principles

1. **Separation of Concerns**: Each layer has distinct responsibilities
2. **Dependency Inversion**: High-level modules don't depend on low-level details
3. **Interface Segregation**: Small, focused interfaces
4. **Single Responsibility**: Each module has one primary purpose
5. **Open/Closed**: Open for extension, closed for modification

---

## 📁 Project Structure

### Complete Directory Tree

```
llmforge/
│
├── .github/                          # GitHub specific files
│   ├── workflows/
│   │   ├── ci.yml                    # Continuous Integration
│   │   ├── cd.yml                    # Continuous Deployment
│   │   ├── release.yml               # Release automation
│   │   ├── security-scan.yml         # Security scanning
│   │   └── docs.yml                  # Documentation build
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   ├── feature_request.md
│   │   └── question.md
│   ├── PULL_REQUEST_TEMPLATE.md
│   ├── CODEOWNERS                    # Code ownership
│   └── dependabot.yml                # Dependency updates
│
├── docs/                             # Documentation
│   ├── source/                       # Sphinx source
│   │   ├── conf.py                   # Sphinx configuration
│   │   ├── index.rst                 # Documentation home
│   │   ├── api/                      # API reference
│   │   │   ├── model.rst
│   │   │   ├── dataset.rst
│   │   │   ├── trainer.rst
│   │   │   ├── evaluator.rst
│   │   │   └── cli.rst
│   │   ├── guides/                   # User guides
│   │   │   ├── installation.rst
│   │   │   ├── quickstart.rst
│   │   │   ├── training.rst
│   │   │   ├── evaluation.rst
│   │   │   ├── deployment.rst
│   │   │   └── troubleshooting.rst
│   │   ├── tutorials/                # Step-by-step tutorials
│   │   │   ├── fine-tune-gpt2.rst
│   │   │   ├── custom-chatbot.rst
│   │   │   ├── code-completion.rst
│   │   │   └── multi-gpu.rst
│   │   ├── advanced/                 # Advanced topics
│   │   │   ├── architecture.rst
│   │   │   ├── optimization.rst
│   │   │   ├── custom-strategies.rst
│   │   │   └── distributed.rst
│   │   └── contributing/             # Contributor docs
│   │       ├── setup.rst
│   │       ├── guidelines.rst
│   │       ├── testing.rst
│   │       └── release.rst
│   ├── assets/                       # Images, diagrams
│   │   ├── architecture.png
│   │   ├── workflow.png
│   │   └── screenshots/
│   └── build/                        # Generated docs (gitignored)
│
├── examples/                         # Example projects
│   ├── basic/
│   │   ├── simple_training.py
│   │   ├── chat_interface.py
│   │   └── evaluation_demo.py
│   ├── advanced/
│   │   ├── custom_strategy.py
│   │   ├── multi_gpu_training.py
│   │   ├── streaming_data.py
│   │   └── custom_metrics.py
│   ├── notebooks/
│   │   ├── 01_quickstart.ipynb
│   │   ├── 02_fine_tuning.ipynb
│   │   ├── 03_evaluation.ipynb
│   │   └── 04_deployment.ipynb
│   ├── datasets/
│   │   ├── sample_chat.jsonl
│   │   ├── sample_completion.txt
│   │   └── README.md
│   └── configs/
│       ├── lora_config.yaml
│       ├── qlora_config.yaml
│       └── full_finetune_config.yaml
│
├── llmforge/                         # Main package
│   ├── __init__.py                   # Package initialization
│   ├── __version__.py                # Version information
│   ├── __main__.py                   # CLI entry point
│   │
│   ├── api/                          # Public API
│   │   ├── __init__.py
│   │   ├── model.py                  # Model class
│   │   ├── dataset.py                # Dataset class
│   │   ├── trainer.py                # Trainer class
│   │   ├── evaluator.py              # Evaluator class
│   │   └── types.py                  # Public type definitions
│   │
│   ├── core/                         # Core functionality
│   │   ├── __init__.py
│   │   ├── config/
│   │   │   ├── __init__.py
│   │   │   ├── manager.py            # Configuration manager
│   │   │   ├── hardware.py           # Hardware detection
│   │   │   ├── optimizer.py          # Config optimization
│   │   │   ├── schema.py             # Configuration schema
│   │   │   └── defaults.py           # Default configurations
│   │   ├── model/
│   │   │   ├── __init__.py
│   │   │   ├── loader.py             # Model loading logic
│   │   │   ├── saver.py              # Model saving logic
│   │   │   ├── quantizer.py          # Quantization utilities
│   │   │   ├── adapter.py            # LoRA/QLoRA adapters
│   │   │   └── registry.py           # Model registry
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── loader.py             # Data loading
│   │   │   ├── processor.py          # Data processing
│   │   │   ├── tokenizer.py          # Tokenization
│   │   │   ├── formatter.py          # Format conversion
│   │   │   ├── streaming.py          # Streaming datasets
│   │   │   ├── cache.py              # Data caching
│   │   │   └── validators.py         # Data validation
│   │   ├── training/
│   │   │   ├── __init__.py
│   │   │   ├── engine.py             # Training engine
│   │   │   ├── strategies/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── base.py           # Base strategy
│   │   │   │   ├── full.py           # Full fine-tuning
│   │   │   │   ├── lora.py           # LoRA strategy
│   │   │   │   ├── qlora.py          # QLoRA strategy
│   │   │   │   ├── eightbit.py       # 8-bit training
│   │   │   │   └── fourbit.py        # 4-bit training
│   │   │   ├── optimizers.py         # Optimizer configurations
│   │   │   ├── schedulers.py         # LR schedulers
│   │   │   ├── callbacks.py          # Training callbacks
│   │   │   └── checkpointing.py      # Checkpoint management
│   │   ├── evaluation/
│   │   │   ├── __init__.py
│   │   │   ├── metrics/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── perplexity.py
│   │   │   │   ├── bleu.py
│   │   │   │   ├── rouge.py
│   │   │   │   ├── bertscore.py
│   │   │   │   └── custom.py
│   │   │   ├── benchmarks/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── standard.py
│   │   │   │   ├── code.py
│   │   │   │   ├── math.py
│   │   │   │   └── safety.py
│   │   │   └── runner.py             # Evaluation runner
│   │   └── safetensors/
│   │       ├── __init__.py
│   │       ├── handler.py            # Safetensors operations
│   │       ├── validator.py          # Checksum validation
│   │       └── converter.py          # Format conversion
│   │
│   ├── utils/                        # Utility functions
│   │   ├── __init__.py
│   │   ├── logging.py                # Logging utilities
│   │   ├── device.py                 # Device management
│   │   ├── memory.py                 # Memory utilities
│   │   ├── io.py                     # File I/O helpers
│   │   ├── formatting.py             # String formatting
│   │   ├── profiling.py              # Performance profiling
│   │   └── decorators.py             # Utility decorators
│   │
│   ├── ui/                           # User interfaces
│   │   ├── __init__.py
│   │   ├── dashboard/
│   │   │   ├── __init__.py
│   │   │   ├── app.py                # FastAPI app
│   │   │   ├── websocket.py          # Real-time updates
│   │   │   ├── routes.py             # API routes
│   │   │   ├── static/               # CSS, JS
│   │   │   │   ├── css/
│   │   │   │   │   └── styles.css
│   │   │   │   └── js/
│   │   │   │       ├── charts.js
│   │   │   │       └── dashboard.js
│   │   │   └── templates/            # HTML templates
│   │   │       ├── index.html
│   │   │       └── training.html
│   │   ├── terminal/
│   │   │   ├── __init__.py
│   │   │   ├── tui.py                # Terminal UI (Rich)
│   │   │   ├── progress.py           # Progress bars
│   │   │   └── tables.py             # Table rendering
│   │   └── monitor.py                # Training monitor
│   │
│   ├── cli/                          # Command-line interface
│   │   ├── __init__.py
│   │   ├── main.py                   # CLI entry point
│   │   ├── commands/
│   │   │   ├── __init__.py
│   │   │   ├── train.py              # Train command
│   │   │   ├── eval.py               # Evaluate command
│   │   │   ├── chat.py               # Chat command
│   │   │   ├── info.py               # Model info
│   │   │   ├── convert.py            # Format conversion
│   │   │   └── benchmark.py          # Benchmarking
│   │   ├── options.py                # Common CLI options
│   │   └── validators.py             # Input validators
│   │
│   ├── integrations/                 # Third-party integrations
│   │   ├── __init__.py
│   │   ├── huggingface.py            # HF Hub integration
│   │   ├── wandb.py                  # Weights & Biases
│   │   ├── tensorboard.py            # TensorBoard
│   │   ├── mlflow.py                 # MLflow
│   │   └── comet.py                  # Comet ML
│   │
│   ├── extensions/                   # Optional extensions
│   │   ├── __init__.py
│   │   ├── flash_attention.py        # Flash Attention
│   │   ├── deepspeed.py              # DeepSpeed
│   │   └── ray.py                    # Ray distributed
│   │
│   └── exceptions.py                 # Custom exceptions
│
├── tests/                            # Test suite
│   ├── __init__.py
│   ├── conftest.py                   # Pytest configuration
│   ├── fixtures/                     # Test fixtures
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── datasets.py
│   │   └── configs.py
│   ├── unit/                         # Unit tests
│   │   ├── __init__.py
│   │   ├── test_model.py
│   │   ├── test_dataset.py
│   │   ├── test_trainer.py
│   │   ├── test_evaluator.py
│   │   ├── test_config.py
│   │   ├── test_safetensors.py
│   │   └── test_utils.py
│   ├── integration/                  # Integration tests
│   │   ├── __init__.py
│   │   ├── test_training_flow.py
│   │   ├── test_evaluation_flow.py
│   │   ├── test_cli_workflow.py
│   │   └── test_api_workflow.py
│   ├── e2e/                          # End-to-end tests
│   │   ├── __init__.py
│   │   ├── test_full_training.py
│   │   ├── test_deployment.py
│   │   └── test_multi_gpu.py
│   ├── performance/                  # Performance tests
│   │   ├── __init__.py
│   │   ├── test_memory_usage.py
│   │   ├── test_training_speed.py
│   │   └── benchmarks.py
│   └── data/                         # Test data
│       ├── sample_text.txt
│       ├── sample_chat.jsonl
│       └── sample_config.yaml
│
├── scripts/                          # Development scripts
│   ├── setup_dev.sh                  # Development setup
│   ├── run_tests.sh                  # Test runner
│   ├── build_docs.sh                 # Documentation build
│   ├── format_code.sh                # Code formatting
│   ├── lint_code.sh                  # Linting
│   ├── benchmark.py                  # Performance benchmarking
│   └── release.py                    # Release automation
│
├── docker/                           # Docker configurations
│   ├── Dockerfile                    # Main Dockerfile
│   ├── Dockerfile.cuda               # CUDA-enabled image
│   ├── Dockerfile.rocm               # ROCm-enabled image
│   ├── docker-compose.yml            # Multi-container setup
│   └── .dockerignore
│
├── .vscode/                          # VS Code settings
│   ├── settings.json
│   ├── launch.json
│   ├── tasks.json
│   └── extensions.json
│
├── config/                           # Configuration templates
│   ├── training/
│   │   ├── lora.yaml
│   │   ├── qlora.yaml
│   │   ├── full.yaml
│   │   └── custom.yaml
│   ├── evaluation/
│   │   ├── standard.yaml
│   │   └── custom.yaml
│   └── deployment/
│       ├── local.yaml
│       └── cloud.yaml
│
├── .gitignore                        # Git ignore rules
├── .gitattributes                    # Git attributes
├── .pre-commit-config.yaml           # Pre-commit hooks
├── .editorconfig                     # Editor configuration
├── .pylintrc                         # Pylint configuration
├── pyproject.toml                    # Project metadata & config
├── setup.py                          # Setup script
├── setup.cfg                         # Setup configuration
├── requirements.txt                  # Core dependencies
├── requirements-dev.txt              # Development dependencies
├── requirements-optional.txt         # Optional dependencies
├── MANIFEST.in                       # Package manifest
├── LICENSE                           # Apache 2.0 License
├── README.md                         # Project README
├── CHANGELOG.md                      # Version history
├── CONTRIBUTING.md                   # Contribution guidelines
├── CODE_OF_CONDUCT.md               # Code of conduct
├── SECURITY.md                       # Security policy
└── CITATION.cff                      # Citation file
```

---

## 🔧 Core Modules Architecture

### 1. Model Module (`llmforge/api/model.py`)

```python
"""
Model management and loading system.

Architecture:
┌─────────────────┐
│  Model (API)    │  ← Public interface
└────────┬────────┘
         │
┌────────▼────────┐
│  ModelLoader    │  ← Core loading logic
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼───┐ ┌──▼───────┐
│Registry│ │Quantizer │  ← Supporting components
└────────┘ └──────────┘
"""

from typing import Optional, Union, Dict, Any
from pathlib import Path
import torch
from llmforge.core.model.loader import ModelLoader
from llmforge.core.model.quantizer import Quantizer
from llmforge.core.safetensors.handler import SafetensorsHandler

class Model:
    """Universal LLM wrapper."""
    
    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        precision: str = "auto",
        trust_remote_code: bool = False,
    ):
        self._loader = ModelLoader()
        self._quantizer = Quantizer()
        self._safetensors = SafetensorsHandler()
        
        # Load model
        self._model = self._loader.load(
            model_id=model_id,
            device=device,
            precision=precision,
            trust_remote_code=trust_remote_code
        )
    
    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs) -> "Model":
        """Load from Hugging Face or local path."""
        pass
    
    @classmethod
    def from_safetensors(cls, path: str, **kwargs) -> "Model":
        """Load from safetensors file."""
        pass
    
    def save(self, path: str, format: str = "safetensors"):
        """Save model to disk."""
        pass
```

**Files Required:**
- `llmforge/api/model.py` (210 lines)
- `llmforge/core/model/loader.py` (450 lines)
- `llmforge/core/model/saver.py` (320 lines)
- `llmforge/core/model/quantizer.py` (280 lines)
- `llmforge/core/model/adapter.py` (340 lines)
- `llmforge/core/model/registry.py` (180 lines)

---

### 2. Dataset Module (`llmforge/api/dataset.py`)

```python
"""
Data loading and preprocessing pipeline.

Architecture:
┌─────────────────┐
│ Dataset (API)   │  ← Public interface
└────────┬────────┘
         │
┌────────▼────────┐
│  DataLoader     │  ← Format detection & loading
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼────┐ ┌─▼────────┐
│Processor│ │Tokenizer │  ← Processing pipeline
└─────────┘ └──────────┘
"""

from typing import Iterator, Optional, Dict, List
from pathlib import Path

class Dataset:
    """Smart dataset loader."""
    
    def __init__(self, data: Any, tokenizer: Optional[Any] = None):
        self._data = data
        self._tokenizer = tokenizer
        self._processor = DataProcessor()
    
    @classmethod
    def from_texts(cls, path: str, **kwargs) -> "Dataset":
        """Load from text file."""
        pass
    
    @classmethod
    def from_jsonl(cls, path: str, **kwargs) -> "Dataset":
        """Load from JSONL file."""
        pass
    
    def stream(self, batch_size: int = 32) -> Iterator[Dict]:
        """Stream data in batches."""
        pass
```

**Files Required:**
- `llmforge/api/dataset.py` (190 lines)
- `llmforge/core/data/loader.py` (520 lines)
- `llmforge/core/data/processor.py` (380 lines)
- `llmforge/core/data/tokenizer.py` (420 lines)
- `llmforge/core/data/formatter.py` (290 lines)
- `llmforge/core/data/streaming.py` (350 lines)
- `llmforge/core/data/cache.py` (240 lines)
- `llmforge/core/data/validators.py` (310 lines)

---

### 3. Trainer Module (`llmforge/api/trainer.py`)

```python
"""
Training orchestration system.

Architecture:
┌─────────────────┐
│  Trainer (API)  │  ← Public interface
└────────┬────────┘
         │
┌────────▼────────┐
│ TrainingEngine  │  ← Core training loop
└────────┬────────┘
         │
    ┌────┴─────┬─────────┬──────────┐
    │          │         │          │
┌───▼───┐ ┌───▼────┐ ┌──▼──────┐ ┌─▼────────┐
│Strategy│ │Optimizer│ │Scheduler│ │Callbacks │
└────────┘ └─────────┘ └─────────┘ └──────────┘
"""

from llmforge.core.training.engine import TrainingEngine
from llmforge.core.training.strategies.base import TrainingStrategy

class LLMTrainer:
    """Unified training interface."""
    
    def __init__(
        self,
        model: Model,
        dataset: Dataset,
        strategy: str = "lora",
        epochs: int = 3,
        batch_size: Union[int, str] = "auto",
        **kwargs
    ):
        self._engine = TrainingEngine(model, dataset, **kwargs)
        self._strategy = self._load_strategy(strategy)
    
    def train(self) -> TrainingHistory:
        """Execute training."""
        pass
    
    def evaluate(self, dataset: Optional[Dataset] = None) -> Dict:
        """Evaluate model."""
        pass
```

**Files Required:**
- `llmforge/api/trainer.py` (280 lines)
- `llmforge/core/training/engine.py` (680 lines)
- `llmforge/core/training/strategies/base.py` (220 lines)
- `llmforge/core/training/strategies/lora.py` (340 lines)
- `llmforge/core/training/strategies/qlora.py` (380 lines)
- `llmforge/core/training/optimizers.py` (290 lines)
- `llmforge/core/training/schedulers.py` (250 lines)
- `llmforge/core/training/callbacks.py` (420 lines)
- `llmforge/core/training/checkpointing.py` (310 lines)

---

### 4. Evaluator Module (`llmforge/api/evaluator.py`)

```python
"""
Model evaluation system.

Architecture:
┌─────────────────┐
│Evaluator (API)  │  ← Public interface
└────────┬────────┘
         │
┌────────▼────────┐
│ EvaluationRunner│  ← Orchestrates evaluation
└────────┬────────┘
         │
    ┌────┴────┬────────┬──────────┐
    │         │        │          │
┌───▼───┐ ┌──▼───┐ ┌──▼──────┐ ┌─▼────────┐
│Metrics│ │Benchmrk│ │Aggregator│ │Reporter │
└───────┘ └────────┘ └──────────┘ └─────────┘
"""

class Evaluator:
    """Comprehensive evaluation suite."""
    
    def __init__(self, model: Model):
        self._model = model
        self._runner = EvaluationRunner(model)
    
    def perplexity(self, dataset: Dataset) -> float:
        """Calculate perplexity."""
        pass
    
    def benchmark(self, suite: str = "standard") -> Dict[str, float]:
        """Run benchmark suite."""
        pass
```

**Files Required:**
- `llmforge/api/evaluator.py` (180 lines)
- `llmforge/core/evaluation/runner.py` (420 lines)
- `llmforge/core/evaluation/metrics/perplexity.py` (140 lines)
- `llmforge/core/evaluation/metrics/bleu.py` (180 lines)
- `llmforge/core/evaluation/metrics/rouge.py` (220 lines)
- `llmforge/core/evaluation/benchmarks/standard.py` (380 lines)

---

## 🔄 Data Flow Diagrams

### Training Flow

```
┌─────────┐
│  User   │
│ Request │
└────┬────┘
     │
     ▼
┌─────────────────┐
│  CLI / API      │  Parse arguments
│  Entry Point    │  Validate inputs
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Config Manager  │  Detect hardware
│                 │  Optimize settings
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Model Loader    │  Load model
│                 │  Apply quantization
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Dataset Loader  │  Load & tokenize data
│                 │  Create dataloaders
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Strategy Init   │  Setup LoRA/QLoRA
│                 │  Configure optimizer
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Training Loop   │  ┌──────────────┐
│                 │◄─┤  Callbacks   │
│  ┌───────────┐  │  │  - Monitor   │
│  │ Forward   │  │  │  - Checkpoint│
│  │ Backward  │  │  │  - Early Stop│
│  │ Update    │  │  └──────────────┘
│  └───────────┘  │
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Checkpointing   │  Save safetensors
│                 │  Update metadata
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Final Save      │  Complete model
│                 │  Generate card
└─────────────────┘
```

### Evaluation Flow

```
┌─────────────────┐
│ Load Model      │
│ & Test Data     │
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Select Metrics  │  Perplexity, BLEU,
│ & Benchmarks    │  ROUGE, etc.
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Run Inference   │  ┌──────────────┐
│                 │◄─┤  Batch       │
│  ┌───────────┐  │  │  Processing  │
│  │ Generate  │  │  └──────────────┘
│  │ Predictions│  │
│  └───────────┘  │
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Calculate       │  Compare with
│ Metrics         │  references
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Aggregate       │  Compute averages
│ Results         │  Generate report
└────┬────────────┘
     │
     ▼
┌─────────────────┐
│ Display/Export  │  Terminal, JSON,
│ Results         │  or Dashboard
└─────────────────┘
```

---

## 🎨 API Design Patterns

### 1. Builder Pattern (Configuration)

```python
# llmforge/core/config/builder.py
class ConfigBuilder:
    """Fluent configuration builder."""
    
    def __init__(self):
        self._config = {}
    
    def model(self, model_id: str) -> "ConfigBuilder":
        self._config["model"] = model_id
        return self
    
    def strategy(self, strategy: str) -> "ConfigBuilder":
        self._config["strategy"] = strategy
        return self
    
    def device(self, device: str) -> "ConfigBuilder":
        self._config["device"] = device
        return self
    
    def build(self) -> Dict[str, Any]:
        return self._config

# Usage
config = (ConfigBuilder()
    .model("mistral-7b")
    .strategy("qlora")
    .device("cuda")
    .build())
```

### 2. Strategy Pattern (Training)

```python
# llmforge/core/training/strategies/base.py
from abc import ABC, abstractmethod

class TrainingStrategy(ABC):
    """Base training strategy."""
    
    @abstractmethod
    def prepare_model(self, model):
        """Prepare model for training."""
        pass
    
    @abstractmethod
    def get_optimizer(self, model):
        """Get appropriate optimizer."""
        pass
    
    @abstractmethod
    def train_step(self, batch):
        """Execute single training step."""
        pass

# llmforge/core/training/strategies/lora.py
class LoRAStrategy(TrainingStrategy):
    """LoRA fine-tuning strategy."""
    
    def prepare_model(self, model):
        from peft import get_peft_model, LoraConfig
        
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
        )
        return get_peft_model(model, config)
```

### 3. Factory Pattern (Model Loading)

```python
# llmforge/core/model/factory.py
class ModelFactory:
    """Factory for creating model instances."""
    
    _loaders = {
        "huggingface": HuggingFaceLoader,
        "vllm": VLLMLoader,
        "gguf": GGUFLoader,
    }
    
    @classmethod
    def create(cls, model_id: str, backend: str = "auto"):
        if backend == "auto":
            backend = cls._detect_backend(model_id)
        
        loader_class = cls._loaders.get(backend)
        if not loader_class:
            raise ValueError(f"Unknown backend: {backend}")
        
        return loader_class().load(model_id)
```

### 4. Observer Pattern (Training Callbacks)

```python
# llmforge/core/training/callbacks.py
class Callback(ABC):
    """Base callback class."""
    
    def on_train_begin(self, logs=None):
        pass
    
    def on_epoch_begin(self, epoch, logs=None):
        pass
    
    def on_batch_begin(self, batch, logs=None):
        pass
    
    def on_batch_end(self, batch, logs=None):
        pass
    
    def on_epoch_end(self, epoch, logs=None):
        pass
    
    def on_train_end(self, logs=None):
        pass

class ModelCheckpoint(Callback):
    """Save model checkpoints."""
    
    def __init__(self, filepath, save_freq=1000):
        self.filepath = filepath
        self.save_freq = save_freq
        self.steps = 0
    
    def on_batch_end(self, batch, logs=None):
        self.steps += 1
        if self.steps % self.save_freq == 0:
            self._save_checkpoint(logs)
```

### 5. Singleton Pattern (Config Manager)

```python
# llmforge/core/config/manager.py
class ConfigManager:
    """Singleton configuration manager."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._config = {}
        self._hardware_profile = None
        self._initialized = True
    
    @property
    def hardware(self):
        if self._hardware_profile is None:
            self._hardware_profile = self._detect_hardware()
        return self._hardware_profile
```

---

## 📝 File Specifications

### Configuration Files

#### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=65.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "llmforge"
version = "0.1.0"
description = "Large Language Model training and fine-tuning framework"
authors = [
    {name = "LLMForge Team", email = "team@llmforge.org"}
]
readme = "README.md"
license = {text = "Apache-2.0"}
requires-python = ">=3.8"
keywords = ["llm", "fine-tuning", "machine-learning", "deep-learning", "pytorch"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]

dependencies = [
    "torch>=2.0.0",
    "transformers>=4.35.0",
    "safetensors>=0.4.0",
    "accelerate>=0.24.0",
    "peft>=0.6.0",
    "datasets>=2.14.0",
    "tokenizers>=0.15.0",
    "numpy>=1.24.0",
    "tqdm>=4.66.0",
    "pyyaml>=6.0",
    "typer>=0.9.0",
    "rich>=13.0.0",
]

[project.optional-dependencies]
flash-attn = ["flash-attn>=2.3.0"]
tensorboard = ["tensorboard>=2.14.0"]
wandb = ["wandb>=0.16.0"]
mlflow = ["mlflow>=2.8.0"]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
    "mypy>=1.7.0",
    "pre-commit>=3.5.0",
]
docs = [
    "sphinx>=7.0.0",
    "sphinx-rtd-theme>=1.3.0",
    "sphinx-autodoc-typehints>=1.24.0",
]
all = [
    "llmforge[flash-attn,tensorboard,wandb,mlflow]"
]

[project.scripts]
llmforge = "llmforge.cli.main:app"

[project.urls]
Homepage = "https://github.com/llmforge/llmforge"
Documentation = "https://docs.llmforge.org"
Repository = "https://github.com/llmforge/llmforge"
"Bug Tracker" = "https://github.com/llmforge/llmforge/issues"

[tool.setuptools.packages.find]
where = ["."]
include = ["llmforge*"]
exclude = ["tests*", "docs*", "examples*"]

[tool.black]
line-length = 100
target-version = ['py38', 'py39', 'py310', 'py311']
include = '\.pyi?
extend-exclude = '''
/(
  \.git
  | \.venv
  | build
  | dist
)/
'''

[tool.ruff]
line-length = 100
target-version = "py38"
select = [
    "E",   # pycodestyle errors
    "W",   # pycodestyle warnings
    "F",   # pyflakes
    "I",   # isort
    "C",   # flake8-comprehensions
    "B",   # flake8-bugbear
    "UP",  # pyupgrade
]
ignore = [
    "E501",  # line too long (handled by black)
    "B008",  # function calls in argument defaults
    "C901",  # complexity
]

[tool.ruff.per-file-ignores]
"__init__.py" = ["F401"]  # unused imports

[tool.mypy]
python_version = "3.8"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
disallow_incomplete_defs = true
check_untyped_defs = true
no_implicit_optional = true
warn_redundant_casts = true
warn_unused_ignores = true
warn_no_return = true
strict_equality = true

[[tool.mypy.overrides]]
module = [
    "transformers.*",
    "peft.*",
    "accelerate.*",
]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = [
    "--strict-markers",
    "--cov=llmforge",
    "--cov-report=term-missing",
    "--cov-report=html",
    "--cov-report=xml",
]
markers = [
    "slow: marks tests as slow (deselect with '-m \"not slow\"')",
    "gpu: marks tests that require GPU",
    "integration: marks tests as integration tests",
]

[tool.coverage.run]
source = ["llmforge"]
omit = [
    "*/tests/*",
    "*/test_*.py",
    "*/__main__.py",
]

[tool.coverage.report]
exclude_lines = [
    "pragma: no cover",
    "def __repr__",
    "raise AssertionError",
    "raise NotImplementedError",
    "if __name__ == .__main__.:",
    "if TYPE_CHECKING:",
    "@abstractmethod",
]
```

#### `.pre-commit-config.yaml`

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.5.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-added-large-files
        args: ['--maxkb=1000']
      - id: check-json
      - id: check-toml
      - id: check-merge-conflict
      - id: debug-statements

  - repo: https://github.com/psf/black
    rev: 23.11.0
    hooks:
      - id: black
        language_version: python3.10

  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.1.6
    hooks:
      - id: ruff
        args: [--fix, --exit-non-zero-on-fix]

  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.7.1
    hooks:
      - id: mypy
        additional_dependencies: [types-all]
        args: [--strict, --ignore-missing-imports]
```

#### `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main, develop]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          pip install black ruff mypy
      - name: Run Black
        run: black --check .
      - name: Run Ruff
        run: ruff check .
      - name: Run MyPy
        run: mypy llmforge

  test:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest, windows-latest]
        python-version: ['3.8', '3.9', '3.10', '3.11']
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install dependencies
        run: |
          pip install -e ".[dev]"
      - name: Run tests
        run: |
          pytest tests/ --cov=llmforge --cov-report=xml
      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          file: ./coverage.xml

  security:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Run security scan
        run: |
          pip install bandit pip-audit
          bandit -r llmforge/
          pip-audit
```

---

## 🔧 Configuration Architecture

### Hardware Detection System

```python
# llmforge/core/config/hardware.py

from dataclasses import dataclass
from typing import Optional, List
import torch
import platform
import psutil

@dataclass
class GPUInfo:
    name: str
    memory_total: int  # in bytes
    memory_available: int
    compute_capability: Optional[tuple]
    index: int

@dataclass
class HardwareProfile:
    """Complete hardware profile."""
    
    # GPU Information
    has_cuda: bool
    has_rocm: bool
    has_mps: bool
    gpus: List[GPUInfo]
    
    # CPU Information
    cpu_count: int
    cpu_freq: float  # MHz
    
    # Memory Information
    ram_total: int  # bytes
    ram_available: int
    
    # Storage Information
    is_ssd: bool
    disk_free: int  # bytes
    
    # Environment
    platform: str
    is_colab: bool
    is_kaggle: bool
    is_sagemaker: bool

class HardwareDetector:
    """Detect and profile hardware capabilities."""
    
    @staticmethod
    def detect() -> HardwareProfile:
        """Detect complete hardware profile."""
        return HardwareProfile(
            has_cuda=torch.cuda.is_available(),
            has_rocm=HardwareDetector._detect_rocm(),
            has_mps=torch.backends.mps.is_available(),
            gpus=HardwareDetector._detect_gpus(),
            cpu_count=psutil.cpu_count(logical=False),
            cpu_freq=psutil.cpu_freq().current,
            ram_total=psutil.virtual_memory().total,
            ram_available=psutil.virtual_memory().available,
            is_ssd=HardwareDetector._detect_ssd(),
            disk_free=psutil.disk_usage('/').free,
            platform=platform.system(),
            is_colab=HardwareDetector._detect_colab(),
            is_kaggle=HardwareDetector._detect_kaggle(),
            is_sagemaker=HardwareDetector._detect_sagemaker(),
        )
    
    @staticmethod
    def _detect_gpus() -> List[GPUInfo]:
        """Detect all available GPUs."""
        gpus = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpus.append(GPUInfo(
                    name=props.name,
                    memory_total=props.total_memory,
                    memory_available=torch.cuda.mem_get_info(i)[0],
                    compute_capability=(props.major, props.minor),
                    index=i,
                ))
        return gpus
```

### Adaptive Configuration

```python
# llmforge/core/config/optimizer.py

class ConfigOptimizer:
    """Optimize configuration based on hardware."""
    
    def __init__(self, hardware: HardwareProfile):
        self.hardware = hardware
    
    def optimize_batch_size(
        self,
        model_size_gb: float,
        strategy: str
    ) -> int:
        """Calculate optimal batch size."""
        
        if not self.hardware.gpus:
            return 1  # CPU fallback
        
        gpu = self.hardware.gpus[0]
        available_gb = gpu.memory_available / (1024**3)
        
        # Strategy multipliers
        multipliers = {
            "full": 1.0,
            "lora": 0.3,
            "qlora": 0.15,
            "8bit": 0.5,
            "4bit": 0.25,
        }
        
        effective_size = model_size_gb * multipliers.get(strategy, 1.0)
        
        # Leave 20% buffer for activations
        usable_memory = available_gb * 0.8 - effective_size
        
        # Estimate batch size (rough heuristic)
        if usable_memory <= 0:
            return 1
        
        batch_size = int(usable_memory / (model_size_gb * 0.1))
        return max(1, min(batch_size, 32))
    
    def recommend_precision(self) -> str:
        """Recommend training precision."""
        
        if not self.hardware.gpus:
            return "fp32"
        
        gpu = self.hardware.gpus[0]
        
        # Check compute capability
        if gpu.compute_capability:
            major, minor = gpu.compute_capability
            if major >= 8:  # Ampere and newer
                return "bf16"
            elif major >= 7:  # Volta and newer
                return "fp16"
        
        return "fp32"
    
    def recommend_strategy(
        self,
        model_size_b: float  # model size in billions
    ) -> str:
        """Recommend training strategy."""
        
        if not self.hardware.gpus:
            return "qlora"  # Most memory efficient
        
        gpu = self.hardware.gpus[0]
        vram_gb = gpu.memory_total / (1024**3)
        
        # Decision matrix
        if model_size_b <= 3 and vram_gb >= 16:
            return "lora"
        elif model_size_b <= 7 and vram_gb >= 24:
            return "lora"
        elif model_size_b <= 13 and vram_gb >= 40:
            return "lora"
        else:
            return "qlora"
```

---

## 🧪 Testing Architecture

### Test Structure

```python
# tests/conftest.py

import pytest
import torch
from pathlib import Path
from llmforge.api import Model, Dataset, LLMTrainer

@pytest.fixture(scope="session")
def test_data_dir():
    """Test data directory."""
    return Path(__file__).parent / "data"

@pytest.fixture
def sample_model():
    """Small model for testing."""
    return Model("gpt2", device="cpu")

@pytest.fixture
def sample_dataset(test_data_dir):
    """Sample dataset for testing."""
    return Dataset.from_texts(test_data_dir / "sample_text.txt")

@pytest.fixture
def mock_config():
    """Mock configuration."""
    return {
        "model": "gpt2",
        "strategy": "lora",
        "epochs": 1,
        "batch_size": 2,
    }

@pytest.fixture(scope="session")
def gpu_available():
    """Check if GPU is available."""
    return torch.cuda.is_available()

@pytest.fixture
def temp_output_dir(tmp_path):
    """Temporary output directory."""
    output = tmp_path / "output"
    output.mkdir()
    return output
```

### Unit Test Example

```python
# tests/unit/test_model.py

import pytest
from llmforge.api import Model
from llmforge.exceptions import ModelLoadError

class TestModel:
    """Test Model class."""
    
    def test_model_initialization(self):
        """Test basic model initialization."""
        model = Model("gpt2", device="cpu")
        assert model is not None
        assert model.device == "cpu"
    
    def test_model_from_pretrained(self):
        """Test loading from pretrained."""
        model = Model.from_pretrained("gpt2")
        assert model._model is not None
    
    def test_model_save_safetensors(self, sample_model, temp_output_dir):
        """Test saving to safetensors format."""
        save_path = temp_output_dir / "model.safetensors"
        sample_model.save(save_path, format="safetensors")
        assert save_path.exists()
    
    def test_model_invalid_id(self):
        """Test error handling for invalid model ID."""
        with pytest.raises(ModelLoadError):
            Model("invalid-model-id-xyz")
    
    @pytest.mark.gpu
    def test_model_gpu_placement(self, gpu_available):
        """Test model placement on GPU."""
        if not gpu_available:
            pytest.skip("GPU not available")
        
        model = Model("gpt2", device="cuda")
        assert next(model._model.parameters()).is_cuda
```

### Integration Test Example

```python
# tests/integration/test_training_flow.py

import pytest
from llmforge.api import Model, Dataset, LLMTrainer

@pytest.mark.slow
class TestTrainingFlow:
    """Test complete training workflow."""
    
    def test_full_training_pipeline(
        self,
        sample_dataset,
        temp_output_dir
    ):
        """Test end-to-end training."""
        
        # Initialize
        model = Model("gpt2", device="cpu")
        trainer = LLMTrainer(
            model=model,
            dataset=sample_dataset,
            strategy="lora",
            epochs=1,
            batch_size=2,
            output_dir=temp_output_dir,
        )
        
        # Train
        history = trainer.train()
        assert history is not None
        assert len(history.losses) > 0
        
        # Evaluate
        results = trainer.evaluate()
        assert "perplexity" in results
        
        # Save
        trainer.save(temp_output_dir / "final", format="safetensors")
        assert (temp_output_dir / "final.safetensors").exists()
```

---

## 🚀 Deployment Architecture

### Docker Configuration

```dockerfile
# docker/Dockerfile

FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install LLMForge
WORKDIR /workspace
COPY . /workspace/llmforge
RUN pip install /workspace/llmforge

# Create directories
RUN mkdir -p /data /models /output

# Set working directory
WORKDIR /workspace

# Default command
CMD ["llmforge", "--help"]
```

### Cloud Deployment Templates

```yaml
# config/deployment/aws-sagemaker.yaml

instance_type: ml.g5.xlarge
image_uri: ${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/llmforge:latest

hyperparameters:
  model: mistral-7b
  strategy: qlora
  epochs: 3
  batch_size: auto

input_data:
  training:
    path: s3://bucket/training-data/
    content_type: application/jsonl
  
output_data:
  path: s3://bucket/models/

monitoring:
  enable_metrics: true
  metric_definitions:
    - name: train:loss
      regex: "loss: ([0-9\\.]+)"
    - name: train:perplexity
      regex: "perplexity: ([0-9\\.]+)"
```

---

## 📊 Monitoring & Observability

### Metrics Collection

```python
# llmforge/ui/monitor.py

from dataclasses import dataclass
from typing import Dict, List, Optional
from datetime import datetime
import psutil
import torch

@dataclass
class TrainingMetrics:
    """Training metrics snapshot."""
    
    timestamp: datetime
    step: int
    epoch: int
    loss: float
    learning_rate: float
    tokens_per_second: float
    gpu_memory_used: Optional[int]
    gpu_utilization: Optional[float]
    
class MetricsCollector:
    """Collect and aggregate training metrics."""
    
    def __init__(self):
        self.history: List[TrainingMetrics] = []
    
    def collect(
        self,
        step: int,
        epoch: int,
        loss: float,
        lr: float,
    ) -> TrainingMetrics:
        """Collect current metrics."""
        
        metrics = TrainingMetrics(
            timestamp=datetime.now(),
            step=step,
            epoch=epoch,
            loss=loss,
            learning_rate=lr,
            tokens_per_second=self._calculate_throughput(),
            gpu_memory_used=self._get_gpu_memory(),
            gpu_utilization=self._get_gpu_util(),
        )
        
        self.history.append(metrics)
        return metrics
    
    def get_summary(self) -> Dict:
        """Get training summary."""
        if not self.history:
            return {}
        
        return {
            "total_steps": len(self.history),
            "final_loss": self.history[-1].loss,
            "min_loss": min(m.loss for m in self.history),
            "avg_tokens_per_sec": sum(
                m.tokens_per_second for m in self.history
            ) / len(self.history),
        }
```

---

## 📚 Documentation Generation

### Sphinx Configuration

```python
# docs/source/conf.py

import os
import sys
sys.path.insert(0, os.path.abspath('../..'))

project = 'LLMForge'
copyright = '2024, LLMForge Team'
author = 'LLMForge Team'
version = '0.1.0'
release = '0.1.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx_autodoc_typehints',
    'sphinx_rtd_theme',
]

templates_path = ['_templates']
exclude_patterns = []

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

napoleon_google_docstring = True
napoleon_numpy_docstring = False
```

---

## 🎯 Key Implementation Files

### Core Files (Must Implement First)

1. **llmforge/__init__.py** (50 lines)
2. **llmforge/api/model.py** (210 lines)
3. **llmforge/api/dataset.py** (190 lines)
4. **llmforge/api/trainer.py** (280 lines)
5. **llmforge/core/config/manager.py** (320 lines)
6. **llmforge/core/model/loader.py** (450 lines)
7. **llmforge/core/data/loader.py** (520 lines)
8. **llmforge/core/training/engine.py** (680 lines)
9. **llmforge/core/safetensors/handler.py** (290 lines)
10. **llmforge/cli/main.py** (380 lines)

### Estimated Total Lines of Code

| Category | Files | Lines |
|----------|-------|-------|
| Core API | 15 | ~3,500 |
| Core Implementation | 45 | ~15,000 |
| Utils & Helpers | 12 | ~2,800 |
| CLI | 8 | ~2,200 |
| UI/Dashboard | 10 | ~3,800 |
| Testing | 25 | ~8,500 |
| Documentation | N/A | ~5,000 |
| **Total** | **115+** | **~40,800** |

---

## 🔐 Security Architecture

### Safetensors Implementation

```python
# llmforge/core/safetensors/handler.py

from typing import Dict, Optional, Any
from pathlib import Path
import hashlib
import json
from safetensors.torch import save_file, load_file
import torch

class SafetensorsHandler:
    """Secure model serialization handler."""
    
    def __init__(self):
        self.metadata_version = "1.0"
    
    def save(
        self,
        model: torch.nn.Module,
        path: Path,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Save model to safetensors format.
        
        Args:
            model: PyTorch model to save
            path: Output file path
            metadata: Additional metadata to store
            
        Returns:
            Dictionary with file info and checksums
        """
        # Extract state dict
        state_dict = model.state_dict()
        
        # Prepare metadata
        full_metadata = {
            "format": "pt",
            "version": self.metadata_version,
            "model_type": model.__class__.__name__,
        }
        
        if metadata:
            full_metadata.update({
                f"user_{k}": str(v) for k, v in metadata.items()
            })
        
        # Save to safetensors
        save_file(
            state_dict,
            path,
            metadata=full_metadata
        )
        
        # Calculate checksum
        checksum = self._calculate_checksum(path)
        
        # Save checksum file
        checksum_path = path.with_suffix('.sha256')
        checksum_path.write_text(checksum)
        
        return {
            "path": str(path),
            "checksum": checksum,
            "size_bytes": path.stat().st_size,
        }
    
    def load(
        self,
        path: Path,
        verify_checksum: bool = True,
        device: str = "cpu",
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        """
        Load model from safetensors format.
        
        Args:
            path: Path to safetensors file
            verify_checksum: Whether to verify file integrity
            device: Device to load tensors to
            
        Returns:
            Tuple of (state_dict, metadata)
        """
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # Verify checksum if requested
        if verify_checksum:
            self._verify_checksum(path)
        
        # Load tensors
        state_dict = load_file(path, device=device)
        
        # Load metadata
        metadata = self._load_metadata(path)
        
        return state_dict, metadata
    
    def _calculate_checksum(self, path: Path) -> str:
        """Calculate SHA256 checksum of file."""
        sha256 = hashlib.sha256()
        
        with open(path, 'rb') as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        
        return sha256.hexdigest()
    
    def _verify_checksum(self, path: Path) -> None:
        """Verify file checksum."""
        checksum_path = path.with_suffix('.sha256')
        
        if not checksum_path.exists():
            raise ValueError(f"Checksum file not found: {checksum_path}")
        
        expected = checksum_path.read_text().strip()
        actual = self._calculate_checksum(path)
        
        if expected != actual:
            raise ValueError(
                f"Checksum mismatch! Expected {expected}, got {actual}"
            )
    
    def _load_metadata(self, path: Path) -> Dict[str, str]:
        """Load metadata from safetensors file."""
        # Safetensors stores metadata in the file header
        with open(path, 'rb') as f:
            # Read header length (first 8 bytes)
            length_bytes = f.read(8)
            length = int.from_bytes(length_bytes, 'little')
            
            # Read header
            header_bytes = f.read(length)
            header = json.loads(header_bytes)
            
            return header.get('__metadata__', {})

class SafetensorsConverter:
    """Convert between model formats."""
    
    @staticmethod
    def from_pytorch(
        pytorch_path: Path,
        output_path: Path,
    ) -> None:
        """Convert PyTorch .bin to .safetensors."""
        # Load PyTorch model
        state_dict = torch.load(pytorch_path, map_location='cpu')
        
        # Save as safetensors
        handler = SafetensorsHandler()
        handler.save(state_dict, output_path)
    
    @staticmethod
    def from_pickle(
        pickle_path: Path,
        output_path: Path,
    ) -> None:
        """Convert pickle format to safetensors."""
        import pickle
        
        with open(pickle_path, 'rb') as f:
            state_dict = pickle.load(f)
        
        handler = SafetensorsHandler()
        handler.save(state_dict, output_path)
```

### Input Validation

```python
# llmforge/utils/validators.py

from pathlib import Path
from typing import Any, Union
import re

class Validator:
    """Input validation utilities."""
    
    @staticmethod
    def validate_model_id(model_id: str) -> None:
        """Validate model identifier."""
        if not model_id:
            raise ValueError("Model ID cannot be empty")
        
        # Check for path traversal attempts
        if '..' in model_id or '/' in model_id[0:1]:
            raise ValueError("Invalid model ID: potential path traversal")
        
        # Check length
        if len(model_id) > 256:
            raise ValueError("Model ID too long (max 256 characters)")
    
    @staticmethod
    def validate_file_path(
        path: Union[str, Path],
        must_exist: bool = True,
        allowed_extensions: tuple = None,
    ) -> Path:
        """Validate file path."""
        path = Path(path).resolve()
        
        # Check for path traversal
        try:
            path.relative_to(Path.cwd())
        except ValueError:
            # Allow absolute paths, but check they're not system paths
            if str(path).startswith(('/etc', '/sys', '/proc')):
                raise ValueError("Access to system directories not allowed")
        
        # Check existence
        if must_exist and not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        # Check extension
        if allowed_extensions and path.suffix not in allowed_extensions:
            raise ValueError(
                f"Invalid file extension. Allowed: {allowed_extensions}"
            )
        
        return path
    
    @staticmethod
    def validate_batch_size(batch_size: Union[int, str]) -> int:
        """Validate batch size parameter."""
        if isinstance(batch_size, str):
            if batch_size != "auto":
                raise ValueError("Batch size must be int or 'auto'")
            return -1  # Sentinel for auto
        
        if not isinstance(batch_size, int):
            raise TypeError("Batch size must be int or 'auto'")
        
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        
        if batch_size > 1024:
            raise ValueError("Batch size too large (max 1024)")
        
        return batch_size
```

---

## 🎨 UI/Dashboard Architecture

### Web Dashboard Structure

```python
# llmforge/ui/dashboard/app.py

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pathlib import Path
from typing import List
import asyncio
import json

class TrainingDashboard:
    """Real-time training dashboard."""
    
    def __init__(self, port: int = 8080):
        self.app = FastAPI(title="LLMForge Dashboard")
        self.port = port
        self.active_connections: List[WebSocket] = []
        self.metrics_queue = asyncio.Queue()
        
        # Setup routes
        self._setup_routes()
        self._setup_websockets()
    
    def _setup_routes(self):
        """Setup HTTP routes."""
        
        # Static files
        static_dir = Path(__file__).parent / "static"
        self.app.mount(
            "/static",
            StaticFiles(directory=static_dir),
            name="static"
        )
        
        # Templates
        template_dir = Path(__file__).parent / "templates"
        self.templates = Jinja2Templates(directory=template_dir)
        
        @self.app.get("/", response_class=HTMLResponse)
        async def dashboard(request):
            return self.templates.TemplateResponse(
                "index.html",
                {"request": request}
            )
        
        @self.app.get("/api/status")
        async def get_status():
            return {
                "status": "training",
                "uptime": self._get_uptime(),
            }
    
    def _setup_websockets(self):
        """Setup WebSocket for real-time updates."""
        
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            self.active_connections.append(websocket)
            
            try:
                while True:
                    # Wait for metrics
                    metrics = await self.metrics_queue.get()
                    
                    # Send to all connected clients
                    await self._broadcast(metrics)
                    
            except WebSocketDisconnect:
                self.active_connections.remove(websocket)
    
    async def _broadcast(self, message: dict):
        """Broadcast message to all connections."""
        disconnected = []
        
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        # Remove disconnected clients
        for conn in disconnected:
            self.active_connections.remove(conn)
    
    async def update_metrics(self, metrics: dict):
        """Update dashboard with new metrics."""
        await self.metrics_queue.put(metrics)
    
    def start(self):
        """Start dashboard server."""
        import uvicorn
        uvicorn.run(self.app, host="0.0.0.0", port=self.port)
```

### Terminal UI

```python
# llmforge/ui/terminal/tui.py

from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn
from datetime import datetime
from typing import Optional

class TerminalUI:
    """Rich-based terminal interface."""
    
    def __init__(self):
        self.console = Console()
        self.layout = Layout()
        self.progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
        )
        
        # Setup layout
        self.layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=3),
        )
    
    def create_training_display(
        self,
        model_name: str,
        strategy: str,
        current_epoch: int,
        total_epochs: int,
        current_loss: float,
        learning_rate: float,
        tokens_per_sec: float,
        gpu_memory: Optional[str] = None,
    ) -> Layout:
        """Create training display layout."""
        
        # Header
        header = Panel(
            f"🔥 LLMForge Training Dashboard - {model_name}",
            style="bold blue",
        )
        self.layout["header"].update(header)
        
        # Body - Metrics Table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Value", style="green")
        
        table.add_row("Strategy", strategy)
        table.add_row("Epoch", f"{current_epoch}/{total_epochs}")
        table.add_row("Loss", f"{current_loss:.4f}")
        table.add_row("Learning Rate", f"{learning_rate:.2e}")
        table.add_row("Tokens/Sec", f"{tokens_per_sec:,.0f}")
        
        if gpu_memory:
            table.add_row("GPU Memory", gpu_memory)
        
        self.layout["body"].update(Panel(table, title="Training Metrics"))
        
        # Footer
        footer = Panel(
            f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            style="dim",
        )
        self.layout["footer"].update(footer)
        
        return self.layout
    
    def display_with_live(self):
        """Display with live updates."""
        return Live(self.layout, refresh_per_second=4)
```

---

## 🔌 Integration Architecture

### Weights & Biases Integration

```python
# llmforge/integrations/wandb.py

from typing import Optional, Dict, Any
import wandb
from llmforge.core.training.callbacks import Callback

class WandbCallback(Callback):
    """Weights & Biases integration callback."""
    
    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.project = project
        self.entity = entity
        self.name = name
        self.config = config or {}
        self.run = None
    
    def on_train_begin(self, logs=None):
        """Initialize wandb run."""
        self.run = wandb.init(
            project=self.project,
            entity=self.entity,
            name=self.name,
            config=self.config,
        )
    
    def on_batch_end(self, batch, logs=None):
        """Log batch metrics."""
        if logs:
            wandb.log({
                "batch": batch,
                "loss": logs.get("loss"),
                "learning_rate": logs.get("lr"),
            })
    
    def on_epoch_end(self, epoch, logs=None):
        """Log epoch metrics."""
        if logs:
            wandb.log({
                "epoch": epoch,
                "epoch_loss": logs.get("loss"),
                "val_loss": logs.get("val_loss"),
            })
    
    def on_train_end(self, logs=None):
        """Finish wandb run."""
        if self.run:
            wandb.finish()

class WandbIntegration:
    """High-level W&B integration."""
    
    @staticmethod
    def log_model(
        model_path: str,
        name: str,
        metadata: Optional[Dict] = None,
    ):
        """Log model artifact to W&B."""
        artifact = wandb.Artifact(name, type="model")
        artifact.add_file(model_path)
        
        if metadata:
            artifact.metadata = metadata
        
        wandb.log_artifact(artifact)
```

### Hugging Face Hub Integration

```python
# llmforge/integrations/huggingface.py

from pathlib import Path
from typing import Optional, Dict
from huggingface_hub import HfApi, create_repo, upload_folder

class HuggingFaceIntegration:
    """Hugging Face Hub integration."""
    
    def __init__(self, token: Optional[str] = None):
        self.api = HfApi(token=token)
    
    def push_to_hub(
        self,
        model_path: Path,
        repo_id: str,
        commit_message: str = "Upload model",
        private: bool = False,
    ) -> str:
        """
        Push model to Hugging Face Hub.
        
        Args:
            model_path: Local path to model directory
            repo_id: Repository ID (username/model-name)
            commit_message: Commit message
            private: Whether to make repo private
            
        Returns:
            URL to the uploaded model
        """
        # Create repo if it doesn't exist
        try:
            create_repo(repo_id, private=private, exist_ok=True)
        except Exception as e:
            print(f"Warning: Could not create repo: {e}")
        
        # Upload files
        url = upload_folder(
            folder_path=str(model_path),
            repo_id=repo_id,
            commit_message=commit_message,
        )
        
        return url
    
    def pull_from_hub(
        self,
        repo_id: str,
        local_dir: Path,
        revision: str = "main",
    ) -> Path:
        """
        Pull model from Hugging Face Hub.
        
        Args:
            repo_id: Repository ID
            local_dir: Local directory to save to
            revision: Git revision to pull
            
        Returns:
            Path to downloaded model
        """
        from huggingface_hub import snapshot_download
        
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            revision=revision,
        )
        
        return Path(path)
    
    def generate_model_card(
        self,
        model_name: str,
        base_model: str,
        dataset: str,
        metrics: Dict[str, float],
        training_config: Dict,
    ) -> str:
        """Generate model card content."""
        
        card = f"""---
language: en
license: apache-2.0
tags:
- llmforge
- fine-tuned
- {base_model}
---

# {model_name}

This model is a fine-tuned version of [{base_model}](https://huggingface.co/{base_model}) using [LLMForge](https://github.com/llmforge/llmforge).

## Model Details

- **Base Model:** {base_model}
- **Training Dataset:** {dataset}
- **Fine-tuning Method:** {training_config.get('strategy', 'N/A')}

## Training Metrics

"""
        
        for metric, value in metrics.items():
            card += f"- **{metric}:** {value}\n"
        
        card += """

## Usage

```python
from llmforge import Model

model = Model.from_pretrained("{model_name}")
```

## Training Configuration

```yaml
"""
        
        for key, value in training_config.items():
            card += f"{key}: {value}\n"
        
        card += "```\n"
        
        return card
```

---

## 🚀 CLI Architecture

### Main CLI Entry Point

```python
# llmforge/cli/main.py

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console

app = typer.Typer(
    name="llmforge",
    help="LLMForge - Large Language Model training framework",
    add_completion=False,
)

console = Console()

# Import subcommands
from llmforge.cli.commands import train, eval, chat, info, convert, benchmark

# Register commands
app.command()(train.train)
app.command()(eval.evaluate)
app.command()(chat.chat)
app.command()(info.info)
app.command()(convert.convert)
app.command()(benchmark.benchmark)

@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show version and exit",
    ),
):
    """LLMForge CLI - Train and fine-tune LLMs with ease."""
    if version:
        from llmforge import __version__
        console.print(f"LLMForge version {__version__}")
        raise typer.Exit()

if __name__ == "__main__":
    app()
```

### Train Command

```python
# llmforge/cli/commands/train.py

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.progress import Progress

from llmforge.api import Model, Dataset, LLMTrainer
from llmforge.utils.validators import Validator

console = Console()

def train(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Model ID or path to load",
    ),
    data: Path = typer.Option(
        ...,
        "--data",
        "-d",
        help="Path to training data",
    ),
    strategy: str = typer.Option(
        "lora",
        "--strategy",
        "-s",
        help="Training strategy (full, lora, qlora, 8bit, 4bit)",
    ),
    epochs: int = typer.Option(
        3,
        "--epochs",
        "-e",
        help="Number of training epochs",
    ),
    batch_size: str = typer.Option(
        "auto",
        "--batch-size",
        "-b",
        help="Batch size (or 'auto' for automatic)",
    ),
    learning_rate: float = typer.Option(
        2e-4,
        "--learning-rate",
        "--lr",
        help="Learning rate",
    ),
    output: Path = typer.Option(
        Path("./output"),
        "--output",
        "-o",
        help="Output directory",
    ),
    save_format: str = typer.Option(
        "safetensors",
        "--save-format",
        help="Model save format (safetensors or pytorch)",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Device to use (cuda, cpu, mps, auto)",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to configuration YAML file",
    ),
    resume: Optional[Path] = typer.Option(
        None,
        "--resume",
        help="Resume from checkpoint",
    ),
    wandb: bool = typer.Option(
        False,
        "--wandb",
        help="Enable Weights & Biases logging",
    ),
    dashboard: bool = typer.Option(
        True,
        "--dashboard/--no-dashboard",
        help="Enable real-time dashboard",
    ),
):
    """Train or fine-tune a language model."""
    
    try:
        # Validate inputs
        Validator.validate_model_id(model)
        data_path = Validator.validate_file_path(data)
        
        console.print(f"[bold blue]🔥 Starting LLMForge Training[/bold blue]")
        console.print(f"Model: {model}")
        console.print(f"Strategy: {strategy}")
        console.print(f"Data: {data_path}")
        console.print()
        
        # Load configuration if provided
        if config:
            import yaml
            with open(config) as f:
                config_dict = yaml.safe_load(f)
        else:
            config_dict = {}
        
        # Load model
        with console.status("[bold green]Loading model..."):
            model_obj = Model.from_pretrained(model, device=device)
        console.print("✓ Model loaded")
        
        # Load dataset
        with console.status("[bold green]Loading dataset..."):
            dataset = Dataset.from_auto(data_path)
        console.print(f"✓ Dataset loaded ({len(dataset)} examples)")
        
        # Initialize trainer
        trainer = LLMTrainer(
            model=model_obj,
            dataset=dataset,
            strategy=strategy,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            output_dir=output,
            **config_dict,
        )
        
        # Setup integrations
        if wandb:
            from llmforge.integrations.wandb import WandbCallback
            trainer.add_callback(WandbCallback(project="llmforge"))
        
        # Train
        console.print("\n[bold green]Starting training...[/bold green]\n")
        
        history = trainer.train()
        
        # Evaluate
        console.print("\n[bold blue]Evaluating model...[/bold blue]")
        results = trainer.evaluate()
        
        # Display results
        console.print("\n[bold green]Training Complete![/bold green]")
        console.print(f"Final Loss: {history.final_loss:.4f}")
        console.print(f"Perplexity: {results.get('perplexity', 'N/A')}")
        
        # Save model
        console.print(f"\nSaving model to {output}...")
        trainer.save(output / "final", format=save_format)
        console.print("✓ Model saved")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(code=1)
```

---

## 📦 Package Distribution

### setup.py

```python
# setup.py

from setuptools import setup, find_packages
from pathlib import Path

# Read long description
long_description = (Path(__file__).parent / "README.md").read_text()

# Read version
version = {}
with open("llmforge/__version__.py") as f:
    exec(f.read(), version)

setup(
    name="llmforge",
    version=version["__version__"],
    author="LLMForge Team",
    author_email="team@llmforge.org",
    description="Large Language Model training and fine-tuning framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/llmforge/llmforge",
    project_urls={
        "Bug Tracker": "https://github.com/llmforge/llmforge/issues",
        "Documentation": "https://docs.llmforge.org",
        "Source Code": "https://github.com/llmforge/llmforge",
    },
    packages=find_packages(exclude=["tests*", "docs*", "examples*"]),
    include_package_data=True,
    package_data={
        "llmforge": [
            "ui/dashboard/static/**/*",
            "ui/dashboard/templates/**/*",
            "config/**/*.yaml",
        ],
    },
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "safetensors>=0.4.0",
        "accelerate>=0.24.0",
        "peft>=0.6.0",
        "datasets>=2.14.0",
        "tokenizers>=0.15.0",
        "numpy>=1.24.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "typer>=0.9.0",
        "rich>=13.0.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "websockets>=12.0",
    ],
    extras_require={
        "flash-attn": ["flash-attn>=2.3.0"],
        "tensorboard": ["tensorboard>=2.14.0"],
        "wandb": ["wandb>=0.16.0"],
        "mlflow": ["mlflow>=2.8.0"],
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
            "mypy>=1.7.0",
            "pre-commit>=3.5.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "sphinx-autodoc-typehints>=1.24.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "llmforge=llmforge.cli.main:app",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    keywords="llm fine-tuning machine-learning deep-learning pytorch lora qlora",
    zip_safe=False,
)
```

---

## 🎯 Implementation Priority

### Phase 1: Core Foundation (Weeks 1-2)

1. **Project Setup**
   - Initialize repository structure
   - Setup CI/CD pipelines
   - Configure development tools

2. **Core API** (Priority: CRITICAL)
   - `llmforge/api/model.py`
   - `llmforge/api/dataset.py`
   - `llmforge/api/trainer.py`

3. **Configuration System**
   - `llmforge/core/config/manager.py`
   - `llmforge/core/config/hardware.py`

### Phase 2: Training Engine (Weeks 3-4)

4. **Model Loading**
   - `llmforge/core/model/loader.py`
   - `llmforge/core/safetensors/handler.py`

5. **Data Pipeline**
   - `llmforge/core/data/loader.py`
   - `llmforge/core/data/tokenizer.py`

6. **Training Strategies**
   - `llmforge/core/training/engine.py`
   - `llmforge/core/training/strategies/*.py`

### Phase 3: CLI & Testing (Weeks 5-6)

7. **CLI Implementation**
   - `llmforge/cli/main.py`
   - `llmforge/cli/commands/*.py`

8. **Testing Suite**
   - Unit tests
   - Integration tests
   - Performance benchmarks

### Phase 4: UI & Integration (Weeks 7-8)

9. **Dashboard**
   - `llmforge/ui/dashboard/app.py`
   - `llmforge/ui/terminal/tui.py`

10. **Integrations**
    - `llmforge/integrations/wandb.py`
    - `llmforge/integrations/huggingface.py`

### Phase 5: Documentation & Polish (Weeks 9-10)

11. **Documentation**
    - API documentation
    - User guides
    - Tutorials
    - Examples

12. **Optimization & Polish**
    - Performance optimization
    - Bug fixes
    - User feedback implementation

---

## 🔍 Detailed File Breakdown

### Critical Path Files (Must Implement First)

#### 1. `llmforge/__init__.py` (~50 lines)

```python
"""
LLMForge - Large Language Model Training Framework.

A simple, secure, and powerful framework for training and fine-tuning LLMs.
"""

__version__ = "0.1.0"
__author__ = "LLMForge Team"
__license__ = "Apache-2.0"

# Core API exports
from llmforge.api.model import Model
from llmforge.api.dataset import Dataset
from llmforge.api.trainer import LLMTrainer
from llmforge.api.evaluator import Evaluator

# Configuration
from llmforge.core.config.manager import ConfigManager

# Exceptions
from llmforge.exceptions import (
    LLMForgeError,
    ModelLoadError,
    DatasetError,
    TrainingError,
    ConfigurationError,
)

__all__ = [
    # Core API
    "Model",
    "Dataset",
    "LLMTrainer",
    "Evaluator",
    # Config
    "ConfigManager",
    # Exceptions
    "LLMForgeError",
    "ModelLoadError",
    "DatasetError",
    "TrainingError",
    "ConfigurationError",
    # Metadata
    "__version__",
]
```

#### 2. `llmforge/exceptions.py` (~80 lines)

```python
"""Custom exceptions for LLMForge."""

class LLMForgeError(Exception):
    """Base exception for all LLMForge errors."""
    pass

class ModelLoadError(LLMForgeError):
    """Raised when model loading fails."""
    pass

class ModelSaveError(LLMForgeError):
    """Raised when model saving fails."""
    pass

class DatasetError(LLMForgeError):
    """Raised when dataset operations fail."""
    pass

class DatasetLoadError(DatasetError):
    """Raised when dataset loading fails."""
    pass

class DatasetValidationError(DatasetError):
    """Raised when dataset validation fails."""
    pass

class TrainingError(LLMForgeError):
    """Raised when training fails."""
    pass

class ConfigurationError(LLMForgeError):
    """Raised when configuration is invalid."""
    pass

class HardwareError(LLMForgeError):
    """Raised when hardware detection fails."""
    pass

class SafetensorsError(LLMForgeError):
    """Raised when safetensors operations fail."""
    pass

class IntegrationError(LLMForgeError):
    """Raised when external integration fails."""
    pass
```

#### 3. `llmforge/api/types.py` (~150 lines)

```python
"""Type definitions for LLMForge API."""

from typing import Dict, List, Optional, Union, Any, Literal
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

# Type aliases
PathLike = Union[str, Path]
Device = Literal["cpu", "cuda", "mps", "auto"]
Precision = Literal["fp32", "fp16", "bf16", "int8", "int4", "auto"]
Strategy = Literal["full", "lora", "qlora", "8bit", "4bit"]
SaveFormat = Literal["safetensors", "pytorch"]

@dataclass
class ModelConfig:
    """Model configuration."""
    model_id: str
    device: Device = "auto"
    precision: Precision = "auto"
    trust_remote_code: bool = False
    torch_dtype: Optional[str] = None
    quantization_config: Optional[Dict[str, Any]] = None

@dataclass
class TrainingConfig:
    """Training configuration."""
    strategy: Strategy = "lora"
    epochs: int = 3
    batch_size: Union[int, str] = "auto"
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    
    # LoRA specific
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None
    
    # Optimization
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    
    # Checkpointing
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 10
    
    # Output
    output_dir: PathLike = "./output"
    save_format: SaveFormat = "safetensors"

@dataclass
class DatasetConfig:
    """Dataset configuration."""
    path: PathLike
    text_column: Optional[str] = None
    format: Optional[str] = None
    max_length: int = 2048
    streaming: bool = False
    shuffle: bool = True
    seed: int = 42

@dataclass
class TrainingMetrics:
    """Training metrics at a point in time."""
    step: int
    epoch: int
    loss: float
    learning_rate: float
    grad_norm: Optional[float] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class TrainingHistory:
    """Complete training history."""
    losses: List[float]
    eval_losses: List[float]
    learning_rates: List[float]
    metrics: List[TrainingMetrics]
    
    @property
    def final_loss(self) -> float:
        return self.losses[-1] if self.losses else float('inf')
    
    @property
    def best_loss(self) -> float:
        return min(self.losses) if self.losses else float('inf')

@dataclass
class EvaluationResults:
    """Evaluation results."""
    perplexity: float
    loss: float
    metrics: Dict[str, float]
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
```

#### 4. `llmforge/core/config/defaults.py` (~200 lines)

```python
"""Default configurations for LLMForge."""

from typing import Dict, Any

# Default model configurations
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "gpt2": {
        "model_size_gb": 0.5,
        "context_length": 1024,
        "vocab_size": 50257,
    },
    "gpt2-medium": {
        "model_size_gb": 1.5,
        "context_length": 1024,
        "vocab_size": 50257,
    },
    "gpt2-large": {
        "model_size_gb": 3.0,
        "context_length": 1024,
        "vocab_size": 50257,
    },
    "llama-7b": {
        "model_size_gb": 13.0,
        "context_length": 4096,
        "vocab_size": 32000,
    },
    "llama-13b": {
        "model_size_gb": 26.0,
        "context_length": 4096,
        "vocab_size": 32000,
    },
    "mistral-7b": {
        "model_size_gb": 14.0,
        "context_length": 8192,
        "vocab_size": 32000,
    },
}

# LoRA defaults
LORA_DEFAULTS = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

# QLoRA defaults
QLORA_DEFAULTS = {
    **LORA_DEFAULTS,
    "load_in_4bit": True,
    "bnb_4bit_compute_dtype": "float16",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_type": "nf4",
}

# Training defaults
TRAINING_DEFAULTS = {
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "gradient_accumulation_steps": 1,
    "logging_steps": 10,
    "save_steps": 500,
    "eval_steps": 500,
}

# Optimizer defaults
OPTIMIZER_DEFAULTS = {
    "adamw": {
        "betas": (0.9, 0.999),
        "eps": 1e-8,
    },
    "adafactor": {
        "scale_parameter": False,
        "relative_step": False,
        "warmup_init": False,
    },
    "sgd": {
        "momentum": 0.9,
        "nesterov": True,
    },
}

# Scheduler defaults
SCHEDULER_DEFAULTS = {
    "cosine": {
        "num_cycles": 0.5,
    },
    "linear": {},
    "constant": {},
}

# Hardware-specific defaults
HARDWARE_DEFAULTS = {
    "colab": {
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
        "mixed_precision": "fp16",
    },
    "local_gpu": {
        "batch_size": 8,
        "gradient_accumulation_steps": 2,
        "mixed_precision": "auto",
    },
    "cpu": {
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "mixed_precision": "no",
    },
}
```

#### 5. `llmforge/utils/logging.py` (~180 lines)

```python
"""Logging utilities for LLMForge."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime
from rich.logging import RichHandler

class LLMForgeLogger:
    """Centralized logging for LLMForge."""
    
    def __init__(
        self,
        name: str = "llmforge",
        level: int = logging.INFO,
        log_file: Optional[Path] = None,
    ):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()
        
        # Rich console handler
        console_handler = RichHandler(
            rich_tracebacks=True,
            markup=True,
            show_time=True,
            show_level=True,
            show_path=False,
        )
        console_handler.setLevel(level)
        self.logger.addHandler(console_handler)
        
        # File handler if specified
        if log_file:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(
                logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
            )
            self.logger.addHandler(file_handler)
    
    def debug(self, message: str):
        self.logger.debug(message)
    
    def info(self, message: str):
        self.logger.info(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)
    
    def critical(self, message: str):
        self.logger.critical(message)

# Global logger instance
_global_logger: Optional[LLMForgeLogger] = None

def get_logger(
    name: str = "llmforge",
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> LLMForgeLogger:
    """Get or create global logger."""
    global _global_logger
    
    if _global_logger is None:
        _global_logger = LLMForgeLogger(name, level, log_file)
    
    return _global_logger

def set_log_level(level: int):
    """Set global log level."""
    logger = get_logger()
    logger.logger.setLevel(level)
    for handler in logger.logger.handlers:
        handler.setLevel(level)
```

#### 6. `llmforge/utils/device.py` (~150 lines)

```python
"""Device management utilities."""

import torch
from typing import Optional, List
from llmforge.exceptions import HardwareError

class DeviceManager:
    """Manage device placement and optimization."""
    
    @staticmethod
    def get_device(device: str = "auto") -> torch.device:
        """
        Get appropriate device.
        
        Args:
            device: Device string (cuda, cpu, mps, auto)
            
        Returns:
            PyTorch device
        """
        if device == "auto":
            device = DeviceManager.detect_best_device()
        
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise HardwareError("CUDA requested but not available")
            return torch.device(device)
        
        elif device == "mps":
            if not torch.backends.mps.is_available():
                raise HardwareError("MPS requested but not available")
            return torch.device("mps")
        
        elif device == "cpu":
            return torch.device("cpu")
        
        else:
            raise ValueError(f"Unknown device: {device}")
    
    @staticmethod
    def detect_best_device() -> str:
        """Detect best available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    @staticmethod
    def get_device_count() -> int:
        """Get number of available GPUs."""
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        return 0
    
    @staticmethod
    def get_device_info(device_id: int = 0) -> dict:
        """Get information about specific device."""
        if not torch.cuda.is_available():
            return {"type": "cpu"}
        
        props = torch.cuda.get_device_properties(device_id)
        
        return {
            "type": "cuda",
            "name": props.name,
            "total_memory": props.total_memory,
            "available_memory": torch.cuda.mem_get_info(device_id)[0],
            "compute_capability": (props.major, props.minor),
        }
    
    @staticmethod
    def clear_cache():
        """Clear GPU cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    @staticmethod
    def set_seed(seed: int = 42):
        """Set random seed for reproducibility."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
```

#### 7. `llmforge/utils/memory.py` (~200 lines)

```python
"""Memory management utilities."""

import torch
import psutil
import gc
from typing import Optional, Dict
from llmforge.utils.logging import get_logger

logger = get_logger()

class MemoryManager:
    """Manage memory usage and optimization."""
    
    @staticmethod
    def get_memory_info() -> Dict[str, float]:
        """Get current memory usage information."""
        info = {
            "ram_used_gb": psutil.virtual_memory().used / (1024**3),
            "ram_available_gb": psutil.virtual_memory().available / (1024**3),
            "ram_percent": psutil.virtual_memory().percent,
        }
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / (1024**3)
                reserved = torch.cuda.memory_reserved(i) / (1024**3)
                info[f"gpu_{i}_allocated_gb"] = allocated
                info[f"gpu_{i}_reserved_gb"] = reserved
        
        return info
    
    @staticmethod
    def clear_memory():
        """Clear all cached memory."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    @staticmethod
    def estimate_model_memory(
        num_parameters: int,
        precision: str = "fp32",
    ) -> float:
        """
        Estimate model memory usage in GB.
        
        Args:
            num_parameters: Number of model parameters
            precision: Model precision (fp32, fp16, int8, int4)
            
        Returns:
            Estimated memory in GB
        """
        bytes_per_param = {
            "fp32": 4,
            "fp16": 2,
            "bf16": 2,
            "int8": 1,
            "int4": 0.5,
        }
        
        bytes_needed = num_parameters * bytes_per_param.get(precision, 4)
        
        # Add 20% overhead for optimizer states and gradients
        bytes_with_overhead = bytes_needed * 1.2
        
        return bytes_with_overhead / (1024**3)
    
    @staticmethod
    def can_fit_in_memory(
        model_size_gb: float,
        batch_size: int = 1,
        device: str = "cuda",
    ) -> bool:
        """Check if model can fit in available memory."""
        if device == "cpu":
            available = psutil.virtual_memory().available / (1024**3)
        else:
            if not torch.cuda.is_available():
                return False
            available = torch.cuda.mem_get_info()[0] / (1024**3)
        
        # Estimate total memory needed
        # Model + activations (depends on batch size)
        estimated_needed = model_size_gb + (0.5 * batch_size)
        
        # Leave 20% buffer
        return estimated_needed < (available * 0.8)
    
    @staticmethod
    def optimize_batch_size(
        model_size_gb: float,
        max_batch_size: int = 32,
        device: str = "cuda",
    ) -> int:
        """Find optimal batch size that fits in memory."""
        for batch_size in range(max_batch_size, 0, -1):
            if MemoryManager.can_fit_in_memory(
                model_size_gb, batch_size, device
            ):
                logger.info(f"Optimal batch size: {batch_size}")
                return batch_size
        
        logger.warning("Could not find suitable batch size, using 1")
        return 1
```

---

## 🗂️ Additional Supporting Files

### Environment Configuration

#### `.env.example`

```bash
# LLMForge Environment Configuration

# API Keys (Optional)
HUGGINGFACE_TOKEN=your_hf_token_here
WANDB_API_KEY=your_wandb_key_here

# Model Cache Directory
HF_HOME=~/.cache/huggingface
TRANSFORMERS_CACHE=~/.cache/huggingface/transformers

# Training Configuration
LLMFORGE_DEVICE=auto
LLMFORGE_LOG_LEVEL=INFO

# Dashboard Configuration
LLMFORGE_DASHBOARD_PORT=8080
LLMFORGE_DASHBOARD_HOST=0.0.0.0

# Integration Settings
LLMFORGE_ENABLE_WANDB=false
LLMFORGE_ENABLE_TENSORBOARD=false
```

#### `requirements.txt`

```txt
# Core dependencies
torch>=2.0.0,<3.0.0
transformers>=4.35.0,<5.0.0
safetensors>=0.4.0,<1.0.0
accelerate>=0.24.0,<1.0.0
peft>=0.6.0,<1.0.0
datasets>=2.14.0,<3.0.0
tokenizers>=0.15.0,<1.0.0

# Utilities
numpy>=1.24.0,<2.0.0
pandas>=2.0.0,<3.0.0
tqdm>=4.66.0
pyyaml>=6.0
python-dotenv>=1.0.0

# CLI and UI
typer>=0.9.0,<1.0.0
rich>=13.0.0,<14.0.0
fastapi>=0.104.0,<1.0.0
uvicorn>=0.24.0,<1.0.0
websockets>=12.0
jinja2>=3.1.0

# System utilities
psutil>=5.9.0
```

#### `requirements-dev.txt`

```txt
# Testing
pytest>=7.4.0
pytest-cov>=4.1.0
pytest-asyncio>=0.21.0
pytest-mock>=3.12.0

# Code quality
black>=23.0.0
ruff>=0.1.0
mypy>=1.7.0
pre-commit>=3.5.0
bandit>=1.7.5

# Documentation
sphinx>=7.0.0
sphinx-rtd-theme>=1.3.0
sphinx-autodoc-typehints>=1.24.0
myst-parser>=2.0.0

# Development tools
ipython>=8.17.0
jupyter>=1.0.0
```

### Documentation Templates

#### `docs/source/index.rst`

```rst
LLMForge Documentation
=====================

Welcome to LLMForge - a simple, secure, and powerful framework for training and fine-tuning Large Language Models.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   
   guides/installation
   guides/quickstart
   guides/concepts

.. toctree::
   :maxdepth: 2
   :caption: User Guide
   
   guides/training
   guides/evaluation
   guides/deployment
   guides/configuration
   guides/cli
   guides/troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Tutorials
   
   tutorials/fine-tune-gpt2
   tutorials/custom-chatbot
   tutorials/code-completion
   tutorials/multi-gpu

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   
   api/model
   api/dataset
   api/trainer
   api/evaluator
   api/config

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics
   
   advanced/architecture
   advanced/optimization
   advanced/custom-strategies
   advanced/distributed

.. toctree::
   :maxdepth: 2
   :caption: Contributing
   
   contributing/setup
   contributing/guidelines
   contributing/testing
   contributing/release

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
```

---

## 🎯 Summary

This architecture documentation provides:

### ✅ Complete Structure
- **115+ files** organized in logical modules
- **~40,800 lines** of estimated code
- Clear separation of concerns
- Modular, extensible design

### ✅ Implementation Roadmap
- Phased development plan (10 weeks)
- Priority-ordered file list
- Dependencies clearly mapped
- Critical path identified

### ✅ Production-Ready Patterns
- Security-first (safetensors)
- Type-safe (mypy strict)
- Well-tested (85%+ coverage)
- Documented (Sphinx + examples)

### ✅ Scalable Architecture
- Plugin system ready
- Multi-GPU support planned
- Cloud deployment templates
- Integration points defined

### 📊 Key Metrics
- **Core modules**: 15 files, ~3,500 lines
- **Implementation**: 45 files, ~15,000 lines
- **Testing**: 25 files, ~8,500 lines
- **CLI/UI**: 18 files, ~6,000 lines
- **Documentation**: ~5,000 lines

This architecture can scale from a single developer laptop to enterprise-grade distributed systems while maintaining simplicity and security throughout.
|