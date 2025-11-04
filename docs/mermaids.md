# LLMForge — Complete Mermaid Diagrams

> **Visual architecture and workflow diagrams for the entire LLMForge project**

## 📋 Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Module Dependencies](#2-module-dependencies)
3. [Training Flow](#3-training-flow)
4. [Data Pipeline](#4-data-pipeline)
5. [Model Loading](#5-model-loading)
6. [Training Strategies](#6-training-strategies)
7. [Evaluation Pipeline](#7-evaluation-pipeline)
8. [CLI Command Flow](#8-cli-command-flow)
9. [Configuration System](#9-configuration-system)
10. [Safetensors Operations](#10-safetensors-operations)
11. [Dashboard Architecture](#11-dashboard-architecture)
12. [Integration Flows](#12-integration-flows)
13. [Class Hierarchies](#13-class-hierarchies)
14. [State Machines](#14-state-machines)
15. [Deployment Flow](#15-deployment-flow)

---

## 1. System Architecture

```mermaid
graph TB
    subgraph "User Interface Layer"
        CLI[CLI Tool<br/>Typer]
        API[Python API<br/>Public Interface]
        WEB[Web Dashboard<br/>FastAPI]
    end
    
    subgraph "Application Layer"
        MODEL[Model Manager]
        DATASET[Dataset Pipeline]
        TRAINER[Trainer Engine]
        EVALUATOR[Evaluator Suite]
    end
    
    subgraph "Core Layer"
        CONFIG[Config Manager]
        UTILS[Utils Library]
        SAFE[Safetensors Handler]
        MONITOR[Monitor Service]
    end
    
    subgraph "Infrastructure Layer"
        PYTORCH[PyTorch Core]
        PEFT[PEFT/LoRA]
        HF[HF Transformers]
        ACCEL[Accelerate]
    end
    
    subgraph "Hardware Layer"
        CUDA[CUDA/NVIDIA]
        ROCM[ROCm/AMD]
        MPS[MPS/Apple]
        CPU[CPU Fallback]
    end
    
    CLI --> MODEL
    CLI --> DATASET
    CLI --> TRAINER
    
    API --> MODEL
    API --> DATASET
    API --> TRAINER
    API --> EVALUATOR
    
    WEB --> TRAINER
    WEB --> MONITOR
    
    MODEL --> CONFIG
    MODEL --> SAFE
    DATASET --> UTILS
    TRAINER --> CONFIG
    TRAINER --> MONITOR
    
    MODEL --> PYTORCH
    MODEL --> HF
    TRAINER --> PEFT
    TRAINER --> ACCEL
    
    PYTORCH --> CUDA
    PYTORCH --> ROCM
    PYTORCH --> MPS
    PYTORCH --> CPU
    
    style CLI fill:#4A90E2
    style API fill:#4A90E2
    style WEB fill:#4A90E2
    style TRAINER fill:#F5A623
    style SAFE fill:#7ED321
```

---

## 2. Module Dependencies

```mermaid
graph LR
    subgraph "Public API"
        API_MODEL[api/model.py]
        API_DATASET[api/dataset.py]
        API_TRAINER[api/trainer.py]
        API_EVAL[api/evaluator.py]
    end
    
    subgraph "Core Implementation"
        CORE_MODEL[core/model/loader.py]
        CORE_DATA[core/data/loader.py]
        CORE_TRAIN[core/training/engine.py]
        CORE_EVAL[core/evaluation/runner.py]
        CORE_CONFIG[core/config/manager.py]
        CORE_SAFE[core/safetensors/handler.py]
    end
    
    subgraph "Strategies"
        STRAT_LORA[strategies/lora.py]
        STRAT_QLORA[strategies/qlora.py]
        STRAT_FULL[strategies/full.py]
    end
    
    subgraph "Utilities"
        UTIL_DEVICE[utils/device.py]
        UTIL_MEMORY[utils/memory.py]
        UTIL_LOG[utils/logging.py]
    end
    
    API_MODEL --> CORE_MODEL
    API_MODEL --> CORE_SAFE
    API_MODEL --> CORE_CONFIG
    
    API_DATASET --> CORE_DATA
    API_DATASET --> UTIL_LOG
    
    API_TRAINER --> CORE_TRAIN
    API_TRAINER --> CORE_CONFIG
    API_TRAINER --> STRAT_LORA
    API_TRAINER --> STRAT_QLORA
    API_TRAINER --> STRAT_FULL
    
    API_EVAL --> CORE_EVAL
    
    CORE_TRAIN --> UTIL_DEVICE
    CORE_TRAIN --> UTIL_MEMORY
    
    CORE_MODEL --> UTIL_DEVICE
    CORE_CONFIG --> UTIL_DEVICE
    CORE_CONFIG --> UTIL_MEMORY
    
    style API_MODEL fill:#4A90E2
    style API_DATASET fill:#4A90E2
    style API_TRAINER fill:#4A90E2
    style API_EVAL fill:#4A90E2
```

---

## 3. Training Flow

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant Trainer
    participant Config
    participant Model
    participant Dataset
    participant Strategy
    participant Engine
    participant Monitor
    
    User->>CLI: llmforge train --model gpt2
    CLI->>Config: Detect hardware
    Config-->>CLI: Hardware profile
    
    CLI->>Model: Load model
    Model->>Model: Download/cache
    Model-->>CLI: Model loaded
    
    CLI->>Dataset: Load dataset
    Dataset->>Dataset: Tokenize & prepare
    Dataset-->>CLI: Dataset ready
    
    CLI->>Trainer: Initialize trainer
    Trainer->>Config: Optimize config
    Config-->>Trainer: Optimized settings
    
    Trainer->>Strategy: Setup LoRA/QLoRA
    Strategy-->>Trainer: Strategy ready
    
    Trainer->>Engine: Start training
    
    loop Each Epoch
        loop Each Batch
            Engine->>Engine: Forward pass
            Engine->>Engine: Backward pass
            Engine->>Engine: Update weights
            Engine->>Monitor: Log metrics
            Monitor-->>User: Display progress
        end
        Engine->>Engine: Evaluate
    end
    
    Engine-->>Trainer: Training complete
    Trainer->>Model: Save model
    Model->>Model: Convert to safetensors
    Model-->>User: Model saved
```

---

## 4. Data Pipeline

```mermaid
flowchart TD
    START([User provides data file]) --> DETECT{Detect format}
    
    DETECT -->|.txt| TEXT[Text Loader]
    DETECT -->|.jsonl| JSONL[JSONL Loader]
    DETECT -->|.csv| CSV[CSV Loader]
    DETECT -->|.parquet| PARQUET[Parquet Loader]
    
    TEXT --> VALIDATE[Validate Data]
    JSONL --> VALIDATE
    CSV --> VALIDATE
    PARQUET --> VALIDATE
    
    VALIDATE --> CHECK{Valid?}
    CHECK -->|No| ERROR([Raise DatasetError])
    CHECK -->|Yes| TOKENIZE[Tokenize Text]
    
    TOKENIZE --> CACHE{Cache enabled?}
    CACHE -->|Yes| SAVE_CACHE[Save to cache]
    CACHE -->|No| PREPARE
    SAVE_CACHE --> PREPARE[Prepare Batches]
    
    PREPARE --> STREAM{Streaming mode?}
    STREAM -->|Yes| STREAM_DATA[Stream Iterator]
    STREAM -->|No| LOAD_MEM[Load to Memory]
    
    STREAM_DATA --> READY([Dataset Ready])
    LOAD_MEM --> READY
    
    style START fill:#4A90E2
    style READY fill:#7ED321
    style ERROR fill:#D0021B
```

---

## 5. Model Loading

```mermaid
flowchart TD
    START([Load Model Request]) --> CHECK_CACHE{Model in cache?}
    
    CHECK_CACHE -->|Yes| LOAD_CACHE[Load from cache]
    CHECK_CACHE -->|No| DOWNLOAD[Download from Hub]
    
    DOWNLOAD --> SAVE_CACHE[Save to cache]
    SAVE_CACHE --> LOAD_CACHE
    
    LOAD_CACHE --> FORMAT{Format?}
    
    FORMAT -->|safetensors| LOAD_SAFE[Load Safetensors]
    FORMAT -->|pytorch| LOAD_PT[Load PyTorch]
    FORMAT -->|gguf| LOAD_GGUF[Load GGUF]
    
    LOAD_SAFE --> VERIFY{Verify checksum?}
    VERIFY -->|Yes| CHECK_SUM[Validate SHA256]
    VERIFY -->|No| QUANT
    CHECK_SUM --> VALID{Valid?}
    VALID -->|No| ERROR([Raise SafetensorsError])
    VALID -->|Yes| QUANT
    
    LOAD_PT --> QUANT
    LOAD_GGUF --> QUANT
    
    QUANT{Quantization?} -->|4-bit| QUANT_4BIT[Apply 4-bit]
    QUANT -->|8-bit| QUANT_8BIT[Apply 8-bit]
    QUANT -->|None| DEVICE
    
    QUANT_4BIT --> DEVICE
    QUANT_8BIT --> DEVICE
    
    DEVICE[Place on Device] --> READY([Model Ready])
    
    style START fill:#4A90E2
    style READY fill:#7ED321
    style ERROR fill:#D0021B
```

---

## 6. Training Strategies

```mermaid
graph TB
    subgraph "Strategy Selection"
        INPUT[User Config] --> DETECT{Detect Strategy}
    end
    
    subgraph "Full Fine-tuning"
        DETECT -->|strategy=full| FULL[FullStrategy]
        FULL --> FULL_OPT[Standard Optimizer]
        FULL --> FULL_GRAD[Full Gradients]
        FULL_OPT --> FULL_TRAIN[Train All Params]
        FULL_GRAD --> FULL_TRAIN
    end
    
    subgraph "LoRA"
        DETECT -->|strategy=lora| LORA[LoRAStrategy]
        LORA --> LORA_CONFIG[LoRA Config<br/>r=16, alpha=32]
        LORA_CONFIG --> LORA_ADAPT[Add Adapters]
        LORA_ADAPT --> LORA_FREEZE[Freeze Base]
        LORA_FREEZE --> LORA_TRAIN[Train Adapters Only]
    end
    
    subgraph "QLoRA"
        DETECT -->|strategy=qlora| QLORA[QLoRAStrategy]
        QLORA --> QLORA_QUANT[Quantize to 4-bit]
        QLORA_QUANT --> QLORA_CONFIG[LoRA Config]
        QLORA_CONFIG --> QLORA_ADAPT[Add Adapters]
        QLORA_ADAPT --> QLORA_TRAIN[Train in 4-bit]
    end
    
    subgraph "8-bit Training"
        DETECT -->|strategy=8bit| BIT8[8BitStrategy]
        BIT8 --> BIT8_QUANT[Quantize to 8-bit]
        BIT8_QUANT --> BIT8_OPT[8-bit Optimizer]
        BIT8_OPT --> BIT8_TRAIN[Train in 8-bit]
    end
    
    FULL_TRAIN --> OUTPUT[Training Loop]
    LORA_TRAIN --> OUTPUT
    QLORA_TRAIN --> OUTPUT
    BIT8_TRAIN --> OUTPUT
    
    style FULL fill:#FF6B6B
    style LORA fill:#4ECDC4
    style QLORA fill:#95E1D3
    style BIT8 fill:#F38181
```

---

## 7. Evaluation Pipeline

```mermaid
flowchart LR
    START([Start Evaluation]) --> LOAD_MODEL[Load Model]
    LOAD_MODEL --> LOAD_DATA[Load Test Data]
    
    LOAD_DATA --> SELECT{Select Metrics}
    
    SELECT -->|Perplexity| PERP[Calculate<br/>Perplexity]
    SELECT -->|BLEU| BLEU[Calculate<br/>BLEU Score]
    SELECT -->|ROUGE| ROUGE[Calculate<br/>ROUGE Scores]
    SELECT -->|BERTScore| BERT[Calculate<br/>BERTScore]
    SELECT -->|Custom| CUSTOM[Custom<br/>Metrics]
    
    PERP --> AGG[Aggregate Results]
    BLEU --> AGG
    ROUGE --> AGG
    BERT --> AGG
    CUSTOM --> AGG
    
    AGG --> BENCH{Run Benchmark?}
    BENCH -->|Yes| BENCHMARK[Execute<br/>Benchmark Suite]
    BENCH -->|No| REPORT
    
    BENCHMARK --> REPORT[Generate Report]
    REPORT --> EXPORT{Export Format}
    
    EXPORT -->|JSON| JSON_OUT[JSON File]
    EXPORT -->|Terminal| TERM_OUT[Terminal Display]
    EXPORT -->|Dashboard| DASH_OUT[Web Dashboard]
    
    JSON_OUT --> END([Complete])
    TERM_OUT --> END
    DASH_OUT --> END
    
    style START fill:#4A90E2
    style END fill:#7ED321
```

---

## 8. CLI Command Flow

```mermaid
stateDiagram-v2
    [*] --> ParseCommand: User runs CLI
    
    ParseCommand --> TrainCommand: llmforge train
    ParseCommand --> EvalCommand: llmforge eval
    ParseCommand --> ChatCommand: llmforge chat
    ParseCommand --> InfoCommand: llmforge info
    ParseCommand --> ConvertCommand: llmforge convert
    ParseCommand --> BenchmarkCommand: llmforge benchmark
    
    TrainCommand --> ValidateArgs: Validate arguments
    EvalCommand --> ValidateArgs
    ChatCommand --> ValidateArgs
    InfoCommand --> ValidateArgs
    ConvertCommand --> ValidateArgs
    BenchmarkCommand --> ValidateArgs
    
    ValidateArgs --> LoadConfig: Load config file
    LoadConfig --> ExecuteCommand: Execute command logic
    
    ExecuteCommand --> DisplayResults: Show results
    DisplayResults --> [*]
    
    ValidateArgs --> Error: Invalid arguments
    Error --> [*]
```

---

## 9. Configuration System

```mermaid
graph TD
    subgraph "Configuration Sources"
        USER_CLI[CLI Arguments] 
        USER_FILE[Config File YAML]
        USER_ENV[Environment Vars]
        DEFAULTS[Default Values]
    end
    
    subgraph "Configuration Manager"
        MERGE[Merge Configurations]
        PRIORITY{Priority Order}
    end
    
    subgraph "Hardware Detection"
        HW_DETECT[Detect Hardware]
        GPU_CHECK[Check GPU]
        MEM_CHECK[Check Memory]
        CPU_CHECK[Check CPU]
    end
    
    subgraph "Optimization"
        OPT_BATCH[Optimize Batch Size]
        OPT_PREC[Select Precision]
        OPT_STRAT[Recommend Strategy]
    end
    
    subgraph "Final Config"
        VALIDATE[Validate Config]
        CONFIG_OBJ[ConfigObject]
    end
    
    USER_CLI --> PRIORITY
    USER_FILE --> PRIORITY
    USER_ENV --> PRIORITY
    DEFAULTS --> PRIORITY
    
    PRIORITY -->|CLI > File > Env > Default| MERGE
    
    MERGE --> HW_DETECT
    
    HW_DETECT --> GPU_CHECK
    HW_DETECT --> MEM_CHECK
    HW_DETECT --> CPU_CHECK
    
    GPU_CHECK --> OPT_BATCH
    MEM_CHECK --> OPT_BATCH
    CPU_CHECK --> OPT_PREC
    
    OPT_BATCH --> OPT_STRAT
    OPT_PREC --> OPT_STRAT
    
    OPT_STRAT --> VALIDATE
    VALIDATE --> CONFIG_OBJ
    
    style CONFIG_OBJ fill:#7ED321
    style USER_CLI fill:#4A90E2
```

---

## 10. Safetensors Operations

```mermaid
sequenceDiagram
    participant User
    participant Handler as SafetensorsHandler
    participant File as File System
    participant Validator
    participant Checksum
    
    Note over User,Checksum: Save Operation
    
    User->>Handler: save(model, path)
    Handler->>Handler: Extract state_dict
    Handler->>Handler: Prepare metadata
    Handler->>File: Write safetensors
    File-->>Handler: File written
    Handler->>Checksum: Calculate SHA256
    Checksum-->>Handler: Checksum hash
    Handler->>File: Write .sha256 file
    Handler-->>User: Success + checksum
    
    Note over User,Checksum: Load Operation
    
    User->>Handler: load(path, verify=True)
    Handler->>File: Check file exists
    File-->>Handler: File found
    Handler->>Checksum: Read .sha256 file
    Checksum-->>Handler: Expected hash
    Handler->>Checksum: Calculate file hash
    Checksum-->>Handler: Actual hash
    Handler->>Validator: Compare hashes
    
    alt Hashes match
        Validator-->>Handler: Valid
        Handler->>File: Load tensors
        File-->>Handler: State dict
        Handler-->>User: Model loaded
    else Hashes don't match
        Validator-->>Handler: Invalid
        Handler-->>User: SafetensorsError
    end
```

---

## 11. Dashboard Architecture

```mermaid
graph TB
    subgraph "Frontend"
        BROWSER[Web Browser]
        HTML[HTML Template]
        JS[JavaScript Charts]
        CSS[CSS Styles]
    end
    
    subgraph "Backend"
        FASTAPI[FastAPI Server]
        WS[WebSocket Handler]
        ROUTES[HTTP Routes]
        STATIC[Static Files]
    end
    
    subgraph "Data Flow"
        QUEUE[Metrics Queue]
        COLLECTOR[Metrics Collector]
        TRAINER[Training Engine]
    end
    
    subgraph "Real-time Updates"
        BROADCAST[Broadcast Service]
        CONNECTIONS[Active Connections]
    end
    
    BROWSER -->|HTTP GET| FASTAPI
    FASTAPI --> ROUTES
    ROUTES --> HTML
    ROUTES --> STATIC
    
    BROWSER <-->|WebSocket| WS
    
    TRAINER --> COLLECTOR
    COLLECTOR --> QUEUE
    QUEUE --> WS
    WS --> BROADCAST
    BROADCAST --> CONNECTIONS
    CONNECTIONS --> BROWSER
    
    HTML --> JS
    HTML --> CSS
    
    style BROWSER fill:#4A90E2
    style FASTAPI fill:#F5A623
    style TRAINER fill:#7ED321
```

---

## 12. Integration Flows

### Weights & Biases Integration

```mermaid
sequenceDiagram
    participant Trainer
    participant Callback as WandbCallback
    participant WandB as W&B API
    participant Dashboard as W&B Dashboard
    
    Trainer->>Callback: on_train_begin()
    Callback->>WandB: wandb.init(project, config)
    WandB-->>Callback: run initialized
    
    loop Each Batch
        Trainer->>Callback: on_batch_end(logs)
        Callback->>WandB: log({loss, lr, step})
        WandB-->>Dashboard: Update metrics
    end
    
    loop Each Epoch
        Trainer->>Callback: on_epoch_end(logs)
        Callback->>WandB: log({epoch_loss, val_loss})
        WandB-->>Dashboard: Update epoch metrics
    end
    
    Trainer->>Callback: on_train_end()
    Callback->>WandB: log_artifact(model)
    Callback->>WandB: wandb.finish()
    WandB-->>Dashboard: Training complete
```

### Hugging Face Hub Integration

```mermaid
flowchart TD
    START([Push to Hub]) --> AUTH{Authenticated?}
    
    AUTH -->|No| LOGIN[Login with token]
    AUTH -->|Yes| CHECK_REPO
    LOGIN --> CHECK_REPO
    
    CHECK_REPO{Repo exists?} -->|No| CREATE[Create repository]
    CHECK_REPO -->|Yes| PREPARE
    CREATE --> PREPARE
    
    PREPARE[Prepare files] --> CARD{Generate model card?}
    CARD -->|Yes| GEN_CARD[Generate card.md]
    CARD -->|No| UPLOAD
    GEN_CARD --> UPLOAD
    
    UPLOAD[Upload files] --> COMMIT[Create commit]
    COMMIT --> PUSH[Push to Hub]
    
    PUSH --> SUCCESS([Upload complete])
    
    AUTH -->|Error| ERROR([Authentication failed])
    PUSH -->|Error| ERROR
    
    style START fill:#4A90E2
    style SUCCESS fill:#7ED321
    style ERROR fill:#D0021B
```

---

## 13. Class Hierarchies

### Training Strategy Hierarchy

```mermaid
classDiagram
    class TrainingStrategy {
        <<abstract>>
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
        +get_trainable_params()
    }
    
    class FullStrategy {
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
    }
    
    class LoRAStrategy {
        -lora_config: LoraConfig
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
        +merge_and_unload()
    }
    
    class QLoRAStrategy {
        -quantization_config: BitsAndBytesConfig
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
    }
    
    class EightBitStrategy {
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
    }
    
    class FourBitStrategy {
        +prepare_model(model)
        +get_optimizer(model)
        +train_step(batch)
    }
    
    TrainingStrategy <|-- FullStrategy
    TrainingStrategy <|-- LoRAStrategy
    TrainingStrategy <|-- QLoRAStrategy
    TrainingStrategy <|-- EightBitStrategy
    TrainingStrategy <|-- FourBitStrategy
```

### Callback System

```mermaid
classDiagram
    class Callback {
        <<abstract>>
        +on_train_begin(logs)
        +on_train_end(logs)
        +on_epoch_begin(epoch, logs)
        +on_epoch_end(epoch, logs)
        +on_batch_begin(batch, logs)
        +on_batch_end(batch, logs)
    }
    
    class ModelCheckpoint {
        -filepath: str
        -save_freq: int
        +on_batch_end(batch, logs)
    }
    
    class EarlyStopping {
        -patience: int
        -monitor: str
        +on_epoch_end(epoch, logs)
    }
    
    class WandbCallback {
        -project: str
        -run: Run
        +on_train_begin(logs)
        +on_batch_end(batch, logs)
        +on_train_end(logs)
    }
    
    class TensorBoardCallback {
        -log_dir: str
        -writer: SummaryWriter
        +on_batch_end(batch, logs)
    }
    
    class ProgressCallback {
        -progress: Progress
        +on_batch_end(batch, logs)
    }
    
    Callback <|-- ModelCheckpoint
    Callback <|-- EarlyStopping
    Callback <|-- WandbCallback
    Callback <|-- TensorBoardCallback
    Callback <|-- ProgressCallback
```

### Data Loaders

```mermaid
classDiagram
    class Dataset {
        <<abstract>>
        +__len__()
        +__getitem__(idx)
        +stream(batch_size)
        +shuffle(seed)
        +split(test_size)
    }
    
    class TextDataset {
        -data: List[str]
        -tokenizer: Tokenizer
        +from_file(path)
    }
    
    class JSONLDataset {
        -data: List[Dict]
        -text_field: str
        +from_file(path)
    }
    
    class CSVDataset {
        -data: DataFrame
        -text_column: str
        +from_file(path)
    }
    
    class ChatDataset {
        -conversations: List
        -format: str
        +from_file(path)
        +apply_chat_template()
    }
    
    class StreamingDataset {
        -iterator: Iterator
        +stream(batch_size)
    }
    
    Dataset <|-- TextDataset
    Dataset <|-- JSONLDataset
    Dataset <|-- CSVDataset
    Dataset <|-- ChatDataset
    Dataset <|-- StreamingDataset
```

---

## 14. State Machines

### Training State Machine

```mermaid
stateDiagram-v2
    [*] --> Initializing: Create Trainer
    
    Initializing --> ConfiguringHardware: Detect hardware
    ConfiguringHardware --> LoadingModel: Hardware ready
    LoadingModel --> LoadingData: Model loaded
    LoadingData --> PreparingStrategy: Data loaded
    PreparingStrategy --> Ready: Strategy configured
    
    Ready --> Training: Start training
    
    state Training {
        [*] --> ForwardPass
        ForwardPass --> BackwardPass: Compute loss
        BackwardPass --> UpdateWeights: Compute gradients
        UpdateWeights --> LoggingMetrics: Apply optimizer
        LoggingMetrics --> CheckpointCheck: Log to monitor
        
        CheckpointCheck --> SaveCheckpoint: Save interval reached
        SaveCheckpoint --> EvalCheck
        CheckpointCheck --> EvalCheck: Continue
        
        EvalCheck --> Evaluating: Eval interval reached
        EvalCheck --> EpochCheck: Continue
        Evaluating --> EpochCheck: Eval complete
        
        EpochCheck --> [*]: Epoch complete
        EpochCheck --> ForwardPass: Next batch
    }
    
    Training --> Evaluating: All epochs complete
    Evaluating --> SavingModel: Final evaluation
    SavingModel --> Complete: Model saved
    
    Training --> Error: Exception occurred
    LoadingModel --> Error: Load failed
    LoadingData --> Error: Data error
    
    Complete --> [*]
    Error --> [*]
```

### Model Loading State

```mermaid
stateDiagram-v2
    [*] --> Idle
    
    Idle --> CheckingCache: Load request
    CheckingCache --> LoadingFromCache: Found in cache
    CheckingCache --> Downloading: Not in cache
    
    Downloading --> SavingToCache: Download complete
    SavingToCache --> LoadingFromCache: Saved
    
    LoadingFromCache --> VerifyingChecksum: Safetensors format
    LoadingFromCache --> Quantizing: PyTorch format
    
    VerifyingChecksum --> ChecksumValid: Valid
    VerifyingChecksum --> Error: Invalid
    
    ChecksumValid --> Quantizing: Checksum OK
    
    Quantizing --> Applying4Bit: 4-bit requested
    Quantizing --> Applying8Bit: 8-bit requested
    Quantizing --> PlacingOnDevice: No quantization
    
    Applying4Bit --> PlacingOnDevice: Quantized
    Applying8Bit --> PlacingOnDevice: Quantized
    
    PlacingOnDevice --> Ready: On device
    
    Ready --> [*]
    Error --> [*]
```

---

## 15. Deployment Flow

```mermaid
flowchart TD
    START([Start Deployment]) --> ENV{Environment?}
    
    ENV -->|Local| LOCAL[Local Setup]
    ENV -->|Docker| DOCKER[Docker Container]
    ENV -->|Cloud| CLOUD[Cloud Platform]
    
    LOCAL --> INSTALL[pip install llmforge]
    DOCKER --> BUILD[Build Docker image]
    CLOUD --> SELECT_CLOUD{Select Provider}
    
    SELECT_CLOUD -->|AWS| SAGEMAKER[AWS SageMaker]
    SELECT_CLOUD -->|GCP| VERTEX[GCP Vertex AI]
    SELECT_CLOUD -->|Azure| AZURE_ML[Azure ML]
    
    INSTALL --> CONFIG[Configure]
    BUILD --> CONFIG
    SAGEMAKER --> CONFIG
    VERTEX --> CONFIG
    AZURE_ML --> CONFIG
    
    CONFIG --> UPLOAD_DATA[Upload Training Data]
    UPLOAD_DATA --> UPLOAD_MODEL[Upload Base Model]
    
    UPLOAD_MODEL --> RUN_TRAIN{Training Mode}
    
    RUN_TRAIN -->|CLI| CLI_TRAIN[llmforge train]
    RUN_TRAIN -->|Python| PY_TRAIN[Python API]
    RUN_TRAIN -->|Config| YAML_TRAIN[YAML Config]
    
    CLI_TRAIN --> MONITOR[Monitor Training]
    PY_TRAIN --> MONITOR
    YAML_TRAIN --> MONITOR
    
    MONITOR --> COMPLETE{Complete?}
    COMPLETE -->|No| MONITOR
    COMPLETE -->|Yes| SAVE[Save Model]
    
    SAVE --> DEPLOY_CHOICE{Deploy Model?}
    
    DEPLOY_CHOICE -->|Local| SERVE_LOCAL[Serve Locally]
    DEPLOY_CHOICE -->|HF Hub| PUSH_HF[Push to HF Hub]
    DEPLOY_CHOICE -->|API| DEPLOY_API[Deploy as API]
    
    SERVE_LOCAL --> END([Deployment Complete])
    PUSH_HF --> END
    DEPLOY_API --> END
    
    style START fill:#4A90E2
    style END fill:#7ED321
```

---

## 16. File Organization

```mermaid
graph TB
    subgraph "Root Directory"
        ROOT[llmforge/]
    end
    
    subgraph "Public API Layer"
        ROOT --> API[api/]
        API --> API_MODEL[model.py]
        API --> API_DATASET[dataset.py]
        API --> API_TRAINER[trainer.py]
        API --> API_EVAL[evaluator.py]
        API --> API_TYPES[types.py]
    end
    
    subgraph "Core Implementation"
        ROOT --> CORE[core/]
        CORE --> CORE_CONFIG[config/]
        CORE --> CORE_MODEL[model/]
        CORE --> CORE_DATA[data/]
        CORE --> CORE_TRAIN[training/]
        CORE --> CORE_EVAL[evaluation/]
        CORE --> CORE_SAFE[safetensors/]
    end
    
    subgraph "Utilities"
        ROOT --> UTILS[utils/]
        UTILS --> UTIL_LOG[logging.py]
        UTILS --> UTIL_DEV[device.py]
        UTILS --> UTIL_MEM[memory.py]
        UTILS --> UTIL_IO[io.py]
    end
    
    subgraph "User Interfaces"
        ROOT --> UI[ui/]
        UI --> UI_DASH[dashboard/]
        UI --> UI_TERM[terminal/]
        UI --> UI_MON[monitor.py]
    end
    
    subgraph "Command Line Interface"
        ROOT --> CLI[cli/]
        CLI --> CLI_MAIN[main.py]
        CLI --> CLI_CMD[commands/]
    end
    
    subgraph "Integrations"
        ROOT --> INTEGRATIONS[integrations/]
        INTEGRATIONS --> INT_WANDB[wandb.py]
        INTEGRATIONS --> INT_HF[huggingface.py]
        INTEGRATIONS --> INT_TB[tensorboard.py]
    end
    
    style ROOT fill:#4A90E2
    style API fill:#F5A623
    style CORE fill:#7ED321
    style UTILS fill:#9013FE
    style UI fill:#50E3C2
    style CLI fill:#F8E71C
```

---

## 17. Training Loop Detail

```mermaid
flowchart TD
    START([Initialize Training]) --> SETUP_OPT[Setup Optimizer]
    SETUP_OPT --> SETUP_SCHED[Setup Scheduler]
    SETUP_SCHED --> SETUP_CB[Setup Callbacks]
    
    SETUP_CB --> CB_BEGIN[Callback: on_train_begin]
    CB_BEGIN --> EPOCH_LOOP{Epoch < max_epochs?}
    
    EPOCH_LOOP -->|Yes| CB_EPOCH_BEGIN[Callback: on_epoch_begin]
    EPOCH_LOOP -->|No| CB_TRAIN_END[Callback: on_train_end]
    
    CB_EPOCH_BEGIN --> BATCH_LOOP{More batches?}
    
    BATCH_LOOP -->|Yes| CB_BATCH_BEGIN[Callback: on_batch_begin]
    BATCH_LOOP -->|No| EPOCH_END
    
    CB_BATCH_BEGIN --> LOAD_BATCH[Load Batch]
    LOAD_BATCH --> MOVE_DEVICE[Move to Device]
    MOVE_DEVICE --> ZERO_GRAD[Zero Gradients]
    
    ZERO_GRAD --> FORWARD[Forward Pass]
    FORWARD --> CALC_LOSS[Calculate Loss]
    CALC_LOSS --> BACKWARD[Backward Pass]
    
    BACKWARD --> GRAD_ACCUM{Accumulation step?}
    GRAD_ACCUM -->|Yes| UPDATE[Update Weights]
    GRAD_ACCUM -->|No| CB_BATCH_END
    
    UPDATE --> CLIP_GRAD[Clip Gradients]
    CLIP_GRAD --> OPTIMIZER_STEP[Optimizer Step]
    OPTIMIZER_STEP --> SCHED_STEP[Scheduler Step]
    
    SCHED_STEP --> CB_BATCH_END[Callback: on_batch_end]
    CB_BATCH_END --> LOG_CHECK{Log step?}
    
    LOG_CHECK -->|Yes| LOG_METRICS[Log Metrics]
    LOG_CHECK -->|No| SAVE_CHECK
    LOG_METRICS --> SAVE_CHECK
    
    SAVE_CHECK{Save step?} -->|Yes| SAVE_CKPT[Save Checkpoint]
    SAVE_CHECK -->|No| EVAL_CHECK
    SAVE_CKPT --> EVAL_CHECK
    
    EVAL_CHECK{Eval step?} -->|Yes| RUN_EVAL[Run Evaluation]
    EVAL_CHECK -->|No| BATCH_LOOP
    RUN_EVAL --> EARLY_STOP{Early stop?}
    
    EARLY_STOP -->|Yes| CB_TRAIN_END
    EARLY_STOP -->|No| BATCH_LOOP
    
    EPOCH_END[CB: on_epoch_end] --> EPOCH_LOOP
    CB_TRAIN_END --> FINAL_SAVE[Save Final Model]
    FINAL_SAVE --> COMPLETE([Training Complete])
    
    style START fill:#4A90E2
    style COMPLETE fill:#7ED321
```

---

## 18. Memory Management Flow

```mermaid
sequenceDiagram
    participant Trainer
    participant MemoryManager
    participant Model
    participant Device
    participant GarbageCollector
    
    Trainer->>MemoryManager: check_available_memory()
    MemoryManager->>Device: query GPU memory
    Device-->>MemoryManager: total, used, free
    MemoryManager-->>Trainer: memory_info
    
    Trainer->>MemoryManager: estimate_model_memory(params)
    MemoryManager-->>Trainer: estimated_gb
    
    Trainer->>MemoryManager: can_fit_in_memory(model_size)
    MemoryManager->>MemoryManager: calculate with overhead
    MemoryManager-->>Trainer: true/false
    
    alt Memory sufficient
        Trainer->>Model: load_model()
        Model-->>Trainer: model loaded
    else Memory insufficient
        Trainer->>MemoryManager: optimize_batch_size()
        MemoryManager-->>Trainer: optimal_batch_size
        Trainer->>MemoryManager: clear_cache()
        MemoryManager->>Device: empty_cache()
        MemoryManager->>GarbageCollector: gc.collect()
        Trainer->>Model: load_model(quantized)
    end
    
    loop Training
        Trainer->>MemoryManager: monitor_memory()
        MemoryManager->>Device: check usage
        
        alt High memory usage
            MemoryManager->>Trainer: warning
            Trainer->>MemoryManager: clear_cache()
        end
    end
```

---

## 19. Error Handling Flow

```mermaid
flowchart TD
    START([Operation Start]) --> TRY[Try Operation]
    
    TRY --> SUCCESS{Success?}
    SUCCESS -->|Yes| RETURN[Return Result]
    SUCCESS -->|No| CATCH[Catch Exception]
    
    CATCH --> TYPE{Exception Type?}
    
    TYPE -->|ModelLoadError| HANDLE_MODEL[Handle Model Error]
    TYPE -->|DatasetError| HANDLE_DATA[Handle Data Error]
    TYPE -->|TrainingError| HANDLE_TRAIN[Handle Training Error]
    TYPE -->|HardwareError| HANDLE_HW[Handle Hardware Error]
    TYPE -->|SafetensorsError| HANDLE_SAFE[Handle Safetensors Error]
    TYPE -->|Other| HANDLE_GENERIC[Handle Generic Error]
    
    HANDLE_MODEL --> LOG_ERROR[Log Error Details]
    HANDLE_DATA --> LOG_ERROR
    HANDLE_TRAIN --> LOG_ERROR
    HANDLE_HW --> LOG_ERROR
    HANDLE_SAFE --> LOG_ERROR
    HANDLE_GENERIC --> LOG_ERROR
    
    LOG_ERROR --> CLEANUP[Cleanup Resources]
    CLEANUP --> RECOVER{Can Recover?}
    
    RECOVER -->|Yes| RETRY[Retry Operation]
    RECOVER -->|No| FAIL[Raise Exception]
    
    RETRY --> RETRY_COUNT{Retry < Max?}
    RETRY_COUNT -->|Yes| TRY
    RETRY_COUNT -->|No| FAIL
    
    RETURN --> END([Success])
    FAIL --> END_FAIL([Failure])
    
    style START fill:#4A90E2
    style END fill:#7ED321
    style END_FAIL fill:#D0021B
```

---

## 20. Configuration Priority

```mermaid
graph LR
    subgraph "Priority 1 - Highest"
        CLI[CLI Arguments]
    end
    
    subgraph "Priority 2"
        ENV[Environment Variables]
    end
    
    subgraph "Priority 3"
        FILE[Config YAML File]
    end
    
    subgraph "Priority 4"
        AUTO[Auto-detected Settings]
    end
    
    subgraph "Priority 5 - Lowest"
        DEFAULT[Default Values]
    end
    
    CLI -->|Override| MERGE[Merge Configuration]
    ENV -->|Override| MERGE
    FILE -->|Override| MERGE
    AUTO -->|Override| MERGE
    DEFAULT -->|Base| MERGE
    
    MERGE --> VALIDATE[Validate Config]
    VALIDATE --> FINAL[Final Configuration]
    
    style CLI fill:#D0021B
    style ENV fill:#F5A623
    style FILE fill:#F8E71C
    style AUTO fill:#7ED321
    style DEFAULT fill:#4A90E2
    style FINAL fill:#9013FE
```

---

## 21. Checkpoint Management

```mermaid
stateDiagram-v2
    [*] --> NoCheckpoint: Training starts
    
    NoCheckpoint --> Creating: Save interval reached
    Creating --> Saving: Prepare checkpoint
    Saving --> Validating: Write to disk
    Validating --> Active: Validate integrity
    
    Active --> Rotating: New checkpoint created
    Rotating --> Deleting: Max checkpoints reached
    Deleting --> Active: Old checkpoint removed
    
    Active --> Loading: Resume training
    Loading --> Restored: Load checkpoint
    Restored --> NoCheckpoint: Training continues
    
    Active --> FinalSave: Training complete
    FinalSave --> Published: Save final model
    
    Published --> [*]
    
    Saving --> Error: Write failed
    Validating --> Error: Validation failed
    Loading --> Error: Load failed
    Error --> [*]
```

---

## 22. Dataset Tokenization Pipeline

```mermaid
flowchart LR
    START([Raw Text]) --> DETECT_LANG[Detect Language]
    DETECT_LANG --> SELECT_TOK[Select Tokenizer]
    
    SELECT_TOK --> LOAD_TOK[Load Tokenizer]
    LOAD_TOK --> TOKENIZE[Tokenize Text]
    
    TOKENIZE --> CHECK_LEN{Length Check}
    CHECK_LEN -->|Too Long| TRUNCATE[Truncate]
    CHECK_LEN -->|Too Short| PAD[Pad]
    CHECK_LEN -->|Perfect| ATTENTION
    
    TRUNCATE --> ATTENTION[Create Attention Mask]
    PAD --> ATTENTION
    
    ATTENTION --> SPECIAL[Add Special Tokens]
    SPECIAL --> CONVERT[Convert to Tensor]
    
    CONVERT --> CACHE_CHECK{Cache Enabled?}
    CACHE_CHECK -->|Yes| SAVE_CACHE[Save to Cache]
    CACHE_CHECK -->|No| READY
    
    SAVE_CACHE --> READY([Tokenized Data])
    
    style START fill:#4A90E2
    style READY fill:#7ED321
```

---

## 23. Multi-GPU Training

```mermaid
flowchart TD
    START([Initialize Training]) --> DETECT[Detect GPUs]
    DETECT --> COUNT{GPU Count}
    
    COUNT -->|1| SINGLE[Single GPU Mode]
    COUNT -->|2+| MULTI[Multi-GPU Mode]
    
    SINGLE --> LOAD_SINGLE[Load Model on GPU]
    LOAD_SINGLE --> TRAIN_SINGLE[Train]
    
    MULTI --> SELECT_STRAT{Distribution Strategy}
    
    SELECT_STRAT -->|DataParallel| DP[Data Parallel]
    SELECT_STRAT -->|DistributedDataParallel| DDP[Distributed Data Parallel]
    SELECT_STRAT -->|FSDP| FSDP[Fully Sharded]
    SELECT_STRAT -->|DeepSpeed| DS[DeepSpeed]
    
    DP --> REPLICATE[Replicate Model]
    REPLICATE --> SPLIT_BATCH_DP[Split Batch]
    SPLIT_BATCH_DP --> PARALLEL_FWD[Parallel Forward]
    PARALLEL_FWD --> GATHER_DP[Gather Outputs]
    GATHER_DP --> TRAIN_SINGLE
    
    DDP --> INIT_PROC[Initialize Process Group]
    INIT_PROC --> REPLICATE_DDP[Replicate Model]
    REPLICATE_DDP --> SPLIT_BATCH_DDP[Split Batch by Rank]
    SPLIT_BATCH_DDP --> PARALLEL_TRAIN[Parallel Training]
    PARALLEL_TRAIN --> SYNC_GRAD[Synchronize Gradients]
    SYNC_GRAD --> TRAIN_SINGLE
    
    FSDP --> SHARD_MODEL[Shard Model]
    SHARD_MODEL --> SHARD_OPT[Shard Optimizer]
    SHARD_OPT --> PARALLEL_TRAIN_FSDP[Parallel Training]
    PARALLEL_TRAIN_FSDP --> TRAIN_SINGLE
    
    DS --> CONFIG_DS[Configure DeepSpeed]
    CONFIG_DS --> INIT_DS[Initialize Engine]
    INIT_DS --> TRAIN_SINGLE
    
    TRAIN_SINGLE --> COMPLETE([Training Complete])
    
    style START fill:#4A90E2
    style COMPLETE fill:#7ED321
```

---

## 24. Evaluation Metrics Calculation

```mermaid
flowchart TD
    START([Start Evaluation]) --> LOAD_MODEL[Load Model]
    LOAD_MODEL --> LOAD_DATA[Load Test Dataset]
    
    LOAD_DATA --> INFERENCE_LOOP{For each sample}
    
    INFERENCE_LOOP -->|Has samples| GENERATE[Generate Output]
    INFERENCE_LOOP -->|Complete| CALCULATE
    
    GENERATE --> STORE[Store Prediction]
    STORE --> INFERENCE_LOOP
    
    CALCULATE[Calculate Metrics] --> PERPLEXITY[Calculate Perplexity]
    CALCULATE --> BLEU_CALC[Calculate BLEU]
    CALCULATE --> ROUGE_CALC[Calculate ROUGE]
    
    PERPLEXITY --> PERP_FORMULA[exp(avg_loss)]
    PERP_FORMULA --> AGG
    
    BLEU_CALC --> TOKENIZE_PRED[Tokenize Predictions]
    TOKENIZE_PRED --> TOKENIZE_REF[Tokenize References]
    TOKENIZE_REF --> NGRAM[Calculate N-grams]
    NGRAM --> PRECISION[Calculate Precision]
    PRECISION --> AGG
    
    ROUGE_CALC --> ROUGE_N[ROUGE-N]
    ROUGE_CALC --> ROUGE_L[ROUGE-L]
    ROUGE_N --> AGG
    ROUGE_L --> AGG
    
    AGG[Aggregate Results] --> FORMAT{Output Format}
    
    FORMAT -->|JSON| JSON_OUT[JSON Report]
    FORMAT -->|Table| TABLE_OUT[Table Display]
    FORMAT -->|Plot| PLOT_OUT[Visualization]
    
    JSON_OUT --> END([Complete])
    TABLE_OUT --> END
    PLOT_OUT --> END
    
    style START fill:#4A90E2
    style END fill:#7ED321
```

---

## 25. Package Distribution Flow

```mermaid
flowchart TD
    START([Development Complete]) --> TEST[Run Test Suite]
    TEST --> PASS{All Tests Pass?}
    
    PASS -->|No| FIX[Fix Issues]
    FIX --> TEST
    PASS -->|Yes| LINT[Run Linters]
    
    LINT --> LINT_PASS{Lint Pass?}
    LINT_PASS -->|No| FIX_LINT[Fix Lint Issues]
    FIX_LINT --> LINT
    LINT_PASS -->|Yes| DOCS[Build Documentation]
    
    DOCS --> VERSION[Update Version]
    VERSION --> CHANGELOG[Update Changelog]
    CHANGELOG --> BUILD[Build Distribution]
    
    BUILD --> WHEEL[Create Wheel]
    BUILD --> SDIST[Create Source Dist]
    
    WHEEL --> TEST_INSTALL[Test Installation]
    SDIST --> TEST_INSTALL
    
    TEST_INSTALL --> VERIFY{Verify Package?}
    VERIFY -->|No| FIX_BUILD[Fix Build Issues]
    FIX_BUILD --> BUILD
    VERIFY -->|Yes| TAG[Create Git Tag]
    
    TAG --> PUSH_TAG[Push Tag]
    PUSH_TAG --> RELEASE{Release Type}
    
    RELEASE -->|TestPyPI| TEST_PYPI[Upload to TestPyPI]
    RELEASE -->|PyPI| PYPI[Upload to PyPI]
    RELEASE -->|Conda| CONDA[Upload to Conda]
    
    TEST_PYPI --> VERIFY_TEST[Verify TestPyPI]
    VERIFY_TEST --> PYPI
    
    PYPI --> ANNOUNCE[Announce Release]
    CONDA --> ANNOUNCE
    
    ANNOUNCE --> COMPLETE([Release Complete])
    
    style START fill:#4A90E2
    style COMPLETE fill:#7ED321
```

---

## 26. Security Validation Flow

```mermaid
flowchart TD
    START([User Input]) --> VALIDATE{Input Type}
    
    VALIDATE -->|Model ID| VAL_MODEL[Validate Model ID]
    VALIDATE -->|File Path| VAL_PATH[Validate File Path]
    VALIDATE -->|Config| VAL_CONFIG[Validate Config]
    VALIDATE -->|Code| VAL_CODE[Validate Code]
    
    VAL_MODEL --> CHECK_EMPTY{Empty?}
    CHECK_EMPTY -->|Yes| ERROR[Reject Input]
    CHECK_EMPTY -->|No| CHECK_TRAVERSE{Path Traversal?}
    
    CHECK_TRAVERSE -->|Yes| ERROR
    CHECK_TRAVERSE -->|No| CHECK_LENGTH{Length OK?}
    CHECK_LENGTH -->|No| ERROR
    CHECK_LENGTH -->|Yes| SAFE_MODEL
    
    VAL_PATH --> RESOLVE[Resolve Path]
    RESOLVE --> CHECK_SYSTEM{System Path?}
    CHECK_SYSTEM -->|Yes| ERROR
    CHECK_SYSTEM -->|No| CHECK_EXISTS{Must Exist?}
    
    CHECK_EXISTS -->|Yes| EXISTS{Exists?}
    CHECK_EXISTS -->|No| CHECK_EXT
    EXISTS -->|No| ERROR
    EXISTS -->|Yes| CHECK_EXT
    
    CHECK_EXT{Extension OK?} -->|No| ERROR
    CHECK_EXT -->|Yes| SAFE_PATH
    
    VAL_CONFIG --> PARSE[Parse Config]
    PARSE --> CHECK_SCHEMA{Valid Schema?}
    CHECK_SCHEMA -->|No| ERROR
    CHECK_SCHEMA -->|Yes| CHECK_VALUES{Valid Values?}
    CHECK_VALUES -->|No| ERROR
    CHECK_VALUES -->|Yes| SAFE_CONFIG
    
    VAL_CODE --> CHECK_IMPORTS{Safe Imports?}
    CHECK_IMPORTS -->|No| ERROR
    CHECK_IMPORTS -->|Yes| CHECK_EXEC{Safe Execution?}
    CHECK_EXEC -->|No| ERROR
    CHECK_EXEC -->|Yes| SAFE_CODE
    
    SAFE_MODEL --> PROCEED[Proceed with Operation]
    SAFE_PATH --> PROCEED
    SAFE_CONFIG --> PROCEED
    SAFE_CODE --> PROCEED
    
    PROCEED --> SUCCESS([Validated])
    ERROR --> FAIL([Rejected])
    
    style START fill:#4A90E2
    style SUCCESS fill:#7ED321
    style FAIL fill:#D0021B
```

---

## 27. Real-time Monitoring Architecture

```mermaid
graph TB
    subgraph "Training Process"
        TRAINER[Trainer Engine]
        METRICS[Metrics Collector]
    end
    
    subgraph "Message Queue"
        QUEUE[Async Queue]
    end
    
    subgraph "Dashboard Server"
        WS_SERVER[WebSocket Server]
        HTTP_SERVER[HTTP Server]
    end
    
    subgraph "Frontend"
        BROWSER[Web Browser]
        CHARTS[Chart.js]
        TABLE[Metrics Table]
    end
    
    subgraph "Terminal UI"
        TUI[Rich Terminal UI]
        PROGRESS[Progress Bars]
    end
    
    TRAINER -->|Collect| METRICS
    METRICS -->|Push| QUEUE
    
    QUEUE -->|Poll| WS_SERVER
    QUEUE -->|Poll| TUI
    
    WS_SERVER -->|Broadcast| BROWSER
    HTTP_SERVER -->|Serve| BROWSER
    
    BROWSER -->|Render| CHARTS
    BROWSER -->|Display| TABLE
    
    TUI -->|Render| PROGRESS
    
    style TRAINER fill:#F5A623
    style WS_SERVER fill:#4A90E2
    style BROWSER fill:#7ED321
    style TUI fill:#9013FE
```

---

## 28. Plugin System Architecture

```mermaid
classDiagram
    class PluginInterface {
        <<interface>>
        +name: str
        +version: str
        +initialize()
        +execute()
        +cleanup()
    }
    
    class PluginManager {
        -plugins: Dict
        +register_plugin(plugin)
        +load_plugin(name)
        +unload_plugin(name)
        +list_plugins()
    }
    
    class CustomStrategy {
        +name: str
        +prepare_model()
        +train_step()
    }
    
    class CustomMetric {
        +name: str
        +calculate()
        +aggregate()
    }
    
    class CustomCallback {
        +name: str
        +on_train_begin()
        +on_batch_end()
    }
    
    class CustomDataLoader {
        +name: str
        +load_data()
        +process_batch()
    }
    
    PluginInterface <|.. CustomStrategy
    PluginInterface <|.. CustomMetric
    PluginInterface <|.. CustomCallback
    PluginInterface <|.. CustomDataLoader
    
    PluginManager --> PluginInterface
```

---

## 29. CI/CD Pipeline

```mermaid
flowchart LR
    COMMIT[Git Commit] --> PUSH[Push to GitHub]
    PUSH --> TRIGGER[Trigger CI]
    
    TRIGGER --> LINT[Linting Job]
    TRIGGER --> TEST[Testing Job]
    TRIGGER --> SECURITY[Security Job]
    TRIGGER --> DOCS[Docs Job]
    
    LINT --> BLACK[Black]
    LINT --> RUFF[Ruff]
    LINT --> MYPY[MyPy]
    
    TEST --> UNIT[Unit Tests]
    TEST --> INTEGRATION[Integration Tests]
    TEST --> E2E[E2E Tests]
    
    SECURITY --> BANDIT[Bandit Scan]
    SECURITY --> AUDIT[pip-audit]
    
    DOCS --> SPHINX[Build Sphinx]
    
    BLACK --> LINT_PASS{Lint Pass?}
    RUFF --> LINT_PASS
    MYPY --> LINT_PASS
    
    UNIT --> TEST_PASS{Tests Pass?}
    INTEGRATION --> TEST_PASS
    E2E --> TEST_PASS
    
    BANDIT --> SEC_PASS{Security OK?}
    AUDIT --> SEC_PASS
    
    SPHINX --> DOCS_PASS{Docs Build?}
    
    LINT_PASS -->|No| FAIL[❌ Build Failed]
    TEST_PASS -->|No| FAIL
    SEC_PASS -->|No| FAIL
    DOCS_PASS -->|No| FAIL
    
    LINT_PASS -->|Yes| CHECK_ALL
    TEST_PASS -->|Yes| CHECK_ALL
    SEC_PASS -->|Yes| CHECK_ALL
    DOCS_PASS -->|Yes| CHECK_ALL
    
    CHECK_ALL{All Pass?} -->|Yes| IS_MAIN{Main Branch?}
    CHECK_ALL -->|No| FAIL
    
    IS_MAIN -->|Yes| DEPLOY[Deploy Docs]
    IS_MAIN -->|No| SUCCESS[✅ Build Success]
    
    DEPLOY --> IS_TAG{Is Tag?}
    IS_TAG -->|Yes| RELEASE[Release to PyPI]
    IS_TAG -->|No| SUCCESS
    
    RELEASE --> SUCCESS
    
    style COMMIT fill:#4A90E2
    style SUCCESS fill:#7ED321
    style FAIL fill:#D0021B
```

---

## 30. Complete Development Workflow

```mermaid
graph TD
    START([Feature Request]) --> ISSUE[Create GitHub Issue]
    ISSUE --> ASSIGN[Assign to Developer]
    ASSIGN --> BRANCH[Create Feature Branch]
    
    BRANCH --> DEVELOP[Write Code]
    DEVELOP --> LOCAL_TEST[Run Local Tests]
    
    LOCAL_TEST --> PASS_LOCAL{Pass?}
    PASS_LOCAL -->|No| DEBUG[Debug Issues]
    DEBUG --> DEVELOP
    PASS_LOCAL -->|Yes| COMMIT[Commit Changes]
    
    COMMIT --> PUSH_BRANCH[Push Branch]
    PUSH_BRANCH --> PR[Create Pull Request]
    
    PR --> CODE_REVIEW[Code Review]
    CODE_REVIEW --> CI_RUN[CI Pipeline]
    
    CI_RUN --> CI_PASS{CI Pass?}
    CI_PASS -->|No| FIX_CI[Fix CI Issues]
    FIX_CI --> DEVELOP
    
    CI_PASS -->|Yes| REVIEW_PASS{Review Approved?}
    REVIEW_PASS -->|No| REVISE[Revise Code]
    REVISE --> DEVELOP
    
    REVIEW_PASS -->|Yes| MERGE[Merge to Main]
    MERGE --> TAG{Release Tag?}
    
    TAG -->|Yes| VERSION[Bump Version]
    TAG -->|No| COMPLETE
    
    VERSION --> CHANGELOG_UPDATE[Update Changelog]
    CHANGELOG_UPDATE --> BUILD_DIST[Build Distribution]
    BUILD_DIST --> PUBLISH[Publish to PyPI]
    PUBLISH --> ANNOUNCE[Announce Release]
    ANNOUNCE --> COMPLETE
    
    COMPLETE([Complete])
    
    style START fill:#4A90E2
    style COMPLETE fill:#7ED321
```

---

## Summary

This comprehensive Mermaid diagram collection includes:

### ✅ **30 Complete Diagrams** covering:

1. **Architecture Diagrams** (6) - System, modules, dependencies, file organization
2. **Flow Diagrams** (8) - Training, data, evaluation, deployment, error handling
3. **Sequence Diagrams** (3) - Training flow, safetensors, integrations, monitoring
4. **State Machines** (3) - Training states, model loading, checkpoints
5. **Class Hierarchies** (3) - Strategies, callbacks, datasets
6. **Process Flows** (7) - CLI, configuration, security, CI/CD, development

### 📊 **Visualization Coverage**:
- **System Architecture**: End-to-end system layers
- **Data Flow**: Complete data pipelines
- **Training Process**: Detailed training loops
- **Integration**: External service connections
- **Development**: Complete dev workflow
- **Deployment**: Production deployment paths

All diagrams are production-ready and can be rendered in:
- GitHub Markdown
- GitLab
- Documentation sites (MkDocs, Sphinx with mermaid plugin)
- Mermaid Live Editor

Would you like me to create additional diagrams for specific components, or add more detail to any existing diagram?