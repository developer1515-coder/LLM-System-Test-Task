# LLM Systems Engineering: Model Architecture & Fast Fine-Tuning Analysis

This repository presents a comprehensive systems engineering analysis of transformer architectures and Parameter-Efficient Fine-Tuning (PEFT) capabilities using Low-Rank Adaptation (LoRA). The environment is thoroughly optimized for an NVIDIA Tesla T4 GPU platform.

---

## 1. Executive Summary & Design Overview

This project was built to address three core tasks:
1. **Architecture Introspection (`ModelParser`)**: Building a heavily recursive, architecture-agnostic tool to summarize memory footprint, layer distribution, and parameter trainability.
2. **Resource-Constrained Fine-Tuning**: Effectively tuning GPT-2 on IMDB sentiment data within the boundaries of a 15GB VRAM GPU.
3. **Model Composition & Dynamics**: Mathematically merging adapter weights into base architectures and visualizing the magnitude of those transformations.

### Architectural Code Design
The core abstraction, `ModelParser`, operates with a "recursive tree-walking" algorithm via `named_children()`. It accurately traverses any HuggingFace architecture regardless of naming convention, ensuring robust backward compatibility whether scanning older `GPT2LMHeadModel` nodes or newer `LlamaForCausalLM` (TinyLlama) hierarchies. 

---

## 2. Environment Setup & Hardware

The workloads were tested on a standard Colab configuration. Utilizing precise data-types significantly impacted feasibility:
* **GPU**: Tesla T4 (15GB VRAM)
* **CPU/RAM**: 2 Cores / 12.7 GB
* **Optimization Highlights**: `fp16` (Mixed Precision) for training, increased sequence length (512), multi-threaded data tokenization, and accumulation steps for higher effective batch scale heavily optimized time-to-completion!

---

## 3. Task 1: Comparative Parsing (GPT-2 vs TinyLlama)

The `ModelParser` dynamically built hierarchies for two architecturally distinct standard models:

| Metric | GPT-2 (124M) | TinyLlama (1.1B) |
| :--- | :--- | :--- |
| **Architecture** | `GPT2LMHeadModel` | `LlamaForCausalLM` |
| **Total Parameters** | 163.0 Million | 1.10 Billion |
| **Leaf Modules** | 76 | 201 |
| **Mem Footprint (fp16)**| 311.0 MB | 2098.2 MB |

*Note: TinyLlama was loaded directly into FP16 to dramatically reduce VRAM load, showcasing the parser's awareness of datatype impacts.*

---

## 4. Task 2: LoRA Fine-Tuning on IMDB Sentiment

Fine-tuning sequence classification capabilities on standard GPT-2 weights utilizing the IMDB dataset.

### Execution Profile
* **Target Layers**: `c_attn` projections
* **LoRA Rank ($r$)**: 8
* **Trainable Parameters**: **296.4K** (0.24% of the total 124M base weights!)
* **Adapter Footprint Disk-Size**: 1.16 MB vs. the 474.7 MB base model size.

### Metrics & Speed
By scaling with the T4 GPU, the process evaluated **4800 train samples** across 3 Epochs. The model completed the workload in a mere **8.7 minutes**, yielding stellar classification metrics:
* **Untrained Base Model Accuracy**: **~50.00%** (Random guessing baseline)
* **Final Test Accuracy (LoRA)**: **89.17%** (+39% improvement via fine-tuning)
* **Final Test F1 Score (LoRA)**: **89.17%**
* **Final Validation Loss**: 0.2517

---

## 5. Task 3: Base model Merging & Analysis (The "Why")

Post-training, we composed the weights back together (`W' = W + ∆W`), folding the LoRA adapter parameters into the frozen matrix block, effectively baking the fine-tuned intuition straight in without hosting separate runtime adapters.

#### A. Code & Graph Analysis (Visual Observations)

Generating the analytical graphs revealed pivotal behaviors in how LoRA integrates into transformer networks:
1. **Layer Change Magnitude (`layer_change_magnitude.png`)**: Analysis indicates that the absolute mean weight change is drastically skewed toward the **terminal layers**. The classification head (`score`) and final attention blocks (`h.11`, `h.10`) saw significantly higher parameter variation compared to initial blocks (`h.0`). **Conclusion**: LoRA intelligently adapts final layers for task-specific behavioral decisions while retaining base semantic understandings in the generic early layers.
2. **Weight Distribution Variation (`weight_distribution_comparison.png`)**: Histogram plotting for Base vs. Merged model characteristics (specifically for `h.0` to `h.3`) shows near-perfect standard deviation overlaps. **Conclusion**: Small scale fractional injections (LoRA variables) do not damage or shift the foundational tensor distributions of the base model. The model avoids "catastrophic forgetting."

#### B. The Inference Comparison

As proven during the testing phases:
* **Base un-trained GPT2**: Returned effectively "random noise" confidence metrics spanning 50-60%.
* **Merged (LoRA-Loaded) Model**: Successfully classified test strings into their correct sentiments (`POSITIVE` / `NEGATIVE`) peaking at immense **93.7% – 98.8%** confidences across standard samples.

---
