# 📘 Vision + LLM Multimodal System

*A Production-Grade Multimodal AI System for Medical Reasoning & Explainability*

---

## 🎯 Project Overview

This project implements a sophisticated **Multimodal AI System** that integrates **Computer Vision** with **Large Language Models (LLMs)** to solve complex cross-modal tasks. Designed with high-stakes domains (like medical imaging) in mind, the system features a frozen **Vision Encoder-to-LLM projection layer**, producing structured, context-aware reports and providing **explainability via Grad-CAM** heatmaps.

### 🌟 Key Features
- **🖼️ CLIP Vision Encoder**: High-dimensional feature extraction using Vision Transformers (ViT).
- **🧠 Cross-Modal Fusion**: Projection and adapter-based alignment of visual embeddings with LLM token spaces.
- **📄 Structured Reporting**: Autonomous generation of clinical-style reports based on visual findings.
- **🔍 Explainability (Grad-CAM)**: Visualizes the specific regions of an image that influenced the LLM's generated response.
- **🚀 Scalable API**: FastAPI-based infrastructure for high-throughput multimodal analysis.

---

## 🔷 System Architecture

```text
Image Input (e.g., Chest X-Ray)
      ↓
Vision Encoder (ViT-B/32)
      ↓
Projection Layer (Linear + GELU) → Visual Tokens
      ↓
Multimodal Fusion (Concatenation / Cross-Attention)
      ↓
LLM (Mistral-7B-Instruct) → Structured Report
      ↓
Explainability (Grad-CAM / Attention Maps)
      ↓
FastAPI Serving Layer
```

---

## 🛠️ Tech Stack & Engineering

- **Vision Core**: `CLIP (ViT)`, `PyTorch`, `OpenCV` (Grad-CAM).
- **LLM Layer**: `Mistral-7B-Instruct`, `LoRA` (for fine-tuning), `Transformers`.
- **Infrastructure**: `FastAPI`, `Docker (GPU)`, `Pydantic-v2`.
- **Methodology**: Frozen Vision Encoders with trainable projection layers to maintain feature integrity while enabling complex reasoning.

---

## 📁 Repository Structure

```text
vision-llm-system/
├── vision/             # Vision Encoders & Grad-CAM Explainability
├── multimodal/         # Fusion & Projection Layers
├── llm/                # Report Generation & Decoder Logic
├── training/           # Alignment & Fine-tuning Scripts
├── api/                # FastAPI Production Service
├── evaluation/         # BLEU, ROUGE & Clinical Accuracy Metrics
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Start Inference Server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 3. Analyze Image
Send a `POST` request to `/analyze` with an image file.

---

## 🔬 Use Case: Medical Report Generation
1.  **Input**: Chest X-ray image upload.
2.  **Multimodal reasoning**: The LLM analyzes projected visual tokens alongside clinical prompts.
3.  **Output**: A structured report identifying findings, impressions, and confidence scores.
4.  **Verification**: Grad-CAM heatmap highlights the specific pathology regions discovered by the system.

---

## 📊 Performance & Monitoring
- **Inference Latency**: Benchmarked on GPU-optimized environments.
- **Confidence Scoring**: Probability-based reliability tracking.
- **Hallucination Mitigation**: Grounded generation via frozen encoder constraints.

---

## 📄 License
Open-source under the **MIT License**.

---
Developed with engineering excellence by [Mahnoor Amjad](https://github.com/Mahnooramjad05).
