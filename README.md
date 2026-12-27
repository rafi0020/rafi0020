## Hi there, I'm MD Rafiul Islam 👋  
### 💻 Researcher | Machine Learning & AI Engineer (Computer Vision + Computational Healthcare)

## Agentic AI projects

- **[FinOps Agent](https://github.com/rafi0020/FinOps-Agent)** — answers finance questions with read-only SQL and traceable figures. [Demo](https://rafi0020.github.io/FinOps-Agent/)
- **[VoiceOps](https://github.com/rafi0020/VoiceOps)** — voice agent for customer service, built on LangGraph. [Demo](https://rafi0020.github.io/VoiceOps/)
- **[DocIntel](https://github.com/rafi0020/DocIntel)** — reads invoices and scans, and never accepts a value it can't find on the page. [Demo](https://rafi0020.github.io/DocIntel/)
- **[AgentOps](https://github.com/rafi0020/AgentOps)** — traces, evaluations and release gates for LLM apps. [Demo](https://rafi0020.github.io/AgentOps/)
- **[ProcureMind](https://github.com/rafi0020/ProcureMind)** — matches invoices, orders and receipts, and sends exceptions to a person. [Demo](https://rafi0020.github.io/ProcureMind/)
- **[Drishti](https://github.com/rafi0020/Drishti)** — a multi-agent hub for computer vision work. [Demo](https://rafi0020.github.io/Drishti/)

[Visit my portfolio for case studies](https://www.rafiulislam.me).

---

I’m a machine learning engineer and computer science researcher based in Dhaka, Bangladesh. I build AI systems that operate in real-world environments, from multi-camera video analytics and edge-based OCR to autonomous agents and enterprise workflow automation.

My engineering work spans industrial safety, banking, logistics, manufacturing and retail. I’m particularly interested in what makes AI reliable after deployment — handling unreliable camera feeds, reducing false alarms, optimizing inference on constrained hardware and making automated decisions traceable.

Alongside engineering, I research computational healthcare, exploring how deep learning and vision transformers can help assess mental health through Bengali speech. My research has appeared in the **Journal of Voice** and on **arXiv**.

---

### 🏆 Highlights:

## 🔬 Research Interests

- **Computer Vision** — Multi-object tracking, open-vocabulary detection, segmentation, pose estimation and temporal event understanding.
- **Edge AI** — Hardware-aware inference, model optimization, quantization and resource-efficient deployment on GPUs and NPUs.
- **Agentic AI** — Multi-agent orchestration, tool-using language models, retrieval-augmented generation and human-in-the-loop systems.
- **Computational Healthcare** — Voice-based mental health assessment, biomedical signal processing and medical image analysis.
- **Trustworthy AI** — Explainability, uncertainty estimation, robustness, model evaluation and evidence-based decision-making.
- **Deep Learning** — Vision Transformers, hybrid neural architectures, multimodal learning and self-supervised representation learning.

## 📚 Research Publications

**Journal Article**

- [Mental Health Diagnosis From Voice Data Using Convolutional Neural Networks and Vision Transformers](https://doi.org/10.1016/j.jvoice.2024.10.010)  
  *Journal of Voice, Elsevier · 2024*  
  Hybrid CNN–ViT architecture for Bengali voice-based mental health assessment.

**Preprints**

- [A Novel Transfer Learning Approach for Mental Stability Classification from Voice Signal](https://arxiv.org/abs/2601.16793)  
  *arXiv · 2026*  
  Transfer learning and subject-independent evaluation for voice classification.

- [Using Computer Vision for Skin Disease Diagnosis in Bangladesh](https://arxiv.org/abs/2501.18161)  
  *arXiv · 2025*  
  Deep learning and interpretable skin cancer classification.

**Research Dataset**

- [Bengali Vocal Spectrum (BVS): A Bengali Voice Dataset for Psychological Stability Analysis](https://data.mendeley.com/datasets/s5j25b5tjk/2)  
  *Mendeley Data · Version 2 · 28 January 2025* · [DOI 10.17632/s5j25b5tjk.2](https://doi.org/10.17632/s5j25b5tjk.2)  
  85 Bengali voice recordings totaling approximately 4.65 hours, with spectrograms generated from two-second audio segments.

**Research profiles:** [Google Scholar](https://scholar.google.com/citations?user=ORj6wioAAAAJ&hl=en) · [ResearchGate](https://www.researchgate.net/profile/Rafiul-Islam-13) · [ORCID](https://orcid.org/0009-0008-6299-5505)

---

## 🧠 Research Projects

| Project | Method | Reported result or status | Links |
| --- | --- | --- | --- |
| Bengali speech classification | Hybrid CNN–ViT on log-mel spectrograms | **91%** accuracy | [Journal article](https://doi.org/10.1016/j.jvoice.2024.10.010) · [Code](https://github.com/rafi0020/Mental_Health_Diagnosis_Voice_with_ViT-CNN) |
| Transfer learning for mental stability classification | Pretrained DenseNet121 on augmented spectrograms, then fine-tuned on original data | **94%** accuracy, **0.99** AUC | [Preprint](https://arxiv.org/abs/2601.16793) |
| Bengali Vocal Spectrum (BVS) | Processed 48 kHz Bengali speech and generated spectrograms from two-second clips | **85 recordings** totaling about **4.65 hours** | [Dataset v2](https://data.mendeley.com/datasets/s5j25b5tjk/2) |
| Skin lesion classification | DCNN on HAM10000 with saliency and attention maps | **91.43%** test accuracy on the 80/10/10 split | [Preprint, Table 3](https://arxiv.org/pdf/2501.18161#page=15) · [Code](https://github.com/rafi0020/Skin_Cancer_Detection) |
| Explainable voice classification | DenseNet–ViT–GRU with Grad-CAM, LIME and SHAP | **0.962** mean AUC across folds (preliminary) | [Project](https://www.rafiulislam.me/projects/hybrid-densevitgru-xai/) |
| Self-supervised learning for noisy speech | Masked spectrogram reconstruction followed by ViT fine-tuning | **84.90%** ensemble accuracy on noisy speech (preliminary) | [Project](https://www.rafiulislam.me/projects/selfsupervised-vit-noisy-voice/) |
| Quantum–classical voice analysis | Quantum feature extraction from voice spectrograms with a classical classifier | Proposed architecture | — |

---

## 🏭 Industrial & Production AI Projects

### VisionX · Edge video analytics

I lead the computer vision team building a **25-module platform** for live video analytics, including people counting, protective equipment checks, fall detection and cross-camera tracking.

I select models and oversee release tests from RTSP ingestion through alert delivery. In a DEEPX DX-M1 benchmark, I reduced **detector post-processing time from 20.8 ms to 1.7 ms per frame**.

### Distributed surveillance for banking

I designed a multi-node video analytics system for a planned rollout of **approximately 1,000 cameras** across banking sites. A shared frame buffer lets multiple analytics workers process the same feed without decoding it repeatedly.

Separate rules for intrusion, prolonged presence and camera tampering check how long each condition lasts and suppress repeat alerts before sending evidence for review.

### Industrial safety monitoring

I built a system that checks vehicle speed, collision risk, restricted-area access and protective equipment use. I used a calibrated homography to map vehicle tracks from image coordinates to ground distances for speed estimation.

For collision warnings, I combined tracked positions, direction of travel, closing speed and estimated time to collision. These checks help distinguish a forklift approaching a worker from one passing nearby.

### Track My Container · Edge OCR

I deployed container identification on a **Jetson Orin Nano**. The pipeline corrects fisheye distortion, detects rotated text with YOLO and reconstructs container numbers from horizontal or vertical markings.

PaddleOCR reads the best crops from each lift. The system checks candidate numbers against the **ISO 6346 check digit** and tries another crop when a reading fails validation.

### Bangla automatic number plate recognition

I built an entry and exit system that tracks vehicles with ByteTrack and groups plate images by vehicle. YOLO detects angled plates, and PaddleOCR reads the Bengali text across multiple frames.

The system validates district names and plate formats, weighs readings by confidence and filters duplicate events before sending them to the parking API.

### Additional engineering and research projects

| Project | Engineering work |
| --- | --- |
| Industrial procedure monitoring | Used paired cameras on **four production lines** to track each bale through barcode, weighing and quality checks. |
| Staircase safety | Tracked wrist position relative to the handrail with MediaPipe Pose and checked for sustained phone use. |
| Retail analytics | Combined entry counts, product interactions and service desk visits to measure customer wait times. |
| Automated visual inspection | Straightened label images from multiple views, read barcodes and text, and matched products against a catalog. |
| Edge AI optimization | Worked with Jetson, DEEPX and SiMa.ai hardware, benchmarking inference latency and throughput and tuning memory use. |
| Counterfeit detection · R&D | Combined watermark checks, OCR and image classification to flag packaging for review. |
| Crowd monitoring · R&D | Combined DeepSORT tracks, depth estimates and smoothed heatmaps to identify persistent clusters. |

---

## 🎓 Academic Projects

| Project | Focus | Technologies |
| --- | --- | --- |
| [BlockMedix AI](https://github.com/rafi0020/BlockMedix_AI) | Decentralized healthcare management and AI diagnostics | Blockchain, Smart Contracts, Deep Learning |
| [Smart Dining](https://github.com/rafi0020/Smart_Dining_Caloric_Display) | Calorie estimation for Bangladeshi cuisine | Machine Learning, Regression |
| [Physical Activity Prediction](https://github.com/rafi0020/Physical_Activity_Prediction) | Activity classification with 78.02% accuracy | Random Forest, Logistic Regression |

---

## 🛠 Technical Expertise

![Python, PyTorch, TensorFlow, OpenCV, scikit-learn, FastAPI, PostgreSQL, Redis, React, Docker and Linux](https://skillicons.dev/icons?i=py,pytorch,tensorflow,opencv,sklearn,fastapi,postgres,redis,react,docker,linux)

<details>
<summary><strong>Explore tools and skills by domain</strong></summary>

| Domain | Technologies & Expertise |
| --- | --- |
| **Programming** | Python, SQL, TypeScript, JavaScript, C |
| **Machine Learning** | PyTorch, TensorFlow, Keras, Scikit-learn, CNNs, Vision Transformers, XAI |
| **Computer Vision** | OpenCV, YOLO, YOLOE, ByteTrack, BoT-SORT, DeepSORT, InsightFace, MediaPipe |
| **OCR & Document AI** | PaddleOCR, Tesseract, RapidOCR, DeepSeek-OCR, Document Intelligence |
| **Agentic AI & LLMs** | LangGraph, RAG, Multi-Agent Systems, Tool Calling, Human-in-the-Loop, LLM Evaluation |
| **LLM Infrastructure** | Ollama, vLLM, OpenAI-compatible APIs, Anthropic API |
| **Edge AI** | NVIDIA Jetson, DEEPX, SiMa.ai, ONNX, TensorRT, FP16/INT8 |
| **Video Engineering** | RTSP, GStreamer, NVDEC, Multiprocessing, Shared Memory, Multi-GPU Scheduling |
| **Backend & APIs** | FastAPI, Pydantic, SQLAlchemy, REST, WebSockets, Redis |
| **Databases & Retrieval** | PostgreSQL, SQLite, FAISS, pgvector, BM25, Hybrid Search |
| **Frontend** | React, Next.js, SolidJS, Streamlit |
| **DevOps & Observability** | Docker, Linux, Git, systemd, OpenTelemetry, Prometheus |
| **Testing & Validation** | Pytest, Playwright, Locust, Model Benchmarking, Integration Testing |

</details>

---

## 📈 GitHub Stats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./images/activity-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./images/activity-light.svg">
  <img src="./images/activity-light.svg" width="864" alt="GitHub activity over the last 12 weeks, public repository count and language distribution by code size">
</picture>


## 🤝 Let's Connect

I'm interested in collaborating on applied machine learning, computer vision, edge AI, agentic systems and computational healthcare research.

Whether you're building an AI product, exploring a research collaboration or discussing an engineering opportunity, feel free to reach out.

[![Portfolio](assets/contact/portfolio.svg)](https://www.rafiulislam.me)
[![LinkedIn](assets/contact/linkedin.svg)](https://www.linkedin.com/in/rafi009)
[![Google Scholar](assets/contact/googlescholar.svg)](https://scholar.google.com/citations?user=ORj6wioAAAAJ&hl=en)
[![ResearchGate](assets/contact/researchgate.svg)](https://www.researchgate.net/profile/Rafiul-Islam-13)
[![ORCID](assets/contact/orcid.svg)](https://orcid.org/0009-0008-6299-5505)
