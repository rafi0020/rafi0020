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

## 🏭 Industrial / Production AI Projects (Real-time Computer Vision)

> End-to-end systems: detection → tracking → OCR/pose/depth → temporal logic → validation → evidence → API integration → edge deployment.

1. **Track My Container — Multi-Stage Container Identification (Edge AI)**  
   - Fisheye undistortion + oriented bounding box detection + crop pairing logic.
   - OCR with PaddleOCR + ISO 6346 check-digit validation + prefix-correction heuristics.
   - Real-time serial/API integration on edge devices for robust container ID capture.

2. **Bangla ANPR (Automatic Number Plate Recognition) — Real-Time Pipeline**
   - YOLO (OBB) plate detection + tracking (ByteTrack/BoxMOT) + ROI gating.
   - Bengali OCR (PaddleOCR) with language-specific dictionaries + format validation + confidence voting.
   - Event deduplication, rate limiting, and multi-camera entry/exit logic.

3. **Unilever Staircase Safety — Pose-Based Compliance**  
   - YOLO person detection + MediaPipe Pose reasoning for handrail usage & phone-use detection.
   - Temporal state stabilization, evidence capture, and API posting via decoupled watcher services.

4. **Factory Safety & Compliance Platform (Intrusion, PPE, Safety Violations, Throwing Detection)**  
   - Multi-camera detection/tracking + ROI masks + hysteresis/persistence logic.
   - Evidence-backed alerts with SQLite-based logging per camera and cooldown control.

5. **AI SOP Checker (Real-time SOP Compliance Auditing System)**  
   - Multi-process RTSP pipeline with ROI logic, snapshot evidence generation, and API reporting.
   - Multiple SOP modules (barcode scan, weighing behavior, moisture check, layer-by-layer check) with persistent state files.

6. **Smart Space Monitoring — Retail Intelligence CV Platform**  
   - Footfall analytics, customer–bike interaction, employee vs customer desk classification (zone hysteresis + sessions).
   - Identity persistence + CRM capture (face/upper/full-body crops) and KPI analytics (service delay, time-to-interaction).

7. **Counterfeit Detection (Hybrid CV + DL)**  
   - Watermark authenticity checks using classical CV + OCR verification (CLAHE + threshold search).
   - YOLO-based counterfeit classifier deployed via Streamlit with logging and batch inference support.

8. **Crowd / Mob Detection (Depth-Aware Analytics)**  
   - YOLO multi-class detection + DeepSORT tracking + monocular depth estimation (Depth-Anything-V2).
   - Spatial clustering + heatmap smoothing + escalation logic (weapon-aware) for public-safety scenarios.

---

### 🎓 Academic Projects:
     
1. **[BlockMedix AI: Decentralized Healthcare Management System](https://github.com/rafi0020/BlockMedix_AI)**  
   - Blockchain-powered healthcare platform integrated with AI diagnostics.
   - Features secure patient record storage, smart contracts, and real-time disease diagnostics.

2. **[Smart Dining: Caloric Display for Bangladeshi Restaurants](https://github.com/rafi0020/Smart_Dining_Caloric_Display)**  
   - Developed an AI-based system to estimate the caloric content of Bangladeshi dishes.
   - Integrated regression models with a user-friendly interface for real-time caloric prediction.

3. **Predicting Physical Activity Levels Using Machine Learning**  
   - Explored Logistic Regression, Decision Tree, and Random Forest models to predict activity levels.
   - Achieved 78.02% accuracy using Random Forest with advanced feature selection.

---

### 🛠 Skills and Tools:
- **Programming**: Python (Advanced), SQL, C.
- **Libraries**: TensorFlow, PyTorch, Pandas, NumPy, Matplotlib, Scikit-learn.
- **Tools**: Git, Jupyter Notebook, Audacity, Adobe Photoshop, Canva.
- **Web Development**: HTML, CSS, JavaScript.

### Machine Learning & AI
- **Deep Learning Architectures**: CNNs, Vision Transformers, DenseNet, GRU.
- **Applications**: Mental health diagnostics, caloric estimation, skin disease classification.
- **Specializations**:
  - Data augmentation techniques (SpecAugment, Gaussian noise, random erasing).
  - Transfer learning and ensemble methods for deep learning.
  - Explainable AI (XAI) for model interpretation.

### Computer Vision Systems Engineering
- **Core**: Object Detection | Object Tracking | OCR Pipelines | Semantic Segmentation | Pose-Based Reasoning | Depth-Aware Reasoning  
- **Frameworks/Tooling**: OpenCV | Ultralytics YOLO | PaddleOCR | MediaPipe | DeepSORT | ByteTrack / BoxMOT | Streamlit  
- **Production**: RTSP Pipelines | Multi-Process / Multi-Threaded Systems | ROI Masking | Temporal Hysteresis | Evidence Generation | API Integration | SQLite Logging | Edge Deployment Concepts | Validation-Driven Postprocessing

---

## 📈 GitHub Stats

![GitHub Stats](images/userstats.svg)


## 📫 Connect with Me

[![LinkedIn](https://img.shields.io/badge/-LinkedIn-333333?style=flat&logo=linkedin)](https://www.linkedin.com/in/rafi009)
[![Google Scholar](https://img.shields.io/badge/-Google_Scholar-333333?style=flat&logo=google-chrome)](https://scholar.google.com/citations?user=ORj6wioAAAAJ&hl=en)
[![Portfolio](https://img.shields.io/badge/-Portfolio-333333?style=flat&logo=about.me)](https://www.rafiulislam.me)

---

⭐ Thank you for visiting my profile! If you’re working on **computational healthcare**, **voice/speech ML**, or **safety-critical computer vision**, feel free to connect—I am always eager to collaborate on innovative research projects and explore cutting-edge technologies.
