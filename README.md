# 🔢 Handwritten Digit Recognition (0–9)

An end-to-end handwritten digit classifier (**0–9**) trained on **264 custom phone-captured paper crops** rather than clean MNIST scans. Compares a scratch CNN baseline (**v1**) against a frozen **MobileNetV2** transfer-learning model (**v2**), and ships with a Colab test notebook, a **Streamlit** UI, a **Docker** setup, and a full XeLaTeX technical report.

**Author:** Pranav Shankarrao Narwade  
GitHub · LinkedIn · Dataset & Models (Google Drive — Viewer)

---

## 📌 Navigation

- [Highlights & Results](#-highlights--results)
- [Live Streamlit Checks](#-live-streamlit-checks-docker-on-localhost8501)
- [Screenshots](#-screenshots)
- [Dataset Split](#-dataset-split-not-committed-to-git)
- [Repository Structure](#-repository-structure)
- [Quickstart](#-quickstart-docker--recommended)
- [Documentation](#-documentation)

---

## 🚀 Highlights & Results

| Aspect | Model v1 (Scratch CNN) | Model v2 (MobileNetV2) |
| :--- | :--- | :--- |
| **Input** | `28x28x1` grayscale (`[0, 1]`) | `128x128x3` RGB (`[-1, 1]` via `preprocess_input`) |
| **Backbone** | 2× Conv2D + MaxPool (105,866 params) | ImageNet MobileNetV2 (`include_top=False`, frozen) |
| **Outcome** | ~0.33 val acc (collapsed toward `8`) | **0.975** peak val acc · **1.00** test acc (40 imgs, loss `0.1083`) |
| **Artifact** | `model_v1.keras` | `model_v2_mobilenetv2.keras` |

### 🧪 Live Streamlit Checks (Docker on `localhost:8501`)

| Image | Predicted | Confidence | Top-3 Runners-Up |
| :--- | :---: | :---: | :--- |
| `test1.jpeg` | **1** | 97.72% | `7` (1.77%), `5` (0.21%) |
| `test2.jpeg` | **6** | 52.49% | `0` (16.29%), `9` (16.02%) |
| `test3.jpeg` | **5** | 79.47% | `6` (7.26%), `9` (3.22%) |

### 📸 Screenshots

| Digit 1 | Digit 6 | Digit 5 |
| :---: | :---: | :---: |
| ![Digit 1](Result%20Screenshot/app%20result%20Screenshots/Digit%201%20recognized.png) | ![Digit 6](Result%20Screenshot/app%20result%20Screenshots/Digit%206.png) | ![Digit 5](Result%20Screenshot/app%20result%20Screenshots/Digit%205%20Recognized.png) |

---

## 📊 Dataset Split (Not Committed to Git)

Hosted publicly in Google Drive (Viewer access) to keep the repository lightweight:

- **Total:** 264 custom crops → **184 train (70%)** / **40 val (15%)** / **40 test (15%)** (stratified, `seed=42`, augmentation applied only on the fly to training batches).
- **Class counts:** Digit `1` has 48 raw images; digits `0` and `2–9` have 24 raw images each.

---

## 📁 Repository Structure

```text
handwritten-digit-recognition-mobilenetv2/
├── Result Screenshot/
│   ├── Result of Test in Notebook/
│   │   └── result 5.png
│   └── app result Screenshots/
│       ├── Digit 1 recognized.png
│       ├── Digit 5 Recognized.png
│       └── Digit 6.png
├── .gitignore
├── Dockerfile
├── Handwritten_Digit_Recognition_Report.pdf
├── app.py
├── model_v1.keras
├── model_v2_mobilenetv2.keras
├── requirements.txt
└── test_your_digit.ipynb
```

---

## 🐳 Quickstart (Docker — Recommended)

**1.** Start Docker Desktop.

**2.** Clone the repository and open a terminal in the repo folder:

```bash
git clone https://github.com/PranaVNarwade04/handwritten-digit-recognition-mobilenetv2.git
cd handwritten-digit-recognition-mobilenetv2
```

**3.** Build and run the container:

```bash
docker build -t digit-recognizer .
docker run --rm -p 8501:8501 digit-recognizer
```

**4.** Open [http://localhost:8501](http://localhost:8501) and upload a cropped single-digit image.

---

## 📚 Documentation

- **Full methodology, TikZ data-flow/workflow diagrams, architecture notes, and troubleshooting:** [Handwritten_Digit_Recognition_Report.pdf](Handwritten_Digit_Recognition_Report.pdf)
- **Interactive Colab upload check:** [test_your_digit.ipynb](test_your_digit.ipynb)
