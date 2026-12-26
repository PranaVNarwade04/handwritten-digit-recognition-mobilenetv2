Handwritten Digit Recognition (0-9)
====================================

Author: Pranav Shankarrao Narwade
GitHub: https://github.com/PranaVNarwade04
LinkedIn: https://www.linkedin.com/in/pranav-narwade-788319442
Dataset & Models (Google Drive, Viewer): https://drive.google.com/drive/folders/1lcvKFrFIvizNIF9YVyxPLERz8RKcudME?usp=sharing

Overview
--------
End-to-end handwritten digit classifier (0-9) trained on 264 custom phone-captured
paper crops (184 train / 40 val / 40 test) rather than clean MNIST scans.
- Model v1 (model_v1.keras): Scratch CNN on 28x28 grayscale (~0.33 val acc, collapsed to 8).
- Model v2 (model_v2_mobilenetv2.keras): Frozen MobileNetV2 backbone on 128x128 RGB
  (0.975 peak val acc, 1.00 test acc on 40 images, 0.1083 loss).
- Serving: Streamlit UI (app.py), Colab upload notebook (test_your_digit.ipynb),
  and Docker container (digit-recognizer).

Folder Structure
----------------
HandWritten Digit Recognition/
|-- Result Screenshot/
|-- Test Samples/
|-- app.py
|-- Dockerfile
|-- Handwritten_Digit_Recognition_Report.pdf
|-- model_v1.keras
|-- model_v2_mobilenetv2.keras
|-- requirements.txt
|-- test_your_digit.ipynb

Run with Docker (Recommended)
-----------------------------
1. Start Docker Desktop.
2. Open PowerShell in the project folder:
   cd "C:\Users\user\Desktop\Project\HandWritten Digit Recognition"
3. Build and run:
   docker build -t digit-recognizer .
   docker run --rm -p 8501:8501 digit-recognizer
4. Open http://localhost:8501 in your browser.

Sample Streamlit Results (Unseen Crops)
---------------------------------------
- test1.jpeg -> Digit 1 (97.72%)
- test2.jpeg -> Digit 6 (52.49%)
- test3.jpeg -> Digit 5 (79.47%)

