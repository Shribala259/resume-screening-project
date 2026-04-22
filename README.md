# ResumeIQ — Resume Screening Web Application
### Complete Beginner's Guide

---

## 📁 Project Folder Structure

```
resume_screener/           ← Root folder of your project
│
├── app.py                 ← Flask web server (main backend file)
├── train_model.py         ← Script to train & save your ML model
├── requirements.txt       ← Python packages to install
├── README.md              ← This file
│
├── UpdatedResumeDataset.csv  ← Your training data (copy it here)
│
├── model/                 ← Auto-created after training
│   ├── clf.pkl            ← Saved classifier
│   ├── tfidf.pkl          ← Saved TF-IDF vectorizer
│   └── category_mapping.pkl  ← Label decoder
│
└── templates/
    └── index.html         ← The web page (HTML + CSS + JS)
```

---

## ✅ Step-by-Step Setup

### Step 1 — Install Python
Make sure Python 3.8+ is installed.
Open a terminal and type:
```
python --version
```
If you see Python 3.x.x, you are good. Otherwise download Python from https://python.org

---

### Step 2 — Create a Virtual Environment (Recommended)
A virtual environment keeps your project's packages separate from other projects.
```
# Open terminal inside your resume_screener folder
python -m venv venv

# Activate it:
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```
You will see `(venv)` at the start of your terminal line — that means it's active.

---

### Step 3 — Install Required Packages
```
pip install -r requirements.txt
```
This installs Flask, scikit-learn, pdfplumber, and all other dependencies.

---

### Step 4 — Copy Your Dataset
Copy your `UpdatedResumeDataset.csv` file into the `resume_screener/` folder.
It must be in the same folder as `train_model.py`.

---

### Step 5 — Train the Model (Run ONCE)
```
python train_model.py
```
This will:
- Load the dataset
- Clean the resume text
- Train the KNN classifier
- Save the model to the `model/` folder

You should see output like:
```
Loading dataset...
  ✓ Loaded 962 resumes across 25 categories
Cleaning resume text...
  ✓ Cleaning done
...
✅ All files saved successfully:
   model/clf.pkl
   model/tfidf.pkl
   model/category_mapping.pkl
```

You only need to run this once (or again if you retrain).

---

### Step 6 — Start the Web Application
```
python app.py
```
You should see:
```
* Running on http://127.0.0.1:5000
```

---

### Step 7 — Open in Browser
Go to: http://127.0.0.1:5000

You will see the ResumeIQ web interface!
- Upload a PDF or TXT resume
- Click "Classify Resume"
- The predicted job category appears instantly

---

## 🔍 How It Works (Code Explanation)

### train_model.py
1. Reads the CSV dataset
2. Cleans each resume (removes URLs, symbols, emojis, etc.)
3. Encodes category names into numbers (LabelEncoder)
4. Converts text to numbers using TF-IDF
5. Trains a KNeighborsClassifier
6. Saves model files as .pkl (pickle) files

### app.py
1. Loads the saved model files on startup
2. Provides two routes:
   - `GET /` → Shows the HTML page
   - `POST /predict` → Receives uploaded file, extracts text, runs prediction, returns result as JSON
3. The HTML page uses JavaScript to send the file and display the result

### templates/index.html
- Pure HTML + CSS + JavaScript (no extra frontend framework needed)
- Drag-and-drop file upload
- Sends file to `/predict` via JavaScript fetch API
- Displays the result without refreshing the page

---

## ❗ Common Errors & Fixes

### "No module named flask"
```
pip install -r requirements.txt
```
Make sure your virtual environment is activated first.

### "Model files not found"
Run the training script first:
```
python train_model.py
```

### "No module named pdfplumber"
```
pip install pdfplumber
```

### PDF shows empty text
Some PDFs are image-based (scanned). pdfplumber can only extract text from digital PDFs. For scanned PDFs you would need OCR (pytesseract).

### Port already in use
Another app is using port 5000. Run Flask on a different port:
```python
app.run(debug=True, port=5001)
```
Then open http://127.0.0.1:5001

---

## 🌐 Deployment to the Internet

### Option A — Render.com (Free, Recommended for Beginners)
1. Create a free account at https://render.com
2. Push your project to GitHub (all files including model/ folder)
3. On Render, click "New Web Service"
4. Connect your GitHub repository
5. Set:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
6. Click Deploy!

### Option B — Railway.app
1. Sign up at https://railway.app
2. Create a new project → Deploy from GitHub
3. Railway auto-detects Flask apps
4. Add a `Procfile` in the root:
   ```
   web: gunicorn app:app
   ```

### Important note before deploying:
Add this to the bottom of app.py (replace the existing `if __name__ == "__main__":` block):
```python
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
```

---

## 🧪 Testing with a Sample Resume
Create a file called `test_resume.txt` with this content:
```
I am a Python developer with 3 years of experience in Django, Flask, REST APIs,
pandas, numpy, and machine learning. I have worked on data pipelines, automated
testing, and deployed applications on AWS. I hold a degree in Computer Science.
```
Upload it in the app — it should predict "Python Developer".

---

## 📦 Supported Job Categories
Advocate, Arts, Automation Testing, Blockchain, Business Analyst,
Civil Engineer, Data science, Database, DevOps Engineer, Dotnet Developer,
ETL Developer, Electrical Engineering, HR, Hadoop, Health and fitness,
Java Developer, Mechanical engineer, Network Security Engineer,
Operations Manager, PWO, Python Developer, SAP Engineer, Sales, Testing,
Web Designing
