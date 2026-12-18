# CS-541-Final-Project
Aditya Patel CS541 Final Project

 How Accurately Does AI Answer Medical Research Questions? Testing Llama 3.2

 **What I tested**
1. **PubMedQA accuracy (Run 1):** 200 random questions from PubMedQA `pqa_labeled`, answered yes/no/maybe, with and without the abstract.
2. **Likely hallucinations (Run 2):** the same 200 questions, but the model also gives a confidence score (0-100) and, with the abstract, a supporting quote. A wrong answer with confidence of 80 or more counts as "confident and wrong". A wrong answer is only a rough example for a hallucination, since PubMedQA has no hallucination labels.
3. **Disease identification:** 212 symptom descriptions with 22 possible diseases.

**Files and What they do**: 
cs541project.py: Run 1. Asks Llama 3.2 the 200 PubMedQA questions with and without the abstract. Writes `pubmedqa_results.csv`, `scores.csv`, `mistakes.csv`. |
analyze.py: Reads `pubmedqa_results.csv`. Prints accuracy, 95% Wilson intervals, precision/recall/F1, confusion tables, the always-yes baseline, and more. Writes `examples.csv`, `accuracy.png`, `answers.png`
hallucination.py: Run 2. Same 200 questions with confidence scores. 
diagnose.py: Disease identification on the symptom dataset. 

**Setup**
1. Install Python 3 and [Ollama](https://ollama.com).
2. Install packages: `pip install -r requirements.txt`
3. Download the model: `ollama pull llama3.2` (make sure the Ollama app is running on your terminal)

**How to Run the Code**
python cs541project.py --n 200
python analyze.py
python hallucination.py --n 200
python diagnose.py --n 212

Note: Use --n 10 to do a test run because when you run 200 samples, it takes long. 

**Data**

PubMedQA: (`qiaojin/PubMedQA`, `pqa_labeled`, MIT license): Jin et al., 2019. https://aclanthology.org/D19-1259/
Symptom to diagnosis: (`gretelai/symptom_to_diagnosis`, Apache-2.0): Gretel.ai, adapted from the Symptom2Disease dataset on Kaggle. https://huggingface.co/datasets/gretelai/symptom_to_diagnosis

**Important Note When Running the Files**: 
The model is Llama 3.2 running  through Ollama at temperature 0. The random sample uses seed 42.
Use requirements.txt to make sure you have all Python packages. 

I wrote these scripts with some help from Claude(I put it in the comments where I used it) and it also helped me with fixing syntax errors and the test runs. I ran every script and checked the results myself.

