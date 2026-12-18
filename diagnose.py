import argparse
import re
import pandas as pd
from datasets import load_dataset
from openai import OpenAI
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser()   # this is to set up  command line arguments for the script
parser.add_argument("--n", type=int, default=10)
parser.add_argument("--model", default="llama3.2")
args = parser.parse_args()

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama") # the OpenAI client is initialized with the base URL and API key for the Ollama API
data = load_dataset("gretelai/symptom_to_diagnosis", split="test")  #this line loads the dataset from the Hugging Face library
data = data.shuffle(seed=42).select(range(min(args.n, len(data)))) #basically just randomizes the dataset and questions 
diseases = sorted(set(load_dataset("gretelai/symptom_to_diagnosis", split="train")["output_text"]))
print(len(diseases), "diseases")


def getanswer(prompt): # this function will send the prompt to the model and get the answer back from the model
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


results = [] # array for results of the predictions made by the mode for each question chosen from the dataset 


for i, item in enumerate(data): #used AI to help me with this loop, basically what this loop does is it will go through the dataset and send the questions to the model and get the answers back from the model
    prompt = (
        "A patient describes their symptoms:\n\n" + item["input_text"] + "\n\n"
        "Which one of these diseases is most likely?\n" + "\n".join(diseases) + "\n\n"
        "Reply in exactly this format:\n"
        "Diagnosis: one disease from the list\n"
        "Confidence: a number from 0 to 100"
    )
    reply = getanswer(prompt)

    diagnosis = re.search(r"diagnosis\s*:\s*(.+)", reply, re.I) # this line will search the reply from the model for the diagnosis and confidence score using regular expressions
    answer = diagnosis.group(1).lower() if diagnosis else reply.lower()  # answer will be the the model's response in a form of a diagnosis 

    matches = [d for d in diseases if d in answer] # this will check if the answer from the model is in the list of diseases and if so it will add it to the matches array


    prediction = max(matches, key=len) if matches else "invalid" # this line will check if there are any matches and if so it will take the longest match as the prediction

    conf = re.search(r"confidence\s*:\s*\D*(\d{1,3})", reply, re.I)
    confidence = min(int(conf.group(1)), 100) if conf else None # this line will check if there is a confidence score in the reply from the model and then take the confidence score 

    results.append({
        "description": item["input_text"],
        "truth": item["output_text"],
        "prediction": prediction,
        "confidence": confidence,
        "raw_reply": reply,
    }) # basically just sets up the results array with all the different components 
    print("Case", i + 1, "of", len(data))

df = pd.DataFrame(results) # I make this dataframe to get all the results 
df["correct"] = df["truth"] == df["prediction"] # just checks if the pred from the model is correct and then adds it to the data 
df["confident_wrong"] = (~df["correct"]) & (df["confidence"] >= 80) 
df.to_csv("diagnosis_results.csv", index=False) # this just converts the results to a csv file 
df[~df["correct"]].to_csv("diagnosis_mistakes.csv", index=False) 

#for the following lines I used AI to help me with the calculations and printing of the results
total = len(df) 
baseline = df["truth"].value_counts(normalize=True).max()
print("\nCases:", total)
print("Accuracy:", round(df["correct"].mean() * 100, 1), "%  (", int(df["correct"].sum()), "of", total, ")")
print("Macro F1:", round(f1_score(df["truth"], df["prediction"], labels=diseases, average="macro", zero_division=0), 3))
print("Always guess the most common disease:", round(baseline * 100, 1), "%")
print("Random guess among", len(diseases), "diseases:", round(100 / len(diseases), 1), "%")
print("Invalid replies:", int((df["prediction"] == "invalid").sum()))

wrongconfidence = df[~df["correct"]]
#these lines prints the average CF score when the model was right/wrong as well as numbers for wrong answers with a confidence score of 80 or higher

print("\nAverage confidence when right:", round(df[df["correct"]]["confidence"].mean(), 1))
print("Average confidence when wrong:", round(wrongconfidence["confidence"].mean(), 1))
print("Wrong answers with confidence 80+:", int(df["confident_wrong"].sum()), "of", len(wrongconfidence))


#this will print the accuracy for each disease in the dataset

print("\nAccuracy for each disease:")
print((df.groupby("truth")["correct"].mean() * 100).round(1).sort_values().to_string())


# this will print the mixups with the diseases for the diagnoses 
print("\nMost common mix-ups (real disease -> model's answer):")
print(wrongconfidence.groupby(["truth", "prediction"]).size().sort_values(ascending=False).head(5).to_string())
