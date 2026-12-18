import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import classification_report
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["yes", "no", "maybe"]   # these are the labels that we will be using
 
dataset = pd.read_csv("pubmedqa_results.csv")  #this is to load the csv file with the medical questions 
dataset["correct"] = dataset.truth == dataset.prediction

for condition, group in dataset.groupby("condition", sort=False):    #this loop groups the dataset by condition columns and calculates the accuracy
    correct = int(group.correct.sum())
    total = len(group)
    ci = binomtest(correct, total).proportion_ci(method="wilson")
    
    print(f"\n===== {condition.upper()} =====") # this prints the conditiion name 
    print(f"Accuracy: {correct}/{total} = {correct/total:.1%}  (95% CI: {ci.low:.1%} to {ci.high:.1%})")
    print("\nPrecision, recall and F1 for each answer:")
    print(classification_report(group.truth, group.prediction, labels=LABELS, digits=3, zero_division=0))
    print("Confusion table (rows = expert answer, columns = model answer):")
    print(pd.crosstab(group.truth, group.prediction))
# these lines print the accruacy, precision, recall, and F1 score for each condition in the dataset 

truth =  dataset.drop_duplicates("pubid").truth #this will get rid of duplicates from the dataset to ensure that each question is only counted once when calculating accuracy
print(f"\nBaseline (always answer '{truth.mode()[0]}'): {truth.value_counts(normalize=True).max():.1%}")

pairs = dataset.pivot(index="pubid", columns="condition", values="correct").astype(bool) #this will pivot the dataset to create a new dataframe with these 3 components
with_abstract = pairs["with abstract"] # this will make a new dataframe just for questions using the abstract and the other one will be without the abstract  
without_abstract = pairs["without abstract"]

helped = int((with_abstract & ~without_abstract).sum()) #this is counting # of questions that were answered correctly with the abstract
hurt = int((~with_abstract & without_abstract).sum()) #this is the opposite of the previous line, without the abstract

print (f"\nRight only with abstract: {helped}") #prints the number of questions with the abstract and without the abstract
print (f"Right only without abstract: {hurt}")
print (f"Right both times: {int((with_abstract & without_abstract).sum())}   Wrong both times: {int((~with_abstract & ~without_abstract).sum())}")

if helped + hurt:  # this condition is to check if the sum of these two are greater than 0, if so then it will run a binomtest 
    p = binomtest(helped, helped + hurt, 0.5).pvalue
    print(f"p-value: {p:.2g}")




print("\nAgreement beyond raw score:") #used AI to help me this part 
for condition, group in dataset.groupby("condition", sort=False):
    print(f"  {condition}: balanced accuracy {balanced_accuracy_score(group.truth, group.prediction):.1%}, " f"Cohen's kappa {cohen_kappa_score(group.truth, group.prediction):.3f}")
print("\nHow often was each answer was given (%):")
count = {"expert": truth.value_counts(normalize=True)}


for condition, group in dataset.groupby("condition", sort=False):  #this is make the dataset by condition and then count the number of times each answer was given 
    count[condition] = group.prediction.value_counts(normalize=True)

distance = pd.DataFrame(count).reindex(LABELS).fillna(0) * 100 #distance is a dataframe that will show the percentage of each answer given by the expert and the model for each condition
print(distance.round(1).to_string())

answers = dataset.pivot(index="pubid", columns="condition", values="prediction")#this will pivot the dataset to create a new dataframe with these 3 components
changed = (answers["with abstract"] != answers["without abstract"]).mean() #calculates the questions where the answer changed when abstracted was used or not 
print(f"\nAnswer that got changed when abstract was used: {changed:.1%} of questions")
length = dataset.question.str.split().str.len()
dataset["question_length"] = (length > length.median()).map({True: "longer", False: "shorter"})
print("\nAccuracy by question length:")
print((dataset.groupby(["question_length", "condition"]).correct.mean() * 100).round(1).to_string()) #this will print the accuracy by question length and condition in a table format


text = dataset.drop_duplicates("pubid").set_index("pubid")[["question", "truth"]] #text will get rid of duplicates 
examples = text.join(answers) #this will combine both dataframes into one 
examples["effect"] = ""
examples.loc[with_abstract & ~without_abstract, "effect"] = "fixed by abstract" #this will make a new column called effect and will show if the abstract affected the answer
examples.loc[~with_abstract & without_abstract, "effect"] = "broken by abstract" 
examples[examples.effect != ""].sort_values("effect").to_csv("examples.csv")
accuracy = dataset.groupby("condition", sort=False).correct.mean() * 100 #this will group dataset by the condition and calculate the accuracy 

plt.figure(figsize=(7, 4.5)) # used AI to help me with this part of the code, this will create a bar chart to show the accuracy of the model with and without the abstract
bars = plt.bar(accuracy.index, accuracy.values, color=["#0F766E", "#94A3B8"])
plt.bar_label(bars, fmt="%.1f%%")
base = truth.value_counts(normalize=True).max() * 100
plt.axhline(base, color="black", linestyle="--", label=f"Baseline {base:.1f}%")
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Llama 3.2 accuracy on PubMedQA")
plt.legend()
plt.tight_layout()
plt.savefig("accuracy.png", dpi=200)
ax = distance.plot.bar(figsize=(7, 4.5), rot=0, color=["#14262B", "#0F766E", "#94A3B8"])
ax.set_ylabel("Share of answers (%)")
ax.set_title("Expert answers vs. model answers")
plt.tight_layout()
plt.savefig("answers.png", dpi=200)

print("\nSaved accuracy.png, answers.png and examples.csv") #prints the name of files that were saved to the directory 
 