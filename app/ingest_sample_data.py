import os
import csv

def create_sample():
    root = os.path.join(os.path.dirname(__file__), "..")
    data_dir = os.path.join(root, "sample_data")
    os.makedirs(data_dir, exist_ok=True)
    data_path = os.path.join(data_dir, "clinical_notes_sample.csv")
    if not os.path.exists(data_path):
        with open(data_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["note"])
            writer.writerow(["Patient has mild cough and cold symptoms."])
            writer.writerow(["No severe chest pain reported."])
            writer.writerow(["Patient reports occasional dizziness after medication."])
    return data_path
