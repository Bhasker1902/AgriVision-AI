
import pandas as pd

df = pd.read_parquet("dataset/train-00000-of-00001.parquet")

labels = {
    0: "Apple___Apple_scab",
    1: "Apple___Black_rot",
    2: "Apple___Cedar_apple_rust",
    3: "Apple___healthy",
    4: "Corn___Cercospora_leaf_spot",
    5: "Corn___Common_rust",
    6: "Corn___Northern_Leaf_Blight",
    7: "Corn___healthy",
    8: "Pepper___Bacterial_spot",
    9: "Pepper___healthy",
    10: "Potato___Early_blight",
    11: "Potato___Late_blight",
    12: "Potato___healthy",
    13: "Tomato___Bacterial_spot",
    14: "Tomato___Early_blight",
    15: "Tomato___Late_blight",
    16: "Tomato___Leaf_Mold",
    17: "Tomato___Septoria_leaf_spot",
    18: "Tomato___Spider_mites",
    19: "Tomato___Target_Spot",
    20: "Tomato___YellowLeaf_Curl_Virus",
    21: "Tomato___Mosaic_virus",
    22: "Tomato___healthy"
}

print("CROP DISEASE COUNTS\n")

counts = df["label"].value_counts().sort_index()

for label_id, count in counts.items():
    print(f"{label_id} - {labels[label_id]}: {count}")

print("\nTOTAL TRAINING IMAGES:", len(df))
