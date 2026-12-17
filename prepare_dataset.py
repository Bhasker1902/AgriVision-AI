
import pandas as pd
from PIL import Image
from io import BytesIO
import os

labels = {
    8: "Pepper_Bacterial_spot",
    9: "Pepper_healthy",
    10: "Potato_Early_blight",
    11: "Potato_Late_blight",
    12: "Potato_healthy",
    13: "Tomato_Bacterial_spot",
    14: "Tomato_Early_blight",
    15: "Tomato_Late_blight",
    16: "Tomato_Leaf_Mold",
    17: "Tomato_Septoria_leaf_spot",
    18: "Tomato_Spider_mites",
    19: "Tomato_Target_Spot",
    20: "Tomato_YellowLeaf_Curl_Virus",
    21: "Tomato_Mosaic_virus",
    22: "Tomato_healthy"
}

splits = {
    "train": "train-00000-of-00001.parquet",
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet"
}

for split, filename in splits.items():
    print(f"\nProcessing {split} dataset...")

    df = pd.read_parquet(os.path.join("dataset", filename))
    counts = {}

    for row in df.itertuples(index=False):
        label_id = row.label

        if label_id not in labels:
            continue

        class_name = labels[label_id]
        output_dir = os.path.join("processed_dataset", split, class_name)
        os.makedirs(output_dir, exist_ok=True)

        image_bytes = row.image["bytes"]

        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        count = counts.get(class_name, 0)
        image.save(os.path.join(output_dir, f"image_{count:05d}.jpg"), quality=95)

        counts[class_name] = count + 1

    print("Images extracted:", sum(counts.values()))

print("\nDataset preparation completed!")
