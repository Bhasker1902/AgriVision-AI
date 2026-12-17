
import os

base_path = "processed_dataset"

total_images = 0

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()} DATASET")
    split_path = os.path.join(base_path, split)

    split_total = 0

    for class_name in sorted(os.listdir(split_path)):
        class_path = os.path.join(split_path, class_name)

        if os.path.isdir(class_path):
            count = len([
                f for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

            print(f"{class_name}: {count}")
            split_total += count

    print("Total:", split_total)
    total_images += split_total

print("\nTOTAL PROCESSED IMAGES:", total_images)
