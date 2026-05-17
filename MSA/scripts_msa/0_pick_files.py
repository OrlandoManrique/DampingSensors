import os
import shutil

# base directory
base_dir = r"C:\Users\ormo1\Downloads\Orlando_MSA1_V2"

# output path
target_dir = r"C:\Users\ormo1\Documents\Sensors-data\MSA\msa1_v2\machine_data\raw_machine_data"
os.makedirs(target_dir, exist_ok=True)

# loop through all subfolders
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.endswith(".Stop.csv"):
            source_path = os.path.join(root, file)
            target_path = os.path.join(target_dir, file)

            # handle duplicate filenames
            if os.path.exists(target_path):
                base, ext = os.path.splitext(file)
                counter = 1
                while os.path.exists(target_path):
                    new_name = f"{base}_{counter}{ext}"
                    target_path = os.path.join(target_dir, new_name)
                    counter += 1

            shutil.copy2(source_path, target_path)
            print(f"Copied: {source_path} → {target_path}")

print("Done.")