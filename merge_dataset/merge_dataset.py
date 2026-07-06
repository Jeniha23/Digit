import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

for split in ["train", "test"]:

    source = os.path.join(BASE_DIR, split)
    destination = os.path.join(BASE_DIR, f"merged_{split}")

    # Create destination folders
    for digit in range(10):
        os.makedirs(os.path.join(destination, str(digit)), exist_ok=True)

    # Merge each member
    for member in os.listdir(source):

        member_path = os.path.join(source, member)

        if not os.path.isdir(member_path):
            continue

        print(f"Merging {split} -> {member}")

        for digit in range(10):

            src = os.path.join(member_path, str(digit))
            dst = os.path.join(destination, str(digit))

            if not os.path.exists(src):
                continue

            count = len(os.listdir(dst))

            for file in os.listdir(src):

                src_file = os.path.join(src, file)

                if not os.path.isfile(src_file):
                    continue

                ext = os.path.splitext(file)[1]

                dst_file = os.path.join(dst, f"{count}{ext}")

                shutil.copy2(src_file, dst_file)

                count += 1

print("\n✅ Train and Test datasets merged successfully!")