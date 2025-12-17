import csv
import os
import requests
from urllib.parse import urlparse

test_data = {}

with open('test_data.tsv', 'r', encoding='utf-8') as tsv_file:
    reader = csv.DictReader(tsv_file, delimiter='\t')

    for row in reader:
        test_data[row['INPUT:image']] = None

data = {}

with open('aggregated_results.tsv', 'r', encoding='utf-8') as tsv_file:
    reader = csv.DictReader(tsv_file, delimiter='\t')

    for row in reader:
        image_url = row['INPUT:image']
        result = row['OUTPUT:result']

        if image_url in test_data:
            continue

        data[image_url] = result

images_dir = 'images'
os.makedirs(images_dir, exist_ok=True)

gt_data = []

idx = 0

for image_url, result in data.items():
    if image_url in test_data:
        continue

    parsed_url = urlparse(image_url)
    filename = str(idx).zfill(4) + '.jpg'
    local_path = os.path.join(images_dir, filename)

    try:
        response = requests.get(image_url, timeout=10)
        if response.status_code == 200:
            with open(local_path, 'wb') as img_file:
                img_file.write(response.content)
            print(f"Скачано: {filename}")
        else:
            print(f"Ошибка загрузки {filename}: {response.status_code}")
    except Exception as e:
        print(f"Ошибка при загрузке {filename}: {e}")
        continue

    class_id = 1 if result.upper() == 'TRUE' else 0

    gt_data.append({
        'filename': filename,
        'class_id': class_id
    })

    idx += 1

with open('gt.csv', 'w', newline='', encoding='utf-8') as csv_file:
    fieldnames = ['filename', 'class_id']
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(gt_data)
