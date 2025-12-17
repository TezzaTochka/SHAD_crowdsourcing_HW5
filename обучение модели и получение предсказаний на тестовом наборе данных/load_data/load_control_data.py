import csv
import os
import requests
from urllib.parse import urlparse


images_dir = 'images'
os.makedirs(images_dir, exist_ok=True)

with open('control_data.tsv', 'r', encoding='utf-8') as tsv_file:
    reader = csv.DictReader(tsv_file, delimiter='\t')

    for row in reader:
        image_url = row['INPUT:image']
        parsed_url = urlparse(image_url)
        filename = os.path.basename(parsed_url.path)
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
