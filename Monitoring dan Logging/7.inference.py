import json
import requests

# Konfigurasi endpoint prometheus_exporter
URL = "http://127.0.0.1:8000/predict"

# Membaca payload dari data uji (input.json)
with open("input.json", "r") as file:
    payload = json.load(file)

try:
    # Mengirim request ke endpoint serving
    response = requests.post(
    URL,
    json=payload,
    headers={"Content-Type": "application/json"}
    )

    # Untuk pengujian alerting jumlah_request melebihi 100
    
    # for i in range(150):
    #         response = requests.post(
    #         URL,
    #         json=payload,
    #         headers={"Content-Type": "application/json"}
    #         )

    print(f"Status Code: {response.status_code}")

    if response.status_code == 200:
        # Mencetak hasil prediksi
        print("\nPrediction Result:")
        print(json.dumps(response.json(), indent=4))
    else:
        print("\nError Response:")
        print(response.text)
# Menangani error request
except requests.exceptions.RequestException as e:
    print(f"Request failed: {e}")