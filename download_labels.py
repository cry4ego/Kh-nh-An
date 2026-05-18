import requests
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
response = requests.get(url)
with open("imagenet_classes.txt", "w", encoding="utf-8") as f:
    f.write(response.text)
print("Đã tải imagenet_classes.txt")