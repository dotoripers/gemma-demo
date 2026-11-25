import os
import urllib.request

# 1. 파일 저장 경로 및 다운로드 URL 설정
folder_path = "/home/nomin/gemma-4-e2b-gguf"
mmproj_path = os.path.join(folder_path, "mmproj-F16.gguf")
url = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf"

os.makedirs(folder_path, exist_ok=True)

# 2. mmproj 파일 다운로드 실행
if not os.path.exists(mmproj_path):
    print("🚀 mmproj (비전 프로젝터) 파일 다운로드를 시작합니다...")
    urllib.request.urlretrieve(url, mmproj_path)
    print("✅ 다운로드 완료!")
else:
    print("💡 mmproj 파일이 이미 용량 내에 존재합니다.")

# 3. 다운로드 완료 파일 상태 확인
if os.path.exists(mmproj_path):
    size_mb = os.path.getsize(mmproj_path) / (1024 * 1024)
    print(f"📦 저장 경로: {mmproj_path} ({size_mb:.1f} MB)")
