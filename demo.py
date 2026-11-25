import sys
import codecs
from llama_cpp import Llama

# 1. 터미널 출력 예외 처리 설정
sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

MODEL_PATH = "/home/nomin/gemma-4-E2B-it-Q4_0.gguf"

print("모델을 로딩 중입니다... (약 5~10초 소요)")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=8096,
    n_threads=4,      # 라즈베리파이 5 4코어 활용
    verbose=False
)

print("\n==========================================")
print("     Gemma-4-2B-it CLI Demo Platform      ")
print("   (종료하려면 'exit' 또는 'quit' 입력)    ")
print("==========================================\n")

while True:
    try:
        user_input = input("사용자 > ")
        if not user_input.strip():
            continue
        if user_input.strip().lower() in ["exit", "quit"]:
            print("시연을 종료합니다.")
            break

        prompt = f"<start_of_turn>user\n{user_input}<end_of_turn>\n<start_of_turn>model\n"

        print("Gemma > ", end="", flush=True)

        stream = llm(
            prompt,
            max_tokens=8096,
            stop=["<end_of_turn>"],
            stream=True
        )

        # UTF-8 바이트 조각을 안전하게 조립하는 증분 디코더
        decoder = codecs.getincrementaldecoder('utf-8')(errors='ignore')

        for chunk in stream:
            text = chunk["choices"][0]["text"]
            
            # 문자열을 바이트로 재변환 후, 완전한 UTF-8 문자가 될 때만 출력
            raw_bytes = text.encode('utf-8', errors='ignore')
            decoded_text = decoder.decode(raw_bytes, final=False)
            
            if decoded_text:
                print(decoded_text, end="", flush=True)

        # 잔여 바이트 비우기
        remainder = decoder.decode(b'', final=True)
        if remainder:
            print(remainder, end="", flush=True)
            
        print("\n")

    except KeyboardInterrupt:
        print("\n시연을 종료합니다.")
        break
    except Exception as e:
        print(f"\n[오류 발생]: {e}\n")
