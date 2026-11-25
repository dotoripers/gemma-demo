"""로그인용 계정 2개를 만들거나 비밀번호를 바꿉니다. (이 시스템은 계정이 정확히 2개만 존재합니다.)

사용법
  python manage_users.py             계정 2개를 새로 만듭니다 (기존 users.json은 덮어씁니다)
  python manage_users.py passwd ID   기존 계정 하나의 비밀번호만 바꿉니다

비밀번호는 해시로만 저장되며, 입력할 때 화면에 보이지 않습니다.
"""
import getpass
import json
import os
import re
import sys

from werkzeug.security import generate_password_hash

USERS_FILE = os.getenv("USERS_FILE", "./users.json")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 8


def validate_id(user_id):
    if not isinstance(user_id, str) or not ID_RE.match(user_id):
        raise ValueError("ID는 영문, 숫자, '_', '.', '-'만 쓸 수 있고 3~32자여야 합니다.")
    return user_id


def validate_password(user_id, password):
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"비밀번호는 {MIN_PASSWORD_LENGTH}자 이상이어야 합니다.")
    if len(password) > 256:
        raise ValueError("비밀번호는 256자 이하여야 합니다.")
    if password.lower() == user_id.lower():
        raise ValueError("비밀번호는 ID와 달라야 합니다.")
    return password


def _save(path, users):
    """임시 파일에 쓴 뒤 교체합니다. 파일 권한은 본인만 읽고 쓸 수 있게(600) 합니다."""
    tmp_path = path + ".tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump({"users": users}, file, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    os.chmod(path, 0o600)


def write_users(path, pairs):
    """pairs = [(ID, 비밀번호), (ID, 비밀번호)] 를 검사한 뒤 해시로 저장합니다."""
    if len(pairs) != 2:
        raise ValueError("계정은 정확히 2개여야 합니다.")
    ids = [validate_id(user_id) for user_id, _ in pairs]
    if len({user_id.lower() for user_id in ids}) != 2:
        raise ValueError("두 ID는 서로 달라야 합니다. (대소문자만 다른 ID도 같은 것으로 봅니다)")
    users = []
    for user_id, password in pairs:
        validate_password(user_id, password)
        users.append({"id": user_id, "password_hash": generate_password_hash(password)})
    _save(path, users)


def change_password(path, user_id, new_password):
    with open(path, "r", encoding="utf-8") as file:
        users = json.load(file)["users"]
    for entry in users:
        if entry["id"] == user_id:
            validate_password(user_id, new_password)
            entry["password_hash"] = generate_password_hash(new_password)
            _save(path, users)
            return
    raise ValueError(f"'{user_id}' 계정이 없습니다. (현재 계정: {', '.join(e['id'] for e in users)})")


def _ask_password(label):
    while True:
        first = getpass.getpass(f"{label} 비밀번호 ({MIN_PASSWORD_LENGTH}자 이상): ")
        if first != getpass.getpass("  한 번 더 입력: "):
            print("  두 번 입력한 비밀번호가 다릅니다. 다시 입력하세요.")
            continue
        return first


def main(argv):
    if len(argv) == 3 and argv[1] == "passwd":
        try:
            change_password(USERS_FILE, argv[2], _ask_password(argv[2]))
        except (OSError, ValueError, KeyError) as exc:
            print(f"실패: {exc}")
            return 1
        print("비밀번호를 바꿨습니다.")
        return 0
    if len(argv) != 1:
        print(__doc__)
        return 1
    if os.path.exists(USERS_FILE) and input(f"{USERS_FILE} 이(가) 이미 있습니다. 덮어쓸까요? (yes 입력): ").strip() != "yes":
        print("취소했습니다.")
        return 1
    pairs = []
    for number in (1, 2):
        while True:
            user_id = input(f"계정 {number}의 ID: ").strip()
            try:
                validate_id(user_id)
                break
            except ValueError as exc:
                print(f"  {exc}")
        pairs.append((user_id, _ask_password(user_id)))
    try:
        write_users(USERS_FILE, pairs)
    except ValueError as exc:
        print(f"실패: {exc}")
        return 1
    print(f"{USERS_FILE} 에 계정 2개를 저장했습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
