# Raspberry Pi Status Monitor

CPU 사용률/온도, 메모리, 루트 디스크, 가동 시간, 네트워크 누적량을 보여주는 Flask 대시보드입니다.

## 요구 사항
- Raspberry Pi OS/Linux, Python 3 및 `python3-venv`
- Tailscale 설치 및 로그인 완료

## 최초 설치
압축을 풀고 프로젝트 디렉터리에서 실행하세요.

```bash
sudo apt update
sudo apt install -y python3-venv
sudo bash setup.sh
```

설치 후 `pi-status-monitor.service`가 부팅 시 자동 실행됩니다. SSH로 계속 접속해 둘 필요가 없습니다. 설치 결과에 표시되는 `http://100.x.y.z:8765` 주소를 같은 Tailnet에 연결된 기기에서 여세요.

## 관리 명령
```bash
sudo systemctl status pi-status-monitor
sudo systemctl restart pi-status-monitor
sudo journalctl -u pi-status-monitor -f
```

## 보안
앱은 `0.0.0.0`이 아니라 라즈베리 파이의 Tailscale IPv4 주소에만 바인딩합니다. 라우터 포트 포워딩은 설정하지 마세요. 앱 자체 로그인은 없으므로 Tailnet 접근 권한을 신뢰할 수 있는 기기로 제한하세요. 이 대시보드는 상태 정보만 제공하고 원격 명령 실행 기능은 제공하지 않습니다.
