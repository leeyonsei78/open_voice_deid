# 집 PC 환경 점검

- 점검일: 2026-12-19
- OS: Windows 11 (10.0.26300)
- CPU: Intel64 Family 6 Model 151 Stepping 5, x86_64, 논리 프로세서 12개
- RAM: 34,185,687,040 bytes (약 31.8 GiB)
- GPU: NVIDIA GeForce RTX 3050, VRAM 6144 MiB
- NVIDIA 드라이버: 610.88
- 점검 시 GPU 메모리 사용량: 5517 MiB
- CUDA: `nvidia-smi`의 CUDA UMD Version 13.3은 확인됐으나, 설치된 PyTorch가 CPU 빌드라 `torch.cuda.is_available()`는 `False`
- Python: 3.13.3 (프로젝트 요구 범위 `>=3.12`; Python 3.12 실행기는 설치되어 있지 않음)
- venv: `.venv`
- torch: 2.16.0+cpu
- faster-whisper: 1.2.1
- speechbrain: 1.1.2
- edge-tts: 7.4.2
- ffmpeg: 9.1-full_build-www.gyan.dev, version 9.1

## 해석

RTX 3050 하드웨어는 확인됐지만 현재 venv의 PyTorch는 CPU 빌드이며 CUDA 장치는 PyTorch에서 사용할 수 없다. `pilot_local_pc.yaml` 원본 설정으로 먼저 실행하고, 실제 실행이 CPU 경로로 진행되는지와 소요 시간을 manifest에 남긴다. OOM이나 과도한 실행 시간이 확인되면 원본 설정을 덮어쓰지 않고 별도 설정 파일에 `device: cpu` 또는 평가 모델 축소를 기록한다.
