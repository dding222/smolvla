# RB-Y1 SmolVLA · base_drop 평가

Isaac Sim에서 `base_drop`의 25,000스텝 체크포인트로 T1~T10을 평가한다. 학습 데이터셋은 필요 없다.

## 실행 환경

Isaac Sim 5.1, Isaac Lab, LeRobot 0.4.3이 설치된 과제용 Python 3.11 환경을 활성화한다. 평가에는 RB-Y1·Lightwheel 에셋과 로컬 SmolVLM2-500M-Video-Instruct 캐시가 필요하다.

## 코드와 모델 준비

1. [Google Drive에서 pretrained_model.zip 다운로드](https://drive.google.com/file/d/1soDIVG7JbLU5DBqCPyRr5Y4c7OJx_Ol2/view?usp=sharing)
2. 저장소를 복제하고 모델 압축을 푼다. 아래 명령은 ZIP을 `~/Downloads`에 저장한 경우를 기준으로 한다.

```bash
git clone https://github.com/dding222/smolvla.git
cd smolvla
unzip ~/Downloads/pretrained_model.zip
```

3. `evaluate.sh`와 `pretrained_model/`이 같은 위치에 있는지 확인한다. ZIP에 포함된 전처리·후처리 설정과 정규화 파일도 모두 유지한다.

```text
smolvla/
├── evaluate.sh
├── pretrained_model/
│   ├── config.json
│   ├── model.safetensors
│   └── …
├── environments/
├── scripts/
└── vla_lab/
```

RB-Y1 에셋의 기본 위치는 `../rby1-sim-isaac`, Lightwheel 캐시는 `~/.cache/lightwheel_sdk`다. 다른 위치를 사용하면 각각 `RBY1_SIM_ROOT`, `RBY1_LIGHTWHEEL_CACHE`를 설정한다.

## 평가 실행

T3 한 회를 세 카메라 화면으로 확인한다.

```bash
./evaluate.sh --tasks T3 --episodes 1 --three-view
```

T1~T10을 각 50회씩 화면 없이 평가한다.

```bash
./evaluate.sh
```

기본 설정은 50개 예측, 50개 실행, vision/state 가중치 1/1, 3차 차분 λ=10이다. `--smooth_3diff 0`으로 스무딩을 끌 수 있다. 평가 중에는 state dropout이 꺼진다.

결과는 `results/날짜_시간/`에 저장한다. 전체 성공률은 `results.json`, 태스크별 기록과 대표 영상은 각 태스크 폴더에서 확인한다.
