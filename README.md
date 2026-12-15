# RB-Y1 SmolVLA · base_drop 평가

Isaac Sim에서 T1~T10을 평가한다. 저장소에는 평가 코드와 장면 설정이 들어 있다. 모델은 별도로 공유하는 `base_drop` 25,000스텝 체크포인트를 사용한다.

## 학습 모델

https://drive.google.com/file/d/1soDIVG7JbLU5DBqCPyRr5Y4c7OJx_Ol2/view?usp=sharing

## 준비

1. 과제용 Python 3.11 환경을 활성화한다. Isaac Sim 5.1, Isaac Lab, LeRobot 0.4.3, RB-Y1·Lightwheel 에셋과 SmolVLM2-500M-Video-Instruct 캐시가 필요하다.
2. 저장소를 복제한다.

```bash
git clone https://github.com/dding222/smolvla.git
cd smolvla
```

3. 별도로 받은 `pretrained_model/` 폴더 전체를 `evaluate.sh`와 같은 위치에 둔다. `pretrained_model/model.safetensors`, `config.json`, 전처리·후처리 설정과 정규화 파일이 함께 있어야 한다.

RB-Y1 에셋의 기본 위치는 `../rby1-sim-isaac`, Lightwheel 캐시는 `~/.cache/lightwheel_sdk`다. 다른 위치를 사용하면 각각 `RBY1_SIM_ROOT`, `RBY1_LIGHTWHEEL_CACHE`를 설정한다.

## 실행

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
