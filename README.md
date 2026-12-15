# RB-Y1 SmolVLA · base_drop

[최종 모델 · pretrained_model](https://github.com/dding222/smolvla/tree/main/pretrained_model) · [학습 설정](pretrained_model/train_config.json) · [평가 설정](vla_lab/eval_smolvla.sh)

[lightwheel_rby1_transfer](https://github.com/cailab-hy/lightwheel_rby1_transfer/tree/6e869d5c95341c740e38fa8bebcc658bfaa6c64f) 기반의 T1~T10 수집·학습·평가 코드다. 제출 모델만 평가할 때는 환경을 준비하고 [3단계](#3-평가)로 이동한다.

## 환경 준비

과제용 Python 3.11 환경을 활성화한다. Isaac Sim 5.1, Isaac Lab 2.3, LeRobot 0.4.3과 Git LFS가 필요하다. [패키지 버전](vla_lab/requirements-lock.txt)을 참고한다.

`IsaacLab_RS`와 `rby1-sim-isaac`이 있는 상위 폴더에서 아래 명령을 실행한다. 모든 후속 명령은 저장소 루트에서 Bash로 실행한다.

```bash
git lfs install
git clone https://github.com/dding222/smolvla.git
cd smolvla
git lfs pull
git lfs fsck
```

- 저장소를 다른 곳에 복제했다면 `RBY1_REPOS_ROOT`를 두 과제 폴더의 상위 경로로 지정한다.
- Lightwheel 에셋이 `~/.cache/lightwheel_sdk`에 없으면 `./vla_lab/fetch_assets.sh`를 실행한다.
- 기본 실행은 오프라인이다. Hugging Face 캐시에 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`가 필요하며, 학습 시에는 `lerobot/smolvla_base`도 필요하다.

## 1. 데이터 수집과 병합

태스크마다 seed 0부터 순서대로 시도해 성공 시범 50개를 수집한다. 원본은 `oracle_raw/`에 저장하고 `oracle/`에 LeRobot v3 형식으로 변환한다. 제출 모델의 학습 데이터는 총 500개 시범, 188,315프레임이다.

```bash
(
  set -e
  for task in T{1..10}; do
    out="$PWD/datasets/vla_lab/$task/oracle"
    ./vla_lab/collect_oracle.sh --task "$task" --num-demos 50 --seed-start 0 --output "$out"
    ./export_dataset.sh --output "$out" --format rby1 --validate
  done

  ./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs "$PWD"/datasets/vla_lab/T{1..10}/oracle \
    --output "$PWD/datasets/vla_lab/merged/RBY1_oracle"
)
```

## 2. 학습

`lerobot/smolvla_base`를 배치 16으로 25,000스텝 학습한다. [Action Expert](vla_lab/scripts/weightfix_smolvla/smolvlm_with_expert.py)의 각 cross-attention 층에서 Key와 Value를 만들기 직전에 state 벡터의 각 성분에 20% dropout을 적용한다. 학습과 평가 모두 [로컬 SmolVLA 모듈](vla_lab/scripts/weightfix.py)을 사용한다.

```bash
VLA_DATASET_ROOT="$PWD/datasets/vla_lab/merged/RBY1_oracle" \
VLA_TRAIN_STATE_DROPOUT_PROB=0.2 \
VLA_TRAIN_VISION_WEIGHT=1 VLA_TRAIN_STATE_WEIGHT=1 \
./vla_lab/train_smolvla.sh \
  --output_dir="$PWD/output/base_drop" \
  --batch_size=16 --steps=25000 --seed=1000
```

## 3. 평가

Git LFS로 받은 제출 모델은 저장소 루트의 `pretrained_model/`에 있다. 아래 명령은 [고정 시드](vla_lab/eval_seeds) 100000~100049를 사용해 태스크별로 50회씩 평가한다.

```bash
./vla_lab/eval_smolvla.sh \
  --policy-path "$PWD/pretrained_model" \
  --output "$PWD/results/$(date +%Y%m%d_%H%M%S)" \
  --tasks "T1 T2 T3 T4 T5 T6 T7 T8 T9 T10" \
  --episodes 50 \
  --n-action-steps 50 \
  --smooth_3diff 10 \
  --vision-weight 1 \
  --state-weight 1
```

- `./evaluate.sh`로 같은 설정을 실행할 수 있다. 한 회만 화면으로 보려면 `./evaluate.sh --tasks T3 --episodes 1 --three-view`를 실행한다.
- 2단계에서 직접 학습한 모델을 평가할 때는 `--policy-path "$PWD/output/base_drop/checkpoints/025000/pretrained_model"`로 바꾼다.
- 평가 시 dropout은 꺼진다. 15 Hz에서 50개 행동을 예측하고 50개 모두 실행한 뒤 다시 추론한다. [3차 차분 스무딩](vla_lab/3mooothing.py)은 양팔 관절 목표각 14개에만 적용한다.

전체 결과는 `results/날짜_시간/results.json`에 저장된다. 제출 모델의 기존 평가 기록은 500회 중 333회 성공(66.6%)이다.
