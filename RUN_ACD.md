# 원본 ACD 실행과 성능 CSV 누적

현재 저장소는 [공식 ACD 코드](https://github.com/r4wd3r/llms-are-acd/tree/81ff29a0d8f7a7184cafecc62c39945d03acdda6)를 바탕으로 한다. Qwen3-8B는 원본 `HuggingFaceBackend`에서 Transformers로 직접 불러온다. 별도 모델 API 서버는 필요하지 않다.

`run_acd.py run`으로 실행하면 원본 `CybORG.Evaluation.evaluation.run_evaluation`이 평가를 수행하고, 완료 후 에피소드별 성능을 저장소 루트의 `performance.csv`에 추가한다. 원본 평가기의 실행 루프와 보상 계산은 변경하지 않는다.

## 현재 서버에서 실행

이미 준비된 CUDA 실행 환경을 사용한다. `python3 run_acd.py record`와 `init`은 표준 라이브러리만 사용하지만, **실제 평가에는 아래 hf-venv의 Python을 사용한다.**

```bash
cd /home/jeonges/lab_project
ACD_PY=/home/jeonges/.cache/acd-qwen3-8b-runtime/hf-venv/bin/python
nvidia-smi
```

남는 메모리가 있는 GPU 번호를 확인한 뒤 선택한다. 아래 `0`은 사용할 GPU 번호로 바꾼다. 다른 사용자의 프로세스를 종료하지 않는다. 전원 LLM에서도 다섯 정책은 모델 하나를 공유한다. 앞선 직접 추론 검증에서 모델이 사용한 메모리는 약 16 GiB였으며 입력 길이에 따라 더 필요할 수 있다.

혼합팀 B0: RL 4개 + Qwen3-8B 1개, 기본 공격자, 2 에피소드:

```bash
CUDA_VISIBLE_DEVICES=0 "$ACD_PY" run_acd.py run \
  --team hybrid --red FiniteStateRedAgent --episodes 2 --seed 42069
```

전원 LLM: Qwen3-8B 5개 정책, 2 에피소드:

```bash
CUDA_VISIBLE_DEVICES=0 "$ACD_PY" run_acd.py run \
  --team all_llm --red FiniteStateRedAgent --episodes 2 --seed 42069
```

방어 구성과 공격자는 다음과 같이 선택한다.

| 옵션 | 값 | 구성 |
|---|---|---|
| `--team` | `hybrid` | RL 4 + LLM 1, LLM은 `blue_agent_4` |
| `--team` | `all_llm` | LLM 정책 5개, 모델 가중치 공유 |
| `--team` | `all_rl` | 원본 공개 RL 정책 5개, 별도 학습 없음 |
| `--team` | `no_blue` | SleepAgent 5개, 무방어 기준선 |
| `--red` | `FiniteStateRedAgent` | 기본 유한 상태 공격자 |
| `--red` | `AggressiveFSMAgent` | 공격적 변형 |
| `--red` | `StealthyFSMAgent` | 은밀한 변형 |
| `--red` | `ImpactFSMAgent` | Impact 변형 |
| `--red` | `DegradeServiceFSMAgent` | 서비스 저하 변형 |

기본값은 `--team hybrid --red FiniteStateRedAgent --episodes 2 --seed 42069`다. 평가기에는 에피소드당 500 step이 고정되어 있다. `--episodes`는 원본의 표본 표준편차 계산 때문에 2 이상이어야 한다. YAML의 `episodes: 1000`이나 진행 표시줄의 `/1000`은 평가 횟수를 정하지 않는다.

## 공격자 5종씩 평가

혼합팀과 전원 LLM 각각 공격자 5종 × 2 에피소드 = 10개, 합계 20개를 순차 실행한다. 같은 GPU의 모델 메모리는 각 Python 프로세스 종료 시 반환된다.

```bash
for team in hybrid all_llm; do
  for red in FiniteStateRedAgent AggressiveFSMAgent StealthyFSMAgent ImpactFSMAgent DegradeServiceFSMAgent; do
    CUDA_VISIBLE_DEVICES=0 "$ACD_PY" run_acd.py run \
      --team "$team" --red "$red" --episodes 2 --seed 42069 || break 2
  done
done
```

네 구성 전체를 평가하려면 첫 줄을 `for team in no_blue all_rl hybrid all_llm; do`로 바꾼다. 그러면 4 × 5 × 2 = 40 에피소드다. 이는 현재 사용 중인 [논문](https://arxiv.org/pdf/2505.04843)의 비교 단위인 조건별 2 에피소드, 에피소드당 500 step에 맞춘 실행이다. seed 42069는 이 서버의 기록용 seed이며 원저자의 미공개 seed와 같다고 주장하지 않는다.

한 조건의 두 에피소드는 원본 평가기가 같은 환경을 순서대로 reset하며 생성한다. CSV의 `episode_index` 0/1은 해당 실행 안의 순서다. 고정된 문제 100개 중의 번호가 아니다. 같은 조건과 seed를 다시 실행하면 같은 평가 조건을 반복하며, 새 실행 ID로 별도 기록한다. 다른 초기 무작위 조건을 원하면 `--seed`를 바꾼다.

## 결과와 CSV

기본 저장 위치:

- 누적 CSV: `/home/jeonges/lab_project/performance.csv`
- 원본 실행 결과: `/home/jeonges/acd_results/hf-direct/<KST시각>-<team>-<red>-<고유ID>/`
- 각 실행의 `evaluation.log`: 모델 로딩, 평가 진행, 오류 기록
- `measurement.json`: 모델 설정, revision, 소스 해시, 조건, 완료/실패 상태
- `summary.json`, `full.txt`, `summary.txt`, `scores.txt`, `actions.txt`: 원본 평가기 출력
- `callback.jsonl`: 현재 환경에 보완된 읽기 전용 로깅 callback의 step 기록

실행기가 시작할 때 출력한 로그 경로로 진행 상황을 볼 수 있다.

```bash
tail -f /실제로_출력된_실행_디렉터리/evaluation.log
```

저장 위치는 다음과 같이 바꾼다. 매 실행마다 고유 하위 디렉터리를 만들어 기존 결과를 덮어쓰지 않는다.

```bash
CUDA_VISIBLE_DEVICES=0 "$ACD_PY" run_acd.py run --team hybrid \
  --csv /home/jeonges/acd_results/my-performance.csv \
  --output-root /home/jeonges/acd_results/my-runs
```

CSV는 에피소드마다 한 행이다. `joint_return`은 원본 평가기가 합산한 팀 공동 보상이며, 값이 클수록 좋다. `run_mean_return`과 `run_stdev_return`은 해당 실행의 평균과 표본 표준편차로 각 행에 함께 저장된다. 실행 시간 `evaluation_seconds`는 전체 평가 시간이고, `episode_seconds`는 callback이 관측한 해당 에피소드 시간이다. 모델 로딩 시간은 이 평가 시간에 포함되지 않는다. `evaluation_start/end`는 원본 summary의 시각 문자열을 보존한다.

모델·backend·revision·공격자·seed·에피소드 순번·소스 commit/해시·결과 경로도 기록한다. callback이 없으면 실제 `simulator_steps`와 `episode_seconds`는 빈칸으로 둔다. 설정값 500을 실제 측정값으로 채워 넣지 않는다.

완료된 `summary.json`과 `full.txt`의 개별 점수·평균·표준편차가 일치해야 CSV에 추가한다. 실패·중단한 실행은 추가하지 않는다. 같은 결과 디렉터리와 에피소드를 다시 등록하면 건너뛰며, 이미 기록된 값이나 조건을 바꾸어 재등록하면 오류를 낸다. CSV 쓰기 잠금으로 여러 프로세스의 동시 등록도 처리한다.

CSV를 처음 만들거나 헤더만 확인할 때는 다음 명령을 쓴다. 기존 행은 보존한다.

```bash
python3 run_acd.py init
```

평가는 끝났지만 CSV 저장에 실패했거나, 원본 평가기를 별도로 실행한 경우에는 추론 없이 결과를 등록할 수 있다. 이 실행기로 만든 결과에는 `measurement.json`이 있으므로 경로만 지정한다.

```bash
python3 run_acd.py record /실제_완료된_결과_디렉터리
```

`measurement.json`이 없는 과거 결과는 당시 조건을 명시해야 한다. 현재 모델 설정을 과거 결과에 자동 적용하지 않는다.

```bash
python3 run_acd.py record /home/jeonges/acd_results/qwen3-8b-20261204/runs/hybrid-finite \
  --team hybrid --red FiniteStateRedAgent \
  --backend openai-local-transformers --model-name Qwen/Qwen3-8B \
  --csv /home/jeonges/acd_results/import-example.csv
```

현재 `performance.csv`에 등록한 과거 40개 에피소드는 2026-12-04 API 경로 실측이다. LLM 사용 행의 backend는 `openai-local-transformers`로 구분하며, 현재 HF 직접 실행 결과로 바꾸지 않았다. 기준선 `all_rl`/`no_blue`는 모델과 backend를 `none`으로 기록한다. 새 `run`에서 LLM을 사용한 행은 `huggingface`로 저장된다.

## 원본 코드와 실행 환경

공식 저장소는 CAGE-4 위에 복사하는 확장 코드이므로 `lab_project` 안에는 원본 CAGE의 `evaluation.py`와 시뮬레이터 전체가 없다. 현재 준비된 CAGE 경로는 다음과 같다.

```text
/home/jeonges/.cache/acd-qwen3-8b-runtime/cage-challenge-4
```

`run_acd.py`는 해당 환경의 원본 평가기를 불러오고, 호출 전에 현재 저장소의 `CybORG/` 파일과 실행 환경의 복사본이 같은지 검사한다. 다르면 모델을 올리기 전에 중단한다. 저장소 코드를 바꿨다면 다음과 같이 동기화한다.

```bash
ACD_RUNTIME=/home/jeonges/.cache/acd-qwen3-8b-runtime/cage-challenge-4
cp -a CybORG/. "$ACD_RUNTIME/CybORG/"
```

다른 CAGE 설치는 `--runtime /경로/cage-challenge-4`로 지정한다. 새 서버에서는 공식 `install_unified.sh`로 CAGE와 확장 코드를 설치한 뒤 CUDA PyTorch·Transformers 및 공개 코드에서 빠진 `CybORG.Shared.MetricsCallback` 의존성을 준비해야 한다. 현재 서버에는 이 준비가 끝나 있으므로 재설치할 필요가 없다. 설치 스크립트를 새 환경에서 실행하는 기본 방법은 공식 [README](README.md)에 있다.

현재 실행 환경은 Python 3.10, Transformers 4.51.3, CUDA PyTorch 2.6.0을 사용한다. 로컬 HF 캐시에 고정한 Qwen3-8B revision은 `b968826d9c46dd6066d109eabc6255188de91218`이다. 캐시가 있으면 offline 모드로 불러온다. 환경 변수 `HF_HUB_CACHE`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`을 명시하면 그 값을 우선한다.

실행기는 팀·공격자·모델 설정만 선택하고 다음 원본 함수를 호출한다.

```python
evaluation.run_evaluation(submission, output_directory, max_eps=episodes, seed=seed)
```

모델 설정은 [qwen3-8b.yml](CybORG/Agents/LLMAgents/config/model/qwen3-8b.yml)에 있다. `--model-config /절대경로/모델.yml`로 다른 설정을 선택할 수도 있다. 기본 설정은 BF16, 입력 최대 40928 token, 출력 최대 32 token, temperature 0.9, top-p 1.0이다. 원본 HF 백엔드가 별도로 지정하지 않는 top-k는 Qwen 모델 기본값 20을 사용한다. 논문에 적힌 temperature 1과 공개 GPT-4o-mini 설정의 0.9 차이는 존재하며, 현재 설정은 공개 코드의 0.9를 유지한다.

현재 원본 대비 실행 변경은 승인된 wrapper 중복 step/reset 수정, Qwen 설정 선택, 모델 생성부의 BF16 로딩·가중치 공유다. 원본 HF 백엔드·프롬프트·행동 파서·RL 가중치·보상식은 유지한다. 한 번의 joint step이 시뮬레이터를 한 번 진행하며 step_count는 1 증가한다. Restore 5틱·Analyse 2틱·Remove 3틱 등의 행동 소요시간은 여러 환경 tick에 걸쳐 처리된다.

## 기록 코드 검증

```bash
python3 -B -m unittest discover -s tests -v
```

중복 방지, 동시 등록, 점수 불일치/미완료 결과 거부, 과거 backend 변경 방지, 두 단계씩 진행한 callback 탐지를 확인한다. 이 검증은 GPU 모델을 불러오지 않는다.
