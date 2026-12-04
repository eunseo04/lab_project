# 현재 실험 구성과 B0 새 에피소드 실행 — 2026-12-04

후속 실측 완료: GPU 확보 후 B0의 미측정 공격자 3종을 새 시드로 총 6회 측정했다. [결과와 전체 에피소드 목록](b0_unseen_reds_20261204.md)을 참고한다. 아래 메모리 부족/0회 기록은 이전 시점의 시도 기록이다.

## 설정의 의미

| 파일 | Blue 구성 | 역할 |
|---|---|---|
| `research_configs/acd-qwen3-8b.yaml` | Qwen LLM 5개, RL 없음 | 원본 ACD 프롬프트 기반 평가 |
| `research_configs/rollout-B0.yaml` | KEEP 4개 + Qwen LLM 1개 | 공통 관찰/사건 이력과 행동 계약을 사용하는 기본 ACD |
| `research_configs/rollout-B1.yaml` | KEEP 4개 + Qwen LLM 1개 | B0에 고정 초기 Skill 추가 |
| `research_configs/rollout-B4.yaml` | KEEP 4개 + Qwen LLM 1개 | Skill 학습, 사실/절차 검증, PPO, 실제 paired rollout 검증 |

`acd-qwen3-8b.yaml`은 이번 수정 전에는 `composition: hybrid`였다. 이제 `all_llm`으로 수정했다. B0의 Qwen은 `blue_agent_4`이며 나머지 네 개가 공개 KEEP다. 두 파일은 구성뿐 아니라 프롬프트 프로필도 다르므로 두 파일의 성능 차이를 RL 유무 하나의 인과 효과로 해석하지 않는다.

기존 `rollout-B3-no-support.yaml`은 B3의 fact-ID/evidence/diagnosis 및 PPO 검증을 유지하면서 `minimum_independent_episodes`를 2에서 0으로 바꾼 비교군이었다. 에피소드 수가 적어도 학습 후보를 검토하도록 하는 설정이며 RL이 없다는 뜻이 아니다.

## B2·B3 제거 범위

B2·B3·B3-no-support YAML과 B2/B3 기반 verification/selector/urgent 변형 등록을 제거했다. CLI 목록, 설정 생성기, 훈련 자료 준비 도구에서 선택할 수 없다. 예전 YAML을 따로 보관했더라도 `comparison_id` 또는 `base_comparison_id`가 B2/B3이면 train/evaluate 진입 시 거부한다. B2 전용 continuation/회차 평가/fixed-update CLI도 제거했다.

새 훈련 캠페인의 기본 비교군은 B0/B1/B4이며 B2를 자동으로 추가하지 않는다. 캠페인 비용 예약과 실행기는 요청된 주 훈련군을 사용한다. B0·B1·B4의 정상 구성과, B4가 사용하는 공통 SkillController·SG·PPO·fact/diagnosis·rollout 코드는 보존했다. 보상식, primitive action, Skill 초기 Pool, B4의 검증 seed/승인 기준은 바꾸지 않았다.

기존 결과·checkpoint·보고서를 읽는 이력 해석 코드는 유지한다. 삭제한 설정의 원문 내용과 hash는 `artifacts/retired_comparisons/`에 `historical_only` JSON으로 저장했다. 이 파일들은 실행 설정이 아니다.

## GPU 공유와 새 B0 실행

사용자의 GPU 공유 허용을 반영해 `--allow-shared-gpu`를 추가했다. 기존 compute PID가 있어도 21,000MiB 이상 남아 있으면 실행 후보가 된다. 공유 실행 시 CUDA allocator는 남은 메모리에서 512MiB를 뺀 범위로 제한하며, 기존 다른 사용자 프로세스는 종료하지 않는다. 기본 실행은 여전히 compute PID가 없는 GPU를 선택한다.

이번에 등록한 새 B0 평가는 다음과 같다.

- Red: 기존 B0 실측이 없던 Stealthy, Impact, Degrade
- 각 Red의 새 시드: `2026120410`, `2026120411`
- 총 6 episodes, 각각 500 nominal-step, Qwen3-8B BF16
- 기존 실행/partial의 노출 이력과 새 시드를 대조했다. 기존 완료 결과를 새 에피소드로 재사용하지 않는다.

공유 조건으로 실제 실행 가능 여부를 확인한 결과 `deferred_insufficient_gpu_memory`였다. GPU별 여유는 약 2GB이고 4장 합계도 약 7.96GiB다. Qwen BF16 가중치 파일만 약 15.26GiB이므로 현재 GPU 상주 방식은 모델 가중치부터 수용하지 못한다. 모델 복사본·평가 worker를 시작하지 않았고 **새 Qwen 실측은 0회**다. 양자화나 다른 모델의 결과를 B0 실측으로 기록하지 않았다.

새 실행 영수증은 `artifacts/b0-fresh-shared-20261204/receipt.json`, 상세 계획·preflight·정리 기록은 `research_outputs/b0-fresh-shared-20261204-final/`에 저장한다. 기존 에피소드 보상은 [이전 감사 보고서](acd_qwen3_8b_evaluation_20261204.md)에 있다.

```bash
.venv/bin/python scripts/run_acd_qwen_matrix.py \
  --experiment B0 --reds stealthy impact degrade \
  --seeds 2026120410 2026120411 --allow-shared-gpu \
  --execute --resume --output research_outputs/b0-fresh-shared-20261204-final
```

GPU 공간이 부족하면 사유를 저장하고 exit 2로 종료한다. 자동 대기 작업은 등록하지 않았다. B0/B1/B4와 기존 결과 보고기의 회귀 검사 결과는 실행 영수증에 기록한다.
